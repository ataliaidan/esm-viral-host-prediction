import yaml
import torch
import numpy as np
import argparse
import os 
import pandas as pd

# Disable W&B console noise, system monitoring, and model saving to cloud
os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_CONSOLE"] = "off"
os.environ["WANDB_WATCH"] = "false" 
os.environ["WANDB_LOG_MODEL"] = "false" 
import wandb

from sklearn.utils.class_weight import compute_class_weight
from datasets import load_from_disk, concatenate_datasets
from transformers import (AutoTokenizer, DataCollatorWithPadding,
    AutoModelForSequenceClassification, TrainingArguments, 
    EarlyStoppingCallback, set_seed
)
from utils import (
    EvolutionaryTrainer, 
    HostMetrics, 
    log_advanced_visualizations, 
    get_dynamic_replay_buffer
)


def main():
    parser = argparse.ArgumentParser(description = "The training loop")
    parser.add_argument("--config",  required = True, help = "Path to the YAML training configuration file")
    parser.add_argument("--dataset_path", default=None, help="Override dataset path from YAML")
    parser.add_argument("--output_path", default = "trained_models", help = "Path to the output folder")
    parser.add_argument("--results_dir", default="results", help="Directory to save training summary CSV")  
    
    args = parser.parse_args()
    set_seed(42)
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # ----- Hyperparameter Protection & Validation -----
    training_cfg = config.get('training', {})
    if not training_cfg:
        raise ValueError("Your YAML is missing the entire 'training:' section!")

    validated_params = {}
    positive_int_params = ["epochs", "batch_size", "gradient_accumulation", "early_stopping_patience"] 
    for param in positive_int_params:
        val = training_cfg.get(param)
        if val is None or int(val) < 1:
            raise ValueError(f"ERROR: '{param}' must be defined and be at least 1. Found: {val}")    
        validated_params[param] = int(val) 

    float_params = ["weight_decay", "max_grad_norm", "warmup_ratio"]
    for param in float_params:
        val = training_cfg.get(param)
        if val is None or float(val) < 0:
            raise ValueError(f"ERROR: '{param}' must be defined and >= 0. Found: {val}")
        if param == "warmup_ratio" and float(val) > 1.0:
            raise ValueError(f"ERROR: 'warmup_ratio' must be between 0 and 1. Found: {val}")
        validated_params[param] = float(val)
    
    boolean_params = ["fp16", "use_per_year_epochs"]
    for param in boolean_params:
        val = training_cfg.get(param)
        if val is None:
            raise ValueError(f"ERROR: '{param}' is missing in YAML. This is a critical Boolean parameter!")
        if not isinstance(val, bool):
            raise ValueError(f"ERROR: '{param}' must be a Boolean (True/False). Found: {type(val).__name__}")
        validated_params[param] = bool(val)

    buffer_ratio = training_cfg.get("buffer_ratio")
    if buffer_ratio is None or not (0 <= float(buffer_ratio) < 1):
        raise ValueError(f"ERROR: 'buffer_ratio' must be between 0 and 1. Got: {buffer_ratio}")
    validated_params["buffer_ratio"] = float(training_cfg.get("buffer_ratio"))

    lr = training_cfg.get("learning_rate")
    if lr is None or lr <= 0:
        raise ValueError(f"ERROR: 'learning_rate' must be > 0. Found: {lr}.")
    validated_params["lr"] = float(lr)

    valid_schedulers = ["linear", "cosine", "cosine_with_restarts", "polynomial", "constant", "constant_with_warmup"]
    scheduler_type = training_cfg.get("lr_scheduler_type") 
    if scheduler_type not in valid_schedulers:
        raise ValueError(
            f"ERROR: Invalid 'lr_scheduler_type' found: '{scheduler_type}'. "
            f"Must be one of: {valid_schedulers}"
        )
    validated_params["lr_scheduler_type"] = scheduler_type
    
    # Decide whether to use a validation set or train on the full dataset
    do_eval = training_cfg.get('do_eval')

    # Load the unified tokenized dataset
    data_path_to_use = args.dataset_path or config["data"].get("dataset_path")
    if not data_path_to_use:
        raise ValueError("You must provide a dataset_path either via CLI or in the YAML!")    
    print(f"Loading dataset from: {data_path_to_use}")
    full_dataset = load_from_disk(data_path_to_use)
    
    # Ensure the dataset has the 'labels' column as expected by the Trainer
    full_dataset = full_dataset.rename_column("label", "labels")

    # Extract class mapping from the Dataset features
    class_label_object = full_dataset.features['labels']
    # Initialize the custom metric calculator
    compute_metrics = HostMetrics(class_label_object)

    label_names = class_label_object.names
    id2label = {i: name for i, name in enumerate(label_names)}
    label2id = {name: i for i, name in enumerate(label_names)}
    num_labels = len(label_names)

    # Define the time range for training 
    start_year = int(config["data"]["start_year"])
    end_year = int(config["data"]["end_year"])
    years = list(range(start_year, end_year + 1))

    previous_model_path = config["model"]["checkpoint"]
    historical_ds = None 
        
    # Ensure output directories exist
    os.makedirs(args.output_path, exist_ok=True)
    summary_rows = []
    #os.makedirs(os.path.join(args.output_path, "checkpoints"), exist_ok=True)
    #os.makedirs(os.path.join(args.output_path, "best_models"), exist_ok=True)
    
    for year in years:
        print(f"\n{'='*40}\nProcessing Year: {year}\n{'='*40}")
        
        # Filter current year data from the main dataset
        current_year_ds = full_dataset.filter(lambda x: x['year'] == year)      
        if len(current_year_ds) == 0:
            print(f"No data found for year {year}. Skipping...")
            continue

        # Build combined training set: Current Year + historical samples
        buffer_ds = get_dynamic_replay_buffer(
            historical_ds, 
            len(current_year_ds), 
            validated_params["buffer_ratio"]
            )       
        if buffer_ds is not None:
            combined_ds = concatenate_datasets([current_year_ds, buffer_ds]).shuffle(seed=42)
        else:
            combined_ds = current_year_ds.shuffle(seed=42)
        
        # Default epochs
        current_year_epochs = validated_params["epochs"]
        # ----- Validation Split Logic -----   
        if do_eval:  
            val_split = training_cfg.get('validation_split')
            if val_split is None or not (0 < float(val_split) < 1):
                raise ValueError(f"ERROR: 'validation_split' must be between 0 and 1. Got: {val_split}")

            # Internal split for validation 
            split_ds = combined_ds.train_test_split(test_size=val_split, seed=42)
            train_ds = split_ds["train"]
            val_ds = split_ds["test"]
            eval_strategy = "epoch"
            print(f"Year {year}: Using {val_split*100}% for validation ({len(val_ds)} samples)")
            print(f"Training Mode: Using maximum {current_year_epochs} epochs (Early Stopping active: {do_eval})")

        else:
            # Train on the entire available dataset (for final model production)
            train_ds = combined_ds
            val_ds = None
            eval_strategy = "no"
            print(f"Year {year}: Training on 100% of data (Validation disabled)")
            
            # Check if we are in final production mode and want specific epochs
            if validated_params["use_per_year_epochs"]:
                epochs_map = training_cfg.get("epochs_per_year", {})
                current_year_epochs = int(epochs_map.get(year, epochs_map.get(str(year), current_year_epochs)))
                print(f"Year {year}: Using specific epoch count from YAML: {current_year_epochs}")

        
        # Calculate Balanced Class Weights to handle imbalanced ratio
        train_labels = train_ds["labels"]
        weights = compute_class_weight(
            "balanced", 
            classes = np.unique(train_labels), 
            y = train_labels
            )
        weights = np.clip(weights, a_min = 0.5, a_max = 10.0)
        class_weights_tensor = torch.tensor(weights, dtype=torch.float)

        # Initialize WandB for the current year run
        wandb.init(
            project = config["project_name"], 
            name = f"{config['experiment_name']}_{year}", 
            reinit = True,
            config = {
                "year": year, 
                "buffer_ratio": validated_params["buffer_ratio"],
                "learning_rate": validated_params["lr"],
                "epochs": current_year_epochs,
                "do_eval": do_eval
            }
        )

        # Load model with warm-start from previous run
        model = AutoModelForSequenceClassification.from_pretrained(
            previous_model_path, 
            num_labels = num_labels, 
            id2label = id2label, 
            label2id = label2id
        )
        # Load tokenizer with warm-start from previous run
        tokenizer = AutoTokenizer.from_pretrained(previous_model_path)
        # Initialize the data collator
        data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

        # Configure training arguments dynamically based on evaluation mode
        training_args = TrainingArguments(
            output_dir = f"{args.output_path}/checkpoints_{year}",
            fp16 = validated_params["fp16"], 
            gradient_accumulation_steps = validated_params["gradient_accumulation"], 
            per_device_train_batch_size = validated_params["batch_size"],
            learning_rate = validated_params["lr"],
            num_train_epochs = current_year_epochs,
            
            # --- Evaluation & Checkpointing ---
            save_strategy = eval_strategy if do_eval else "no", 
            load_best_model_at_end = do_eval, 
            metric_for_best_model="f1_macro" if do_eval else None,
            greater_is_better=True if do_eval else None,
            save_total_limit = 1, # Keeps only the best and the most recent checkpoints 

            # --- Optimization & Regularization ---
            weight_decay = validated_params["weight_decay"],
            lr_scheduler_type = validated_params["lr_scheduler_type"],
            warmup_ratio = validated_params["warmup_ratio"],
            optim = "adamw_torch",
            max_grad_norm = validated_params["max_grad_norm"],   # Prevents gradient explosions

            # --- Logging & UI Configuration ---
            report_to = ["wandb"],
            logging_strategy = "steps", # Log metrics every 'logging_steps' 
            logging_steps = 50, 
            eval_strategy = eval_strategy,
            disable_tqdm = False,
            log_level = "error" # Reduce internal HF warnings to keep the console clean
            #remove_unused_columns = False # Important for keeping 'year' or other metadata 
        )

        # Initialize callbacks only if validation is enabled
        callbacks = []
        if do_eval:
            callbacks.append(EarlyStoppingCallback(early_stopping_patience = validated_params["early_stopping_patience"]))
            
        trainer = EvolutionaryTrainer(
            model = model,
            args = training_args,
            train_dataset = train_ds,
            eval_dataset = val_ds,
            data_collator = data_collator,
            processing_class = tokenizer,
            compute_metrics = compute_metrics,
            class_weights = class_weights_tensor, 
            callbacks = callbacks
        )

        train_output = trainer.train()
        
        # Generate advanced W&B visualizations after training session 
        # Common fields + default validation fields
        year_summary = {  
            "year": year,  
            "train_size": len(train_ds),  
            "val_size": 0, 
            "epochs_configured": current_year_epochs,  
            "train_loss": train_output.metrics.get("train_loss"),  

            # Validation fields default to None
            "val_loss": None,  
            "val_f1_weighted": None,
            "val_f1_macro": None, 
            "val_accuracy": None,  
            "val_accuracy_human": None,  
            "val_accuracy_swine": None,  

            # Hyperparameters
            "learning_rate": validated_params["lr"],  
            "weight_decay": validated_params["weight_decay"],  
            "buffer_ratio": validated_params["buffer_ratio"],  
            "batch_size": validated_params["batch_size"], 
            "gradient_accumulation": validated_params["gradient_accumulation"],  
            "effective_batch_size": validated_params["batch_size"] * validated_params["gradient_accumulation"],  
            "warmup_ratio": validated_params["warmup_ratio"],  
            "max_grad_norm": validated_params["max_grad_norm"],  
            "lr_scheduler_type": validated_params["lr_scheduler_type"],  
            "fp16": validated_params["fp16"], 
            "early_stopping_patience": None,  
        }  

        if do_eval:  
            # This one line handles prediction, CM and ROC for WandB
            eval_metrics = log_advanced_visualizations(  
                trainer, val_ds, label_names, log_metrics=True 
            )  

            year_summary.update({  
                "val_size": len(val_ds),  
                "val_loss": eval_metrics.get("test_loss"),  
                "val_f1_weighted": eval_metrics.get("test_f1_weighted"),
                "val_f1_macro": eval_metrics.get("test_f1_macro"),  
                "val_accuracy": eval_metrics.get("test_accuracy"),  
                "val_accuracy_human": eval_metrics.get("test_accuracy_human"),  
                "val_accuracy_swine": eval_metrics.get("test_accuracy_swine"),  
                "early_stopping_patience": validated_params["early_stopping_patience"],  
            })  

        summary_rows.append(year_summary)  
        
        # Update model path for next year's iteration
        previous_model_path = f"{args.output_path}/best_model_{year}"
        os.makedirs(previous_model_path, exist_ok=True)
        trainer.save_model(previous_model_path)
        print("Saved model to:", previous_model_path)
        print("Exists?", os.path.exists(previous_model_path))
        print("Files:", os.listdir(previous_model_path))
        
        # Accumulate historical data for future buffers
        if historical_ds is None:
            historical_ds = current_year_ds
        else:
            historical_ds = concatenate_datasets([historical_ds, current_year_ds])
            
        wandb.finish()
    
    results_dir = args.results_dir   
    os.makedirs(results_dir, exist_ok=True)

    summary_df = pd.DataFrame(summary_rows)  
    summary_path = os.path.join(results_dir, "per_year_training_summary.csv")  
    summary_df.to_csv(summary_path, index=False)  

    print(f"Saved per-year training summary to: {summary_path}")  

if __name__ == "__main__":
    main()
