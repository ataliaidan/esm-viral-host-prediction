import yaml
import argparse
import os
import pandas as pd

# Disable W&B console noise, system monitoring, and model saving to cloud
os.environ["WANDB_SILENT"] = "true"
os.environ["WANDB_CONSOLE"] = "off"
os.environ["WANDB_WATCH"] = "false" 
os.environ["WANDB_LOG_MODEL"] = "false" 
import wandb

from transformers import (AutoModelForSequenceClassification, AutoTokenizer, 
                          DataCollatorWithPadding, Trainer, TrainingArguments)
from datasets import load_from_disk
from utils import (
    HostMetrics, 
    log_advanced_visualizations
)


def main():
    # Setup command line argument parsing for the configuration file
    parser = argparse.ArgumentParser(description = "Chronological Evaluation (Year Y Model on Year Y+1 Data)")
    parser.add_argument("--config", required = True, help = "Path to the YAML training configuration file")
    parser.add_argument("--dataset_path", default=None, help="Override dataset path from YAML")
    parser.add_argument("--input_path", default = "trained_models", help = "Path to the yearly best model folder")
    parser.add_argument("--results_dir", default="results", help="Directory to save evaluation summary CSV")  
    
    args = parser.parse_args()

    # Load parameters from the YAML file
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Load the unified tokenized dataset from disk
    data_path_to_use = args.dataset_path or config["data"].get("dataset_path")
    if not data_path_to_use:
        raise ValueError("You must provide a dataset_path either via CLI or in the YAML!")    
    print(f"Loading dataset from: {data_path_to_use}")
    full_dataset = load_from_disk(data_path_to_use)
    
    full_dataset = full_dataset.rename_column("label", "labels")
    
    # Extract class labels (e.g., Host types) for metric reporting
    class_label_object = full_dataset.features['labels']
    label_names = class_label_object.names
    
    # Initialize the custom metric calculator
    compute_metrics = HostMetrics(class_label_object)

    # Define the time range for evaluation
    start_year = int(config["data"]["start_year"])
    end_year = int(config["data"]["end_year"])


    summary_rows = [] 
    # ----- Loop through years to evaluate how well Year Y Model predicts "future" Year Y+1 Data -----
    for year in range(start_year, end_year):
        next_year = year + 1
        model_path = f"{args.input_path}/best_model_{year}"
        
        print(f"\n{'='*50}\nEvaluating Model specialized in {year} on 'Future' Year {next_year}\n{'='*40}") 

        # Filter the dataset for the "future" year sequences
        test_ds = full_dataset.filter(lambda x: x['year'] == next_year)
        if len(test_ds) == 0: 
            print(f"Skipping year {next_year}: No data available.")
            continue

        # Initialize a unique W&B run for this chronological test pair
        wandb.init(
            project = config["project_name"],
            name = f"Eval_{year}_to_{next_year}",
            job_type = "evaluation",
            reinit = True,
            config = {"trained_on": year, "tested_on": next_year} 
        )

        #  Load the saved model and its corresponding tokenizer
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # Define evaluation-only Arguments  
        eval_args = TrainingArguments(
            output_dir = "./temp_eval", 
            per_device_eval_batch_size = 16,
            report_to = "none" # handle W&B logging manually 
        )

        # Initialize the Trainer in evaluation mode
        trainer = Trainer(
            model = model,
            args = eval_args,
            data_collator = DataCollatorWithPadding(tokenizer=tokenizer),
            compute_metrics = compute_metrics
        )

        # Execute Prediction on the "future" year dataset
        metrics = log_advanced_visualizations(trainer, test_ds, label_names, log_metrics=True)

        summary_rows.append([  
            year,
            next_year,
            metrics.get("test_accuracy"),
            metrics.get("test_f1_weighted"), 
            metrics.get("test_f1_macro"),    
            metrics.get("test_accuracy_human"),
            metrics.get("test_accuracy_swine"),
        ])  

        # Close the current W&B run before starting the next year pair
        wandb.finish()

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    summary_df = pd.DataFrame(
    summary_rows,
    columns=[
        "trained_on",
        "tested_on",
        "accuracy",
        "f1_weighted",
        "f1_macro",
        "accuracy_human",
        "accuracy_swine",
        ]
    )

    summary_path = os.path.join(results_dir, "future_generalization_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved future generalization summary to: {summary_path}")

    # Log one summary table across all chronological evaluations
    wandb.init(
        project = config["project_name"],
        name = "Future_Generalization_Summary",
        job_type = "summary",
        reinit = True 
    )
    
    summary_table = wandb.Table(
        columns = [
            "trained_on",
            "tested_on",
            "accuracy",
            "f1_weighted",
            "f1_macro",
            "accuracy_human",
            "accuracy_swine",
        ],
        data = summary_rows
    )

    wandb.log({"future_generalization_summary": summary_table})
    wandb.finish()

if __name__ == "__main__":
    main()


