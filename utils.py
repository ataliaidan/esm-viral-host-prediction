import numpy as np
import pandas as pd
import re
from Bio import SeqIO
import torch
import torch.nn.functional as F
import wandb
import evaluate
from transformers import (Trainer, 
                          AutoModelForSequenceClassification, 
                          AutoTokenizer
)
from datasets import concatenate_datasets
from tqdm import tqdm
import os 
import json  
import hashlib  





def parse_fasta_sequences(fasta_path):
    sequences = []
    for record in SeqIO.parse(fasta_path, "fasta"):
        header_id = record.id
        
        # Extract alphanumeric ID (e.g., handles NCBI and GISAID formats)
        match = re.search(r"([A-Z0-9]+)", header_id)
        seq_id = match.group(1) if match else header_id
        
        sequence = str(record.seq).upper()

        sequences.append({
            "id": seq_id,
            "sequence": sequence,
            "length":len(sequence)
        })
    return pd.DataFrame(sequences)

# ----- Dynamic Experience Replay Logic -----
def get_dynamic_replay_buffer(historical_ds, current_year_size, buffer_ratio):
    """
    Creates a balanced buffer from historical data to prevent Catastrophic Forgetting.
    Supports any number of host classes by splitting the buffer size equally among them.
    """
    if historical_ds is None or len(historical_ds) == 0:
        return None
    
    # -- Calculate total buffer size and how many samples per class --
    total_buffer_size = int(current_year_size * buffer_ratio)
    unique_labels = np.unique(historical_ds["labels"])
    num_classes = len(unique_labels)
    
    if num_classes == 0:
        return None
    n_per_class = total_buffer_size // num_classes
        
    # -- Iterate through each class and sample --
    class_samples = []
    for label in unique_labels:
        # Filter sequences belonging to this specific host
        class_ds = historical_ds.filter(lambda x: x["labels"] == label)
        
        if len(class_ds) > 0:
            # Sample indices safely (don't exceed available sequences for this host)
            sample_size = min(len(class_ds), n_per_class)
            indices = np.random.choice(len(class_ds), sample_size, replace=False)
            class_samples.append(class_ds.select(indices))
    
    # Merge all balanced samples into one replay buffer
    if not class_samples:
        return None
    return concatenate_datasets(class_samples)




# ----- Custom Trainer for Class Imbalance -----
class EvolutionaryTrainer(Trainer):
    """
    Custom Trainer that applies class weights to CrossEntropyLoss
    to handle class imbalance (e.g., 1:5 ratio).
    """
    def __init__(self, class_weights=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        if self.class_weights is not None:
            # Apply weights to the CrossEntropyLoss 
            loss_fct = torch.nn.CrossEntropyLoss(weight=self.class_weights.to(model.device))
        else:
            loss_fct = torch.nn.CrossEntropyLoss()
            
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss




# ----- Metric Calculation Class -----
class HostMetrics:
    """
    Calculates Accuracy, Weighted F1, Macro F1, and Recall per specific host.
    """
    def __init__(self, class_label_object):
        self.accuracy_metric = evaluate.load("accuracy")
        self.f1_metric = evaluate.load("f1")
        self.recall_metric = evaluate.load("recall")
        self.id2label = class_label_object

    def __call__(self, eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        
        # Overall results
        results = self.accuracy_metric.compute(predictions=predictions, references=labels)
        
        # Calculate both F1 types separately and add to results dictionary 
        f1_weighted = self.f1_metric.compute(predictions=predictions, references=labels, average="weighted")["f1"] 
        f1_macro = self.f1_metric.compute(predictions=predictions, references=labels, average="macro")["f1"] 
        
        results["f1_weighted"] = f1_weighted 
        results["f1_macro"] = f1_macro       
        
        # Per-class recall
        unique_labels = np.unique(labels)
        per_class_recall = self.recall_metric.compute(
            predictions = predictions, references = labels, average = None, labels = unique_labels
        )
        
        for i, label_idx in enumerate(unique_labels):
            # Get the recall value from the corresponding position in the results array
            recall_val = per_class_recall["recall"][i]
            # Translate the numeric ID to the biological host name
            label_name = self.id2label.int2str(int(label_idx))
            results[f"accuracy_{label_name}"] = recall_val
            
        return results
    


# ----- Shared Visualization Function -----
def log_advanced_visualizations(trainer, dataset, class_names, log_metrics=False):
    """
    Generates and logs Confusion Matrix and ROC Curve to WandB.
    If log_metrics is True, it also logs cleaned scalar metrics (Accuracy, F1, etc.)
    """
    print(f"Generating WandB Visualizations...")
    # predict() automatically runs compute_metrics and puts results in output.metrics
    outputs = trainer.predict(dataset)
    
    # Convert logits to probabilities (ROC) and class indices (CM)
    probs = F.softmax(torch.tensor(outputs.predictions), dim=-1).numpy()
    preds = np.argmax(outputs.predictions, axis=-1)
    actual = outputs.label_ids
    
    # Create a single dictionary to hold all data for WandB 
    log_dict = {
        "confusion_matrix": wandb.plot.confusion_matrix(
            y_true = actual, 
            preds = preds, 
            class_names = class_names
        ),
        "roc_curve": wandb.plot.roc_curve(
            y_true = actual, 
            y_probas = probs, 
            labels = class_names
        )
    }

    # Add cleaned scalar metrics only if requested
    if log_metrics:
        # Strip prefixes to ensure clean names in the WandB dashboard
        clean_metrics = {
            k.replace("test_", "").replace("eval_", ""): v 
            for k, v in outputs.metrics.items()
        }
        log_dict.update(clean_metrics) # Merge numbers into the same dictionary 
    
    # Log everything in ONE single call to maintain the same W&B Step
    wandb.log(log_dict)

    return outputs.metrics # Return metrics in case we need them



def predict_sequences(df, model_path, batch_size=16):
    """
    Predict host association for unlabeled HA sequences using a trained ESM classifier.
    """

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    id2label = model.config.id2label

    prediction_rows = []

    with torch.no_grad():
        for i in tqdm(range(0, len(df), batch_size)):
            batch_df = df.iloc[i: i + batch_size]
            batch_seqs = batch_df["sequence"].tolist()

            inputs = tokenizer(
                batch_seqs,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=1024
            ).to(device)

            
            outputs = model(**inputs)
            probabilities = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            predicted_label_ids = probabilities.argmax(axis=1)

            for j, row in enumerate(batch_df.itertuples()):
                pred_id = int(predicted_label_ids[j])
                predicted_host = id2label[pred_id] 

                result = {
                    "id": row.id, 
                    "length": row.length,
                    "predicted_host": predicted_host,
                }

                for class_id, label_name in id2label.items():
                    result[f"prob_{label_name}"] = round(probabilities[j, int(class_id)], 4)

                prediction_rows.append(result)

        return pd.DataFrame(prediction_rows) 



def generate_prepared_hash(preprocess_config, checkpoint):
    """
    Generate a deterministic hash from inputs that affect prepared data.

    Uses:
    - raw CSV file size and modification time
    - min_length
    - label_mapping
    - model checkpoint
    """

    raw_data_path = preprocess_config["input"]["dataset_csv"]

    if os.path.exists(raw_data_path):
        file_stat = os.stat(raw_data_path)
        data_fingerprint = {
            "path": raw_data_path,
            "size": file_stat.st_size,
            "mtime_ns": file_stat.st_mtime_ns,
        }
    else:
        raise FileNotFoundError(f"Raw data file not found: {raw_data_path}")

    min_length = preprocess_config.get("preprocessing", {}).get("min_length")

    label_mapping = preprocess_config.get("label_mapping", {})
    label_mapping_sorted = sorted(
        (str(host).strip().lower(), int(label))
        for host, label in label_mapping.items()
    )

    checkpoint = checkpoint

    hash_payload = {
        "data_fingerprint": data_fingerprint,
        "min_length": min_length,
        "label_mapping": label_mapping_sorted,
        "checkpoint": checkpoint,
    }

    hash_text = json.dumps(hash_payload, sort_keys=True)
    return hashlib.md5(hash_text.encode("utf-8")).hexdigest()[:8]

