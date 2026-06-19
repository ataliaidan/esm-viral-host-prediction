import torch
import numpy as np
import os
from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding
from datasets import load_from_disk
from torch.utils.data import DataLoader
import argparse
from tqdm import tqdm

def main():
    parser = argparse.ArgumentParser(description="Extract mean ESM-2 embeddings")
    parser.add_argument("--tokenized_path", default="tokenized_dataset", help="Path to tokenized dataset")
    parser.add_argument("--checkpoint", default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--output_dir", default="embeddings", help="Directory to save embedding files")  
    parser.add_argument("--output_filename", default="mean_embeddings_results.parquet", help="Name of the output parquet file to save inside the /embeddings directory")
    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Using {device} device")

    # ----- Load Data, Model and Tokenizer -----
    print("Loading model, tokenizer and dataset...")
    tokenized_ds = load_from_disk(args.tokenized_path)
    # Set format for PyTorch, keeping only necessary columns for the DataLoader
    tokenized_ds.set_format(type="torch", columns=["input_ids", "attention_mask"])
    model = AutoModel.from_pretrained(args.checkpoint).to(device)
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    model.eval()


    # ----- Extract mean Embeddings -----
    all_embeddings = []
    eval_dataloader = DataLoader(tokenized_ds, batch_size=args.batch_size, collate_fn=data_collator)
    with torch.no_grad():
        for batch in tqdm(eval_dataloader):
            # Move data to GPU
            inputs = {k: v.to(device) for k, v in batch.items() if k in ["input_ids", "attention_mask"]}
            outputs = model(**inputs)
            last_hidden_state = outputs.last_hidden_state # Shape: [batch, seq_len, hidden_dim]

            # ---- Mean Pooling ----
            # Expand attention_mask to match embedding dimensions [batch, seq_len, 1]
            mask = inputs["attention_mask"].unsqueeze(-1)
            # Sum embeddings while ignoring padding, then divide by actual sequence length
            # sum over dimension 1 (sequence length). Shape: [batch, hidden_dim]
            summed_embeddings = (last_hidden_state * mask).sum(1) 
            actual_lengths = mask.sum(1)
            mean_pooled = summed_embeddings / actual_lengths
            # Move results to CPU and convert to numpy to free up GPU memory
            all_embeddings.append(mean_pooled.cpu().numpy()) 
        
    
    # Combine all batches into one large matrix: [total_sequences, hidden_dim]
    embeddings_matrix = np.vstack(all_embeddings)
    print(f"Extraction complete. Embedding matrix shape: {embeddings_matrix.shape}")

    # ----- Data Integration ----- 
    # Select original metadata columns to keep in the final report
    cols_to_keep = ["host", "year", "id"]
    existing_cols = [c for c in cols_to_keep if c in tokenized_ds.column_names]
    final_df = tokenized_ds.select_columns(existing_cols).to_pandas()
    final_df["mean_embedding"] = list(embeddings_matrix)
    
    embeddings_dir = args.output_dir 
    os.makedirs(embeddings_dir, exist_ok=True)

    output_filename = os.path.basename(args.output_filename)
    output_path = os.path.join(embeddings_dir, output_filename)
    
    final_df.to_parquet(output_path, index=False)
    print(f"Saved complete dataset to {output_path}")

if __name__ == "__main__":
    main()

