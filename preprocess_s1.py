import yaml
import pandas as pd
from datasets import Dataset
import argparse

def validate_required_columns(df, required_columns):  
    missing = [col for col in required_columns if col not in df.columns]  
    if missing:  
        raise ValueError(f"Missing required columns in input CSV: {missing}")  

def main():
    parser = argparse.ArgumentParser(description="Preprocess a CSV of influenza HA sequences; host labels are assigned "
                                    "from the YAML label_mapping configuration.")
    parser.add_argument("--config_preprocess",  required=True, help="Path to the YAML preprocess configuration file")
    #parser.add_argument("--min_length", type=int, default=560, help="Min length filtering for HA sequences")    
    parser.add_argument("--output", default="processed_dataset", help="Path to save the final Arrow dataset")
    args = parser.parse_args()

    # Load YAML configuration 
    with open(args.config_preprocess, 'r') as f:
        config = yaml.safe_load(f)
    
    
    # Load input CSV
    dataset_csv = config["input"]["dataset_csv"]  
    print(f"Loading input dataset from: {dataset_csv}")  
    df = pd.read_csv(dataset_csv)

    # ----- Validate required columns -----
    required_columns = ["id", "sequence", "year", "host"]
    validate_required_columns(df, required_columns)
    missing_mask = df[required_columns].isna()

    if missing_mask.any().any():
        bad_rows = df[missing_mask.any(axis=1)][required_columns].head()
        raise ValueError(
            f"Missing values found in required columns. Examples:\n{bad_rows}"
        )


    # Normalize sequence format, host names and calculate length 
    df["sequence"] = df["sequence"].astype(str).str.upper()
    df["host"] = df["host"].astype(str).str.strip().str.lower()
    df["length"] = df["sequence"].str.len() 
    
    
    # ----- Validate and normalize year -----  
    df["year"] = pd.to_numeric(df["year"], errors="coerce")  
    
    if df["year"].isna().any():  
        bad_rows = df[df["year"].isna()][["id"]].head()  
        raise ValueError(f"Some rows have invalid or missing year values. Examples:\n{bad_rows}")  
    df["year"] = df["year"].astype(int) 


    # ----- Create numeric labels from host names using YAML mapping -----
    label_mapping = {
        str(host).strip().lower(): int(label)
        for host, label in config["label_mapping"].items()
    } 
    df["label"] = df["host"].map(label_mapping)  

    if df["label"].isna().any():  
        unknown_hosts = sorted(df.loc[df["label"].isna(), "host"].unique())  
        raise ValueError(f"Unknown host values found in CSV: {unknown_hosts}. Check label_mapping in YAML.")  

    df["label"] = df["label"].astype(int)  


    # Sort by year for chronological processing 
    df = df.sort_values(by="year").reset_index(drop=True)  


    # ----- DUPLICATE HANDLING -----:
    # If identical sequences have the same label, keep only the earliest representative
    df = df.drop_duplicates(subset=["sequence", "label"], keep="first") 
    # Remove identical sequences that appear with conflicting labels (ambiguous data)
    df = df.drop_duplicates(subset="sequence", keep=False) 

    # ----- Length filtering (typical for full HA segments) -----
    preprocessing_cfg = config.get("preprocessing", {})
    if "min_length" not in preprocessing_cfg:
        raise ValueError("Missing 'preprocessing.min_length' in YAML config.")

    try:
        min_length = int(preprocessing_cfg["min_length"])
    except (TypeError, ValueError):
        raise ValueError(
            f"'preprocessing.min_length' must be a positive integer. "
            f"Found: {preprocessing_cfg['min_length']}"
        )

    if min_length < 1:
        raise ValueError(f"'preprocessing.min_length' must be >= 1. Found: {min_length}")

    df = df[df["length"] >= min_length].reset_index(drop=True)

    print(f"Final dataset size: {len(df)} sequences.")  
    print("Host distribution:")  
    print(df["host"].value_counts())  
    print("Year range:", df["year"].min(), "-", df["year"].max())  
        
    
    # Convert to Hugging Face Dataset format and save
    ds = Dataset.from_pandas(df.reset_index(drop=True))
    ds.save_to_disk(args.output)
    print(f"Success! Dataset saved to: {args.output}")

if __name__ == "__main__":
    main()