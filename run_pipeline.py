import argparse
import subprocess
import sys
import logging
import time
from datetime import datetime  
import os 
import yaml
import shutil 
import json  
from utils import (
    generate_prepared_hash,
)


# Configure the Logger to know exactly what is happening and when
logging.basicConfig(
    level = logging.INFO,
    format = '%(asctime)s | %(levelname)s | %(message)s',
    datefmt = '%Y-%m-%d %H:%M:%S'
)

def tsne_cache_files_exist(csv_path, combined_fig_path, grid_fig_path):  
    """Return True only if all expected t-SNE cache files exist."""  
    return all(  
        os.path.exists(path)  
        for path in [csv_path, combined_fig_path, grid_fig_path]  
    )  

def run_script(script_name, args=None):
    """
    Runs a separate Python script.
    If the script fails, it halts the entire pipeline.
    """
    if args is None:
        args = []
        
    command = ["python", script_name] + args
    command_str = " ".join(command)
    
    logging.info(f"Starting step: {command_str}")
    start_time = time.time()
    
    try:
        # check=True ensures that if the script fails (Exit code != 0), an exception is raised immediately
        subprocess.run(command, check=True)
        
        elapsed_time = time.time() - start_time
        logging.info(f"Finished: {script_name} (Took {elapsed_time:.2f} seconds)\n" + "-"*50)
        
    except subprocess.CalledProcessError as e:
        logging.error(f"FAILED: {script_name} crashed. Pipeline aborted.")
        logging.error(f"Error details: {e}")
        sys.exit(1) # Exit the program with an error code


def main():
    logging.info("Starting the full Viral Host Prediction Pipeline\n" + "="*50)
    parser = argparse.ArgumentParser(
        description="Run full influenza host-classification pipeline from the project root directory"
        )   
    
    parser.add_argument("--run_name", default=None, help="Optional run name. If not provided, a timestamped run name is created.")  
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--perplexity", type=int, default=50)
    parser.add_argument("--skip_tsne", action="store_true")

    args = parser.parse_args()

    # ----- Fixed project-level paths -----  
    # The pipeline should be run from the project root directory.  
    output_root = "pipeline_runs"  
    config_preprocess_path = "configs/preprocessing_config.yaml"  
    training_config_path = "configs/training_config.yaml" 
      
    # ----- Load active configs -----  
    with open(config_preprocess_path, "r") as f:  
        preprocess_config = yaml.safe_load(f)  

    # Load training config to keep model checkpoint consistent across tokenization, embeddings, and training. 
    with open(training_config_path, "r") as f:  
        training_config = yaml.safe_load(f)  
    checkpoint = training_config["model"]["checkpoint"] 


    # ----- Build deterministic prepared-data directory ----- 
    prepared_root = os.path.join("data", "prepared") 
    prepared_hash = generate_prepared_hash(preprocess_config, checkpoint) 
    logging.info(f" Generated Data Hash Key: {prepared_hash}")
    prepared_data_dir = os.path.join(prepared_root, f"hash_{prepared_hash}")
    logging.info(f"Prepared data directory: {prepared_data_dir}")


    
    # ----- Setup run directory -----  
    # If run_name not provided, a timestamped run name is created
    if args.run_name is None:  
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")  
    else:  
        run_name = args.run_name  

    run_dir = os.path.join(output_root, run_name)  
    os.makedirs(run_dir, exist_ok=True)  
    logging.info(f"Run directory: {run_dir}") 
    logging.info(f"Model checkpoint: {checkpoint}")   

    # ----- Save configuration snapshot for reproducibility -----  
    run_configs_dir = os.path.join(run_dir, "configs")  
    os.makedirs(run_configs_dir, exist_ok=True)  

    shutil.copy2(
        config_preprocess_path,
        os.path.join(run_configs_dir, os.path.basename(config_preprocess_path))
    )  

    shutil.copy2(
        training_config_path,
        os.path.join(run_configs_dir, os.path.basename(training_config_path))
    )  

    run_metadata = {  
        "run_name": run_name,  
        "run_dir": run_dir,  
        "config_preprocess": config_preprocess_path,  
        "training_config": training_config_path,  
        "checkpoint": checkpoint,  
        "prepared_hash": prepared_hash,  
        "embedding_batch_size": args.batch_size,  
        "perplexity": args.perplexity,  
        "prepared_data_dir": prepared_data_dir,  
        "skip_tsne": args.skip_tsne,
    }  

    with open(os.path.join(run_dir, "run_metadata.json"), "w") as f:  
        json.dump(run_metadata, f, indent=2)  


    # ----- Project-level reusable prepared-data paths -----
    os.makedirs(prepared_data_dir, exist_ok=True)  
    processed_ds_path = os.path.join(prepared_data_dir,  "processed_dataset")
    tokenized_ds_path = os.path.join(prepared_data_dir, "tokenized_dataset")
    embeddings_dir = os.path.join(prepared_data_dir,  "embeddings")

    embeddings_filename = "mean_embeddings_results.parquet"  
    embeddings_path = os.path.join(embeddings_dir, embeddings_filename)  

    tsne_cache_dir = os.path.join(  
        prepared_data_dir,  
        "tsne",  
        f"perplexity_{args.perplexity}"  
    )  

    # ----- Run-specific output paths ----- 
    results_dir = os.path.join(run_dir, "results")  
    figures_dir = os.path.join(run_dir, "figures")  
    training_outputs_path = os.path.join(run_dir, "trained_models")  

    os.makedirs(results_dir, exist_ok=True)  
    os.makedirs(figures_dir, exist_ok=True)  



    # ==========================================
    # Step 1: Initial data preprocessing 
    # ==========================================
    if os.path.exists(processed_ds_path) and os.listdir(processed_ds_path):  
        logging.info(f"Using existing processed dataset: {processed_ds_path}")  
    else: 
        run_script("preprocess_s1.py", [
            "--config_preprocess", config_preprocess_path, 
            "--output", processed_ds_path
            ])
    
    
    # ==========================================
    # Step 2: Tokenization
    # ==========================================
    if os.path.exists(tokenized_ds_path) and os.listdir(tokenized_ds_path):
        logging.info(f"Using existing tokenized dataset: {tokenized_ds_path}") 
    else: 
        run_script("tokenize_dataset_s2.py", [
            "--config_preprocess", config_preprocess_path, 
            "--checkpoint", checkpoint,
            "--dataset_path", processed_ds_path,
            "--output_path", tokenized_ds_path
            ])
    
    # ==========================================
    # Steps 3-4: Embeddings and t-SNE 
    # ==========================================
    if not args.skip_tsne:
        # Step 3: Extract Mean ESM Embeddings 
        if os.path.exists(embeddings_path): 
            logging.info(f"Using existing ESM embeddings: {embeddings_path}") 
        else: 
            run_script("extract_mean_embeddings_s3.py", [
                "--tokenized_path", tokenized_ds_path,
                "--checkpoint", checkpoint,
                "--batch_size", str(args.batch_size),
                "--output_dir", embeddings_dir,
                "--output_filename", embeddings_filename
                ])
        
        # Step 4: t-SNE Visualization 
        tsne_csv_name = f"tsne_coordinates_perplexity_{args.perplexity}.csv"  
        tsne_combined_name = f"tsne_combined_perplexity_{args.perplexity}.png" 
        tsne_grid_name = f"tsne_year_grid_perplexity_{args.perplexity}.png"  

        tsne_cache_csv_path = os.path.join(tsne_cache_dir, tsne_csv_name)  
        tsne_cache_combined_path = os.path.join(tsne_cache_dir, tsne_combined_name)  
        tsne_cache_grid_path = os.path.join(tsne_cache_dir, tsne_grid_name)  

        if tsne_cache_files_exist(tsne_cache_csv_path, tsne_cache_combined_path, tsne_cache_grid_path):  
            logging.info(f"Using existing t-SNE outputs for perplexity {args.perplexity}")  
        else: 
            os.makedirs(tsne_cache_dir, exist_ok=True)
            run_script("embedding_explorer_via_tsne_s4.py", [
                "--embeddings_path", embeddings_path,
                "--perplexity", str(args.perplexity),
                "--results_dir", tsne_cache_dir,  
                "--figures_dir", tsne_cache_dir  
                ])
        # Copy t-SNE outputs from prepared-data cache into current run outputs  
        shutil.copy2(tsne_cache_csv_path, os.path.join(results_dir, tsne_csv_name))  
        shutil.copy2(tsne_cache_combined_path, os.path.join(figures_dir, tsne_combined_name))  ##!
        shutil.copy2(tsne_cache_grid_path, os.path.join(figures_dir, tsne_grid_name))  


    
    # ==========================================    
    # Step 5: Model training
    # ==========================================
    run_script("train_chronological_s5.py", [
        "--config", training_config_path,
        "--dataset_path", tokenized_ds_path,
        "--output_path", training_outputs_path,
        "--results_dir", results_dir 
        ])
    

    # =================================================
    # Step 6: Evaluation and future time generalization
    # =================================================
    run_script("eval_future_generalization_s6.py", [
        "--config", training_config_path,
        "--dataset_path", tokenized_ds_path,
        "--input_path", training_outputs_path,
        "--results_dir", results_dir  
        ])
    
    logging.info("All steps completed successfully! The pipeline is finished.")

if __name__ == "__main__":
    main()
    
