import argparse
from utils import parse_fasta_sequences, predict_sequences
import os 


def main():
    parser = argparse.ArgumentParser(description="Predict Viral Host for new sequences")
    parser.add_argument("--fasta", required=True, help="Path to input FASTA file")
    parser.add_argument("--model_path", required=True, help="Path to the trained model directory")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for model inference")
    parser.add_argument("--output_filename", default="new_sequence_predictions.csv", help="Name of the output CSV file to save inside the results/ directory")
    parser.add_argument("--results_dir", default="results", help="Directory to save prediction CSV")
    
    args = parser.parse_args()

    print(f"Loading sequences from: {args.fasta}")
    df = parse_fasta_sequences(args.fasta)
    print(f"Loaded {len(df)} sequences.")
    

    print(f"Loading model from: {args.model_path}")
    print(
    f"\n{'=' * 80}\n"
    "Note: The model is expected to be more reliable for sequences that are similar\n"
    "in length and composition to the sequences it was trained on.\n"
    "Predictions for substantially shorter or partial sequences may be less reliable.\n"
    f"{'=' * 80}\n" 
    )

    predictions_df = predict_sequences(
        df=df,
        model_path=args.model_path,
        batch_size=args.batch_size
    )

    results_dir = args.results_dir
    os.makedirs(results_dir, exist_ok=True)

    output_filename = os.path.basename(args.output_filename)
    output_path = os.path.join(results_dir, output_filename)

    predictions_df.to_csv(output_path, index=False)

    print(f"Saved predictions to: {output_path}")


if __name__ == "__main__":
    main() 


