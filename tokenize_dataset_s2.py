from transformers import AutoTokenizer
from datasets import load_from_disk, ClassLabel
import argparse
import yaml


def main():
    parser = argparse.ArgumentParser(description="Tokenization script for Protein Language Models")
    parser.add_argument("--config_preprocess",  required=True, help="Path to the YAML preprocess configuration file")
    parser.add_argument("--dataset_path", default="processed_dataset", help="Path to the processed Arrow dataset directory")
    parser.add_argument("--checkpoint",  default= "facebook/esm2_t6_8M_UR50D", help="ESM-2 model checkpoint name")
    parser.add_argument("--output_path", default="tokenized_dataset", help="Path to save the final Arrow dataset")
    args = parser.parse_args()
    

    with open(args.config_preprocess, 'r') as f:
        config = yaml.safe_load(f)
    
    # -- Extract the label-to-host mapping as defined by the user -- 
    label_mapping = config["label_mapping"]  
    label_to_host = {int(label): host for host, label in label_mapping.items()}  
    
    # Create a sorted list of host names based on their numeric labels
    ordered_labels_names = [label_to_host[i] for i in sorted(label_to_host.keys())]
    
    # Load the cleaned dataset from the previous preprocessing step
    raw_ds = load_from_disk(args.dataset_path)
    
    # -- Update the Dataset Features with the new ClassLabel --
    # This converts the "label" column into a structured ClassLabel object
    # which stores the mapping internally and enables automated metrics.
    new_features = raw_ds.features.copy()
    new_features["label"] = ClassLabel(names = ordered_labels_names)
    # Apply the new features to the dataset
    raw_ds = raw_ds.cast(new_features)

    
    # Load tokenizer 
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint)

    def tokenize_function(batch):
        '''
        Tokenizes protein sequences. Supports batched input.
        '''
        return tokenizer(batch["sequence"], truncation=True, max_length=1024)

    print("Tokenizing sequences...")
    tokenized_ds = raw_ds.map(tokenize_function, batched=True)
    
    # Save the final tokenized dataset to disk
    tokenized_ds.save_to_disk(args.output_path)
    print(f"Tokenization complete! Saved to: {args.output_path}")


if __name__ == "__main__":
    main()


