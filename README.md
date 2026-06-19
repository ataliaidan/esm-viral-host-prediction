# Chronological Viral Host Prediction using Protein Language Models (ESM-2)

## Description

An end-to-end deep learning pipeline for predicting viral host association from influenza hemagglutinin (HA) protein sequences.

The pipeline supports chronological host-classification training, future-year generalization evaluation, ESM mean embedding extraction, t-SNE visualization, and prediction on new unlabeled FASTA sequences.

It uses Meta’s ESM-2 protein language model in a year-by-year training framework. At each step, the model is trained mainly on sequences from the current year, while a replay buffer of sequences from previous years is used to help retain information learned from previous years.

After each year-specific model is trained, it is evaluated on sequences from the following year that were not seen during training. 

This chronological evaluation is more appropriate for evolving influenza sequence data than a random train-test split, because it tests whether the model can generalize to future viral sequences rather than to randomly held-out samples from the same time period.

## Installation

Create and activate a Python environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

The project uses PyTorch, Hugging Face Transformers, Hugging Face Datasets, ESM-2 models, Weights & Biases, scikit-learn, pandas, NumPy, matplotlib, seaborn, and Biopython.

### Weights & Biases

Training and evaluation metrics are logged to Weights & Biases.
Before running the full pipeline, log in to W&B:

```bash
wandb login
``` 
In Google Colab, you can run:

```python
import wandb
wandb.login()
```

## Usage

### Running the Full Pipeline

Run all commands from the project root directory. 

```bash
python run_pipeline.py
```
This creates a timestamped run directory:

```text
pipeline_runs/run_YYYYMMDD_HHMMSS/
```

To choose a custom run name:

```bash
python run_pipeline.py --run_name h1n1_experiment 
``` 

To skip t-SNE embedding extraction and visualization for a run:

```bash
python run_pipeline.py --run_name h1n1_experiment --skip_tsne
``` 

To change the embedding extraction batch size or t-SNE perplexity:
```bash
python run_pipeline.py --run_name h1n1_experiment --batch_size 16 --perplexity 50
```

The `--batch_size` argument controls the batch size used during mean ESM embedding extraction. Training batch size is configured separately in `configs/training_config.yaml`.

## Inputs 

The pipeline expects two types of project-level inputs:

- Raw sequence data under `data/raw/`
- Active configuration files under `configs/`

### Raw Input Data

Raw influenza HA sequence files are not included in this repository due to database-specific data-sharing terms and file size considerations.

To use the pipeline, prepare a CSV file with the following columns:

| Column     | Description                                         |
| ---------- | --------------------------------------------------- |
| `id`       | Unique sequence identifier                          |
| `sequence` | Amino acid HA sequence                              |
| `year`     | Collection year                                     |
| `host`     | Host category, such as `human`, `swine`, or `avian` |

Host labels are assigned through `configs/preprocessing_config.yaml`, for example:
label_mapping:
  swine: 0
  human: 1

Raw input data should be placed under:

```text
data/raw/
``` 
More details are provided in `data/README.md` and `configs/README.md`.

### Configuration Files

The pipeline uses the active configuration files under:

- `configs/preprocessing_config.yaml`
- `configs/training_config.yaml`

`preprocessing_config.yaml` defines the input CSV path, host-to-label mapping, and the minimum sequence length.

`training_config.yaml` defines the model checkpoint, chronological training years, training hyperparameters, replay-buffer settings, evaluation settings, and W&B project settings.

A snapshot of these configuration files is saved inside each run directory:

```text
pipeline_runs/<run_name>/configs/
``` 
More details are provided in `configs/README.md`.

## Outputs

Each pipeline run creates a run-specific output directory under:

```text
pipeline_runs/<run_name>/
``` 
This directory contains CSV summaries, t-SNE visualizations, trained models, a configuration snapshot, and run metadata.

The CSV outputs summarize the chronological training process, future-year generalization performance, t-SNE coordinates, and predictions for new unlabeled FASTA sequences.

The figure outputs include t-SNE visualizations of mean ESM embeddings, showing how sequences are organized by host and collection year in the embedding space.

Additional evaluation visualizations, such as ROC curves and confusion matrices, are logged to Weights & Biases during training and evaluation.

More details are provided in `results/README.md` and `figures/README.md`. 

### Prepared Data Cache

Reusable prepared data are generated automatically under:

```text
data/prepared/hash_<prepared_hash>/
```
The <prepared_hash> is a short deterministic identifier generated by the pipeline from information that affects the prepared data, including the raw data file fingerprint, minimum sequence length, host-to-label mapping, and model checkpoint. This allows the pipeline to distinguish between different prepared-data versions automatically.

This prepared-data directory contains the processed dataset, tokenized dataset, mean ESM embeddings, and cached t-SNE outputs.

If the same prepared data already exist, the pipeline reuses them instead of recomputing preprocessing, tokenization, embeddings, and t-SNE. Changing training-only hyperparameters, such as learning rate, number of epochs, training batch size, early-stopping patience, or replay-buffer ratio, does not require regenerating the prepared data.

If the raw input data, minimum sequence length, label mapping, or model checkpoint change, the pipeline generates a different prepared-data hash and creates a new prepared-data directory. 

## Examples

Selected example outputs and a possible interpretation of the H1N1 pipeline results are provided under [`examples/`](examples/).

See [`h1n1_results_interpretation.md`](examples/h1n1_results_interpretation.md) for a qualitative discussion of the t-SNE visualizations and chronological future-generalization results.

This directory may include representative t-SNE figures and selected CSV summaries exported from pipeline runs. These files are intended for demonstration and documentation purposes only.

## License 

This project is released under the MIT License. See the `LICENSE` file for details.
The license applies to the code in this repository.

Raw sequence data are not distributed with this repository and remain subject to the terms of the original data sources.