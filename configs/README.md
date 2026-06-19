# Configuration Files

This directory contains the active YAML configuration files used by the pipeline.

The pipeline should be run from the project root directory, so relative paths in these files are interpreted relative to the project root.

## Files

- `preprocessing_config.yaml`  
  Defines the input CSV path, host-to-label mapping, and the minimum sequence length.

- `training_config.yaml`   
  Defines the model checkpoint, chronological training years, training hyperparameters, replay-buffer settings, evaluation settings, and W&B project settings. 

  This file controls whether training uses an internal validation split with early stopping, or whether final training is performed without validation on all available data for each year. It also supports year-specific epoch settings, allowing different numbers of training epochs for different years.

## Reproducibility

The files in this directory represent the current active configuration. They may be edited between runs when changing the dataset setup or training settings.

For each pipeline run, a snapshot of the active configuration files is saved under:

```text
pipeline_runs/<run_name>/configs/
```


