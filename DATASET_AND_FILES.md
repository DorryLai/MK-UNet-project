# Dataset and File Policy

This repository is a curated GitHub upload version.

## Not Included

The following content is intentionally omitted:

- `dataset_acdc/`
  - dataset files are not uploaded
- `pyenv/`
  - local Python environment is not uploaded
- model weights such as `best_model.pth` and `best_model_improved.pth`
  - excluded to keep the repository lightweight

## Included

The following experiment artifacts are preserved:

- `results_original/metrics.txt`
- `results_original/training_log.csv`
- `results_improved/metrics_improved.txt`
- `results_improved/training_log.csv`
- `comparison/comparison_plots.png`
- `comparison/comparison_table.csv`
- `comparison/analysis.md`

These files are sufficient to explain the current project results without bundling large binaries.

## Recommendation

If you later upload this directory as a new GitHub repository:

1. keep the repository code-and-results focused
2. do not add local environment folders
3. do not add full datasets
4. only add model weights if your instructor explicitly requires them
