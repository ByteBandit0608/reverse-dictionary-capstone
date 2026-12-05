# Stage 6: MPNet Fine-Tuning

This directory contains the experimental results of task-specific MPNet fine-tuning for the Reverse Dictionary project.

## Contents

| File | Description |
|---|---|
| `STAGE_6_REPORT.md` | Detailed report of the fine-tuning experiment |
| `evaluation_results.json` | Evaluation results |
| `model_comparison.csv` | Model comparison results |
| `query_level_analysis.csv` | Query-level evaluation analysis |
| `statistical_analysis.json` | Statistical analysis |
| `training_triplets.csv` | Training triplets used for fine-tuning |

## Experiment Details

- **Base model:** `all-mpnet-base-v2`
- **Training triplets:** 20,000
- **Validation triplets:** 2,000
- **Test queries:** 500
- **Training epochs:** 2

## Fine-Tuned Model and Embeddings

The fine-tuned MPNet model and embedding matrices are stored separately as large artifacts and are available through the project's GitHub Release.

**Download:** https://github.com/ByteBandit0608/reverse-dictionary-capstone/releases/tag/v1.0.0
