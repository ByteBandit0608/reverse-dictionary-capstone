# Model Table with 95% Bootstrap Confidence Intervals

All models are evaluated on the same 500 fixed test queries,
using leave-one-out retrieval and strict scoring.

Bootstrap procedure: 10,000 resamples of queries with replacement,
seed 2026. The same resamples are used for every method.

| Method | R@1 | R@10 | R@100 | Median rank |
|---|---|---|---|---|
| BM25 | 0.044 [0.026, 0.062] | 0.148 [0.118, 0.180] | 0.320 [0.280, 0.362] | 958 [509, 1000] |
| TF-IDF | 0.046 [0.028, 0.066] | 0.158 [0.126, 0.190] | 0.348 [0.306, 0.390] | 912 [440, 1000] |
| BGE-base-en-v1.5 | 0.038 [0.022, 0.056] | 0.172 [0.140, 0.206] | 0.382 [0.340, 0.426] | 367 [184, 545] |
| all-MiniLM-L6-v2 | 0.044 [0.026, 0.062] | 0.164 [0.132, 0.198] | 0.380 [0.338, 0.422] | 290 [200, 442] |
| Original MPNet | 0.050 [0.032, 0.070] | 0.168 [0.136, 0.202] | 0.392 [0.348, 0.436] | 335.5 [214, 518] |
| **Fine-tuned MPNet** | **0.058 [0.038, 0.080]** | **0.216 [0.182, 0.252]** | **0.418 [0.376, 0.462]** | **241.5 [144.5, 351.5]** |

## Paired Difference Against BM25

Differences are calculated within the same bootstrap resamples.
An interval excluding zero indicates a statistically significant
difference at the 95% confidence level.

| Method | R@1 diff | R@10 diff | R@100 diff | Median rank diff |
|---|---|---|---|---|
| TF-IDF | +0.002 [-0.014, +0.018] | +0.010 [-0.014, +0.034] | +0.028 [+0.010, +0.048] * | -46 [-286, +119] |
| BGE-base-en-v1.5 | -0.006 [-0.024, +0.012] | +0.024 [-0.008, +0.056] | +0.062 [+0.020, +0.102] * | -591 [-767, -204] * |
| all-MiniLM-L6-v2 | +0.000 [-0.020, +0.020] | +0.016 [-0.016, +0.050] | +0.060 [+0.020, +0.102] * | -668 [-751, -252] * |
| Original MPNet | +0.006 [-0.014, +0.026] | +0.020 [-0.014, +0.056] | +0.072 [+0.028, +0.114] * | -622 [-742, -230] * |
| **Fine-tuned MPNet** | **+0.014 [-0.012, +0.040]** | **+0.068 [+0.028, +0.108]*** | **+0.098 [+0.052, +0.144]*** | **-716.5 [-805, -287.5]*** |

## Paired Difference: Fine-tuned MPNet Against Original MPNet

| Metric | Difference | 95% CI |
|---|---|---|
| R@1 | +0.008 | [-0.016, +0.032] |
| R@10 | +0.048 | [+0.012, +0.084] * |
| R@100 | +0.026 | [-0.014, +0.066] |
| Median rank | -94.0 | [-231.0, +24.5] |

## Notes

- Recall values are proportions; paired recall differences are expressed
  as absolute differences in proportion.
- Median-rank point estimates are calculated directly from the original
  500 test queries, with missing ranks capped at 1000.
- Confidence intervals are percentile intervals from 10,000 paired
  bootstrap resamples.
- For paired comparisons, the point estimate is the observed difference
  between the original test-set metrics. Confidence intervals are
  calculated from the paired bootstrap differences.
- An interval containing zero does not establish a statistically
  significant difference at the 95% level.
- Bootstrap intervals describe query-sampling uncertainty; they do not
  include variation from retraining the model with different random seeds.

* The 95% confidence interval excludes zero.
