# Casual-description results

## Evaluation setup

We evaluated 100 casual descriptions of held-out target words: 50 tagged single-meaning and 50 multiple-meaning. The search index was the full cleaned dictionary, including each target word's own definitions. This reflects a normal user search. The index contains 135,907 definition rows and 95,286 headwords.

The descriptions were prepared using a mix of AI assistance and manual writing or editing; 20 were read by hand. A case-insensitive exact-match scan found no target-word mentions. Results use strict target-word matching. The 95% confidence intervals come from 10,000 bootstrap resamples of the 100 queries (seed 2026).

## Results

| Method | Recall@1 | Recall@10 | Recall@100 | Median rank |
|---|---:|---:|---:|---:|
| BM25 | 0.120 [0.06, 0.19] | 0.260 [0.18, 0.35] | 0.470 [0.37, 0.57] | 134.5 [52, 451.5] |
| Pretrained MPNet | 0.200 [0.12, 0.28] | 0.460 [0.36, 0.56] | 0.740 [0.65, 0.82] | 13 [9, 32] |
| Fine-tuned MPNet | 0.170 [0.10, 0.25] | 0.380 [0.29, 0.48] | 0.690 [0.60, 0.78] | 24.5 [13.5, 50] |

## Paired differences

Each difference is first method minus second, calculated on the same bootstrap samples. For median rank, a negative difference favors the first method.

| Comparison | Recall@1 diff [95% CI] | Recall@10 diff [95% CI] | Recall@100 diff [95% CI] | Median-rank diff [95% CI] |
|---|---:|---:|---:|---:|
| Pretrained MPNet − BM25 | +0.080 [+0.010, +0.150] | +0.200 [+0.100, +0.300] | +0.270 [+0.170, +0.380] | −121.5 [−426.5, −42.5] |
| Fine-tuned MPNet − BM25 | +0.050 [−0.020, +0.120] | +0.120 [+0.020, +0.220] | +0.220 [+0.110, +0.330] | −110.0 [−412.0, −31.5] |
| Fine-tuned MPNet − Pretrained MPNet | −0.030 [−0.100, +0.040] | −0.080 [−0.170, +0.010] | −0.050 [−0.120, +0.020] | +11.5 [−1.0, +33.5] |

Pretrained MPNet has the highest point estimates. The paired intervals for fine-tuned versus pretrained MPNet all include zero, so this sample does not establish a clear difference between those models. Fine-tuned MPNet improves over BM25 on Recall@10, Recall@100, and median rank; its Recall@1 difference is uncertain.

## How this differs from the fixed 500-query benchmark

The 500-query benchmark removes the query's own dictionary row before ranking (leave-one-out). This casual test keeps the full dictionary, including the target word's definitions. The query sets and protocols differ, so their recall values should not be compared directly. See [`bootstrap_ci.md`](bootstrap_ci.md) for the 500-query results and paired comparisons.