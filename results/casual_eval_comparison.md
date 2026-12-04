# Casual-description evaluation (Goal 2)

## Setup

- 100 casual descriptions of frozen test words: 50 tagged single-meaning and 50 tagged multiple-meaning.
- Retrieval index: full cleaned OPTED dictionary, including all rows for each target word.
- Cleaned index: 135,907 definition rows and 95,286 headwords.
- Metrics use the strict target-word match. 95% intervals are percentile bootstrap intervals over the 100 queries (10,000 resamples, seed 2026).

## Casual descriptions: full dictionary, targets included

| Method | Recall@1 | Recall@10 | Recall@100 | Median rank |
|---|---:|---:|---:|---:|
| BM25 | 0.120 [0.06, 0.19] | 0.260 [0.18, 0.35] | 0.470 [0.37, 0.57] | 134.5 [52, 451.5] |
| Pretrained MPNet | 0.200 [0.12, 0.28] | 0.460 [0.36, 0.56] | 0.740 [0.65, 0.82] | 13 [9, 32] |
| Fine-tuned MPNet | 0.170 [0.10, 0.25] | 0.380 [0.29, 0.48] | 0.690 [0.60, 0.78] | 24.5 [13.5, 50] |

## Frozen 500: leave-one-out reference

The 500-query results below remove the query's own dictionary row. Their 95% intervals come from the existing 10,000-resample bootstrap results.

| Method | Recall@1 | Recall@10 | Recall@100 | Median rank |
|---|---:|---:|---:|---:|
| BM25 | 0.044 [0.026, 0.062] | 0.148 [0.118, 0.180] | 0.320 [0.280, 0.362] | 958 [509, 1000] |
| Pretrained MPNet | 0.050 [0.032, 0.070] | 0.168 [0.136, 0.202] | 0.392 [0.348, 0.436] | 335 [214, 518] |

The Stage 6 report gives fine-tuned MPNet point estimates on the frozen 500 of Recall@1/10/100 = 0.058/0.210/0.418 and median rank 250. Its 500-query bootstrap intervals are not included here; Goal 1 still needs to provide the reproducible comparison and intervals.

## Paired differences on the 100 casual queries

10,000 paired bootstrap resamples (seed 2026); both methods in a comparison use the same resampled query rows. Recall difference is first method minus second (positive favours the first); median-rank difference is also first minus second (negative favours the first).

| Paired comparison | Recall@1 difference | Recall@10 difference | Recall@100 difference | Median-rank difference |
|---|---:|---:|---:|---:|
| Pretrained MPNet − BM25 | +0.080 [+0.010, +0.150] | +0.200 [+0.100, +0.300] | +0.270 [+0.170, +0.380] | −121.5 [−426.5, −42.5] |
| Fine-tuned MPNet − BM25 | +0.050 [−0.020, +0.120] | +0.120 [+0.020, +0.220] | +0.220 [+0.110, +0.330] | −110.0 [−412.0, −31.5] |
| Fine-tuned MPNet − Pretrained MPNet | −0.030 [−0.100, +0.040] | −0.080 [−0.170, +0.010] | −0.050 [−0.120, +0.020] | +11.5 [−1.0, +33.5] |

The paired intervals indicate that pretrained MPNet beats BM25 on all four measures for this sample. Fine-tuned MPNet beats BM25 on Recall@10, Recall@100 and median rank; the Recall@1 difference is uncertain. The fine-tuned versus pretrained intervals all include zero, so this sample does not establish a reliable difference between those two models.

## Interpretation and caveats

- On the 100 casual queries, pretrained MPNet has the highest point estimates. The paired comparison does not establish a reliable difference between pretrained and fine-tuned MPNet.
- Do not interpret the higher casual-query scores as an improvement over the frozen-500 scores. The query sets differ, and the casual run includes the target's dictionary rows while the frozen-500 reference is leave-one-out.
- Keep the protocols labelled separately in the presentation/report. The casual-query protocol is the one intended to represent a real user search.
- Preserve the exact generation prompt and provenance record with the CSV. The user reports personally checking descriptions but did not mark the review status; record the exact number checked in the provenance file. Do not claim all 20 were checked unless that is confirmed.
