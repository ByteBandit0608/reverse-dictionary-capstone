# Reverse Dictionary Capstone

This project takes a short description and ranks dictionary words that could match it. We use the OPTED copy of Webster's 1913 dictionary and compare BM25, TF-IDF, pretrained sentence embeddings, and fine-tuned MPNet. There is also a small Gradio demo.

## Run the demo

From the repository folder, in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python src\fetch_assets.py
python app.py --check
python app.py
```

Open the local address printed by Gradio (normally `http://127.0.0.1:7860`). Enter a description; the page shows the top 10 words from the original and fine-tuned MPNet, with their best-matching definitions. The **Results table** tab shows the evaluation tables.

On Linux or macOS, activate the environment with `source .venv/bin/activate` and use `/` in paths.

`fetch_assets.py` downloads the fine-tuned model archive and both saved definition-vector files from the [v1.0.0 release](https://github.com/ByteBandit0608/reverse-dictionary-capstone/releases/tag/v1.0.0). Together they are about 1.2 GB. The first app run also downloads the original MPNet model from Hugging Face (about 440 MB). These are local files; do not commit them. If vectors are missing, the app will encode the full dictionary, which takes a while on CPU. `python app.py --check` is a quick way to check the models and vectors without opening the page.

## Data and test setup

The source file is `data/OPTED-Dictionary.csv`. It has 176,009 rows before cleaning. `src/rexdict.py` cleans it to 135,907 definitions for 95,286 headwords. The cleaning removes unusable rows, cross-reference-only entries, duplicates, and definitions that repeat their own headword. The same loader is used by the evaluation scripts.

The main test has 500 queries, split by headword with seed 2026. Its reported results use strict target-word matching and leave the query's own definition row out of the search. Other definitions for that word can still be retrieved. We use 10,000 paired bootstrap resamples for the 95% confidence intervals. These intervals describe variation across the test queries, not variation from retraining the model.

The separate casual test has 100 descriptions: 50 tagged single-meaning and 50 multiple-meaning. It searches the full dictionary, including the target word's definitions, to reflect a normal user search. This is a different test protocol, so its scores should not be compared directly with the 500-query leave-one-out scores.

The 100 casual descriptions were prepared using a mix of AI assistance and manual writing or editing. Twenty descriptions were read by hand, and a case-insensitive exact-match scan found no target-word mentions.

## Results

### Fixed 500-query test

Strict retrieval, leave-one-out protocol. Values are point estimates with 95% bootstrap intervals. The complete report is [`results/bootstrap_ci.md`](results/bootstrap_ci.md).

| Method | Recall@1 | Recall@10 | Recall@100 | Median rank |
|---|---:|---:|---:|---:|
| BM25 | 0.044 [0.026, 0.062] | 0.148 [0.118, 0.180] | 0.320 [0.280, 0.362] | 958 [509, 1000] |
| TF-IDF | 0.046 [0.028, 0.066] | 0.158 [0.126, 0.190] | 0.348 [0.306, 0.390] | 912 [440, 1000] |
| BGE-base-en-v1.5 | 0.038 [0.022, 0.056] | 0.172 [0.140, 0.206] | 0.382 [0.340, 0.426] | 367 [184, 545] |
| all-MiniLM-L6-v2 | 0.044 [0.026, 0.062] | 0.164 [0.132, 0.198] | 0.380 [0.338, 0.422] | 290 [200, 442] |
| Original MPNet | 0.050 [0.032, 0.070] | 0.168 [0.136, 0.202] | 0.392 [0.348, 0.436] | 335.5 [214, 518] |
| Fine-tuned MPNet | 0.058 [0.038, 0.080] | 0.216 [0.182, 0.252] | 0.418 [0.376, 0.462] | 241.5 [144.5, 351.5] |

Paired differences use the same bootstrap samples. Each difference is first method minus second; for median rank, a negative value favors the first method.

| Comparison | Recall@1 diff [95% CI] | Recall@10 diff [95% CI] | Recall@100 diff [95% CI] | Median-rank diff [95% CI] |
|---|---:|---:|---:|---:|
| Fine-tuned MPNet − BM25 | +0.014 [−0.012, +0.040] | +0.068 [+0.028, +0.108] | +0.098 [+0.052, +0.144] | −716.5 [−805, −287.5] |
| Fine-tuned MPNet − Original MPNet | +0.008 [−0.016, +0.032] | +0.048 [+0.012, +0.084] | +0.026 [−0.014, +0.066] | −94 [−231, +24.5] |

### Casual-description test

Full dictionary, including target-word entries. Values are point estimates with 95% bootstrap intervals. See [`results/casual_eval_comparison.md`](results/casual_eval_comparison.md) for the paired results.

| Method | Recall@1 | Recall@10 | Recall@100 | Median rank |
|---|---:|---:|---:|---:|
| BM25 | 0.120 [0.06, 0.19] | 0.260 [0.18, 0.35] | 0.470 [0.37, 0.57] | 134.5 [52, 451.5] |
| Pretrained MPNet | 0.200 [0.12, 0.28] | 0.460 [0.36, 0.56] | 0.740 [0.65, 0.82] | 13 [9, 32] |
| Fine-tuned MPNet | 0.170 [0.10, 0.25] | 0.380 [0.29, 0.48] | 0.690 [0.60, 0.78] | 24.5 [13.5, 50] |

On the casual set, pretrained MPNet has the highest point estimates. The paired intervals do not establish a clear difference between pretrained and fine-tuned MPNet on this sample.

## Re-running the evaluations

Run commands from the repository root. Some steps encode all dictionary definitions and can take a long time on CPU. Existing vector caches are saved as `.npy` files and reused when possible.

```powershell
python src\run_all.py
```

This runs the split, BM25/TF-IDF baselines, POS analysis, and error analysis. It does **not** run the dense models, fine-tuning, bootstrap intervals, or casual evaluation. Those steps are separate:

```powershell
python src\run_dense.py
python src\bootstrap_ci.py --B 10000
```

To train and evaluate fine-tuned MPNet (training data is under `results/stage6_finetuning/`):

```powershell
python -m pip install datasets
python src\train_mpnet.py
python src\evaluate_finetuned.py --model-dir artifacts\mpnet_finetuned_final
```

To run the casual test, first run BM25 and pretrained MPNet, then add the fine-tuned results using the saved release vectors:

```powershell
python src\evaluate_casual_queries.py --models sentence-transformers/all-mpnet-base-v2
python src\evaluate_casual_queries.py --models .\models\mpnet_finetuned_final --doc-embeddings .\results\fine_tuned_embeddings.npy --skip-bm25
```

The scripts write their results under `results/`. `run_all.py` is not a one-command rerun of every result; there is not yet a single end-to-end runner. `requirements.txt` also does not pin package versions, so record the environment if exact reproduction is needed.

## Main files

- `src/run_baselines.py` — BM25 and TF-IDF.
- `src/run_dense.py` — pretrained embedding models.
- `src/train_mpnet.py` and `src/evaluate_finetuned.py` — fine-tuning and benchmark evaluation.
- `src/bootstrap_ci.py` — intervals and paired comparisons on the 500-query test.
- `src/evaluate_casual_queries.py` — casual-description test.
- `app.py` — local Gradio demo.
- `results/` — result tables and reports; `splits/` — frozen split and query files.

## Limitations

The dictionary is based on Webster's 1913 vocabulary, so some wording is dated and modern words may be missing. Strict scoring only counts the exact target word, so synonyms and other reasonable answers can be marked wrong. The demo is a research prototype; results can be imperfect, and the first-ranked word is not guaranteed to be correct.