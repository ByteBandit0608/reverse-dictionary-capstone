"""
Evaluate the fine-tuned MPNet model on the Reverse Dictionary benchmark.

Uses the same cleaned dictionary, test queries, ranking functions,
and evaluation metrics as run_dense.py and run_baselines.py.
"""

import os
import sys
import json
import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import rexdict as R
from run_baselines import rows_to_words, summarise, TOP
from run_dense import encode, rank_dense


def evaluate(model_dir, max_len=128, use_cache=True):
    from sentence_transformers import SentenceTransformer

    model_dir = Path(model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Fine-tuned model not found: {model_dir}\n"
            "Check the model download/location before evaluation."
        )

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading cleaned dictionary...")
    df, meta = R.load()

    train_words, val_words, test_words = R.make_word_split(df)
    qidx = R.pick_queries(df, test_words)

    texts = df["definition"].astype(str).tolist()

    print(f"Dictionary rows: {len(df):,}")
    print(f"Dictionary words: {meta['n_words']:,}")
    print(f"Benchmark queries: {len(qidx)}")

    print("\nLoading fine-tuned model:", model_dir)
    model = SentenceTransformer(str(model_dir), device="cuda" if __import__("torch").cuda.is_available() else "cpu")
    model.max_seq_length = max_len

    cache_path = results_dir / "emb_mpnet_finetuned.npy"

    if use_cache and cache_path.exists():
        embeddings = np.load(cache_path)
        if embeddings.shape[0] != len(texts):
            print("Cached embedding count differs. Re-encoding...")
            embeddings = encode(model, texts, str(cache_path))
    else:
        if cache_path.exists():
            cache_path.unlink()
        embeddings = encode(model, texts, str(cache_path))

    output_rows = []

    for protocol in ("in_dictionary", "leave_one_out"):
        print(f"\nEvaluating protocol: {protocol}")

        ranked = rank_dense(
            embeddings,
            qidx,
            exclude_self=(protocol == "leave_one_out"),
            k=TOP,
        )

        ranked_words = rows_to_words(df, ranked)

        strict = summarise(ranked, ranked_words, df, qidx, "strict")
        tolerant = summarise(ranked, ranked_words, df, qidx, "tolerant")

        row = {
            "method": "mpnet_finetuned",
            "model": str(model_dir),
            "protocol": protocol,
            **strict,
            "recall_at_1_tolerant": tolerant["recall@1"],
            "recall_at_10_tolerant": tolerant["recall@10"],
            "recall_at_100_tolerant": tolerant["recall@100"],
        }

        output_rows.append(row)

        print(
            f"R@1={strict['recall@1']:.4f}  "
            f"R@10={strict['recall@10']:.4f}  "
            f"R@100={strict['recall@100']:.4f}  "
            f"Median rank={strict['median_rank']}"
        )

    output = {
        "model": "mpnet_finetuned",
        "model_path": str(model_dir),
        "n_queries": int(len(qidx)),
        "meta": {
            key: meta[key]
            for key in ("rows", "n_words", "rows_raw")
            if key in meta
        },
        "max_sequence_length": max_len,
        "table": output_rows,
    }

    json_path = results_dir / "finetuned_evaluation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    md_path = results_dir / "finetuned_evaluation.md"

    lines = [
        "# Fine-tuned MPNet evaluation",
        "",
        f"Benchmark queries: {len(qidx)}",
        f"Dictionary rows: {len(df):,}",
        "",
        "| Model | Protocol | R@1 | R@10 | R@100 | Median rank |",
        "|---|---|---:|---:|---:|---:|",
    ]

    for row in output_rows:
        lines.append(
            f"| MPNet fine-tuned | {row['protocol']} "
            f"| {row['recall@1']:.4f} "
            f"| {row['recall@10']:.4f} "
            f"| {row['recall@100']:.4f} "
            f"| {row['median_rank']} |"
        )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nEvaluation completed.")
    print("JSON:", json_path)
    print("Markdown:", md_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-dir",
        default=str(ROOT / "artifacts" / "mpnet_finetuned_final"),
    )
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--no-cache", action="store_true")

    args = parser.parse_args()

    evaluate(
        args.model_dir,
        max_len=args.max_len,
        use_cache=not args.no_cache,
    )

