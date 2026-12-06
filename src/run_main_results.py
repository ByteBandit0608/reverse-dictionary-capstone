#!/usr/bin/env python3
"""Run the project's main evaluations into a fresh, separate output directory.

From the repository root:
    python src/run_main_results.py

This evaluates published fine-tuned weights; it does not retrain the model. By default,
outputs go to a timestamped directory under the system temp folder, so existing tracked
results are not overwritten. Missing pretrained-model caches may require full-dictionary
encoding and can make the run take hours on CPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PRETRAINED = [
    "BAAI/bge-base-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "sentence-transformers/all-mpnet-base-v2",
]
FT_MODEL = "models/mpnet_finetuned_final"
BASE_MODEL = "sentence-transformers/all-mpnet-base-v2"
BOOTSTRAP_SEED = 2026


def model_tag(name: str) -> str:
    """Match src/run_dense.py's cache naming, including Windows-style model paths."""
    base = str(name).rstrip("/\\").split("/")[-1].split("\\")[-1]
    return re.sub(r"[^a-zA-Z0-9]+", "_", base).strip("_").lower()


def place_cache(source: Path, destination: Path, expected_rows: int,
                expected_dim: int) -> None:
    """Seed the fresh run with a shape-checked cache without changing its contents."""
    if destination.exists() or not source.is_file():
        return
    try:
        arr = np.load(source, mmap_mode="r")
        if arr.ndim != 2 or arr.shape != (expected_rows, expected_dim):
            print("Ignoring cache with unexpected shape %s: %s" % (arr.shape, source), flush=True)
            return
    except Exception as e:
        print("Ignoring unreadable cache %s: %s" % (source, e), flush=True)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
        print("Reusing cached vectors: %s" % source.relative_to(ROOT), flush=True)
    except OSError:
        shutil.copy2(source, destination)
        print("Copied cached vectors: %s" % source.relative_to(ROOT), flush=True)


def check_assets() -> tuple[Path, Path, Path]:
    data = ROOT / "data" / "OPTED-Dictionary.csv"
    model_dir = ROOT / "models" / "mpnet_finetuned_final"
    if not data.is_file():
        raise SystemExit("Dictionary not found: %s" % data)
    if not (model_dir / "modules.json").is_file():
        raise SystemExit("Fine-tuned model missing. Run: python src/fetch_assets.py")
    base = ROOT / "assets" / "base_embeddings.npy"
    fine = ROOT / "assets" / "fine_tuned_embeddings.npy"
    if not base.is_file() or not fine.is_file():
        raise SystemExit("Release vectors missing. Run: python src/fetch_assets.py")
    for path in (base, fine):
        arr = np.load(path, mmap_mode="r")
        if arr.ndim != 2 or arr.shape != (135907, 768):
            raise SystemExit("Unexpected vector shape in %s: %s" % (path, arr.shape))
    if not (ROOT / "splits" / "casual_query_records.csv").is_file():
        raise SystemExit("Missing splits/casual_query_records.csv")
    return model_dir, base, fine


def run_step(label: str, args: list[str], env: dict[str, str]) -> None:
    print("\n=== %s ===" % label, flush=True)
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def paired_difference(a: np.ndarray, b: np.ndarray, sample_idx: np.ndarray,
                      max_rank: int) -> dict[str, dict[str, object]]:
    """Paired query bootstrap: method A minus method B; lower median rank is better."""
    out: dict[str, dict[str, object]] = {}
    for key, cutoff in (("recall@1", 1), ("recall@10", 10), ("recall@100", 100)):
        va = (a <= cutoff).astype(np.float64)
        vb = (b <= cutoff).astype(np.float64)
        point = float(va.mean() - vb.mean())
        boot = va[sample_idx].mean(axis=1) - vb[sample_idx].mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out[key] = {"diff": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}
    va = np.minimum(a, max_rank).astype(np.float64)
    vb = np.minimum(b, max_rank).astype(np.float64)
    point = float(np.median(va) - np.median(vb))
    boot = np.median(va[sample_idx], axis=1) - np.median(vb[sample_idx], axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out["median_rank"] = {"diff": round(point, 2),
                          "ci95": [round(float(lo), 2), round(float(hi), 2)]}
    return out


def add_main_paired_vs_original(out_dir: Path, bootstrap: int) -> None:
    """Add the required fine-tuned-vs-original MPNet paired comparison."""
    os.environ["REXDICT_RESULTS"] = str(out_dir)
    sys.path.insert(0, str(SRC))
    import rexdict as R
    import run_baselines as B
    import run_dense as D
    import bootstrap_ci as BC

    df, _ = R.load()
    _, _, test_words = R.make_word_split(df)
    qidx = R.pick_queries(df, test_words)
    gold = df["wid"].to_numpy()[qidx]

    def get_ranks(name: str) -> np.ndarray:
        cache = out_dir / ("emb_%s.npy" % model_tag(name))
        if not cache.is_file():
            raise SystemExit("Expected vector cache was not created: %s" % cache)
        E = np.load(cache, mmap_mode="r")
        if E.ndim != 2 or E.shape[0] != len(df):
            raise SystemExit("Bad cache shape for %s: %s" % (name, E.shape))
        rows = D.rank_dense(E, qidx, exclude_self=True, k=B.TOP)
        words = B.rows_to_words(df, rows)
        return BC.gold_ranks(words, gold)

    original = get_ranks(BASE_MODEL)
    fine_tuned = get_ranks(FT_MODEL)
    sample_idx = np.random.default_rng(BOOTSTRAP_SEED).integers(
        0, len(qidx), size=(bootstrap, len(qidx)))
    diffs = paired_difference(fine_tuned, original, sample_idx, R.MAX_RANK)

    json_path = out_dir / "bootstrap_ci.json"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    data.setdefault("paired_vs_original_mpnet", {})["mpnet_finetuned_final"] = diffs
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    lines = ["", "## Paired difference: fine-tuned MPNet vs original MPNet", "",
             "Difference is fine-tuned minus original, using the same bootstrap samples. "
             "A negative median-rank difference favors fine-tuned MPNet.", "",
             "| Metric | Difference | 95% CI |", "|---|---:|---:|"]
    for key, label in (("recall@1", "Recall@1"), ("recall@10", "Recall@10"),
                       ("recall@100", "Recall@100"), ("median_rank", "Median rank")):
        item = diffs[key]
        d, (lo, hi) = item["diff"], item["ci95"]
        if key == "median_rank":
            lines.append("| %s | %+.2f | [%+.2f, %+.2f] |" % (label, d, lo, hi))
        else:
            lines.append("| %s | %+.3f | [%+.3f, %+.3f] |" % (label, d, lo, hi))
    md_path = out_dir / "bootstrap_ci.md"
    with md_path.open("a", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def write_casual_paired_report(out_dir: Path, bootstrap: int) -> None:
    ranks_path = out_dir / "casual_query_ranks.csv"
    eval_path = out_dir / "casual_eval.json"
    if not ranks_path.is_file() or not eval_path.is_file():
        raise SystemExit("Casual evaluator did not create its expected CSV/JSON files")
    with ranks_path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if len(rows) != 100:
        raise SystemExit("Expected 100 casual rank rows; got %d" % len(rows))
    cols = reader.fieldnames or []
    names = ["bm25", BASE_MODEL, FT_MODEL]
    rank_cols = ["bm25_rank", BASE_MODEL + "_rank", FT_MODEL + "_rank"]
    if any(c not in cols for c in rank_cols):
        raise SystemExit("Rank CSV is missing expected model columns: %s" % rank_cols)
    ranks = {name: np.asarray([int(row[col]) for row in rows], dtype=np.int64)
             for name, col in zip(names, rank_cols)}
    sample_idx = np.random.default_rng(BOOTSTRAP_SEED).integers(0, len(rows),
                                                               size=(bootstrap, len(rows)))
    comparisons = [
        ("Pretrained MPNet − BM25", ranks[BASE_MODEL], ranks["bm25"]),
        ("Fine-tuned MPNet − BM25", ranks[FT_MODEL], ranks["bm25"]),
        ("Fine-tuned MPNet − Pretrained MPNet", ranks[FT_MODEL], ranks[BASE_MODEL]),
    ]
    lines = ["# Casual-description results", "", "100 descriptions, searched against the full dictionary, including target-word entries.",
             "Differences are first method minus second; for median rank, negative favors the first.", "",
             "| Comparison | Recall@1 diff [95% CI] | Recall@10 diff [95% CI] | Recall@100 diff [95% CI] | Median-rank diff [95% CI] |",
             "|---|---:|---:|---:|---:|"]
    for label, a, b in comparisons:
        d = paired_difference(a, b, sample_idx, 1000)
        cells = []
        for key in ("recall@1", "recall@10", "recall@100", "median_rank"):
            value, ci = d[key]["diff"], d[key]["ci95"]
            if key == "median_rank":
                cells.append("%+.1f [%+.1f, %+.1f]" % (value, ci[0], ci[1]))
            else:
                cells.append("%+.3f [%+.3f, %+.3f]" % (value, ci[0], ci[1]))
        lines.append("| %s | %s |" % (label, " | ".join(cells)))
    lines += ["", "Individual-model metrics and intervals are in `casual_eval.json`. "
              "This test differs from the fixed 500-query leave-one-out benchmark."]
    (out_dir / "casual_eval_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Recompute the main retrieval results without retraining MPNet.")
    ap.add_argument("--bootstrap", type=int, default=10000, help="paired query bootstrap resamples (default: 10000)")
    ap.add_argument("--output-dir", default="", help="optional results folder; default is a fresh system-temp folder")
    args = ap.parse_args()
    if args.bootstrap < 100:
        raise SystemExit("Use at least 100 bootstrap resamples")

    model_dir, base_vecs, fine_vecs = check_assets()
    if args.output_dir:
        out_dir = Path(args.output_dir)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(tempfile.gettempdir()) / ("reverse_dictionary_results_" + stamp)
    out_dir.mkdir(parents=True, exist_ok=False)

    env = os.environ.copy()
    env["REXDICT_RESULTS"] = str(out_dir)

    # Reuse compatible caches without touching the existing results directory.
    tags = {name: model_tag(name) for name in PRETRAINED}
    expected_dims = {
        "BAAI/bge-base-en-v1.5": 768,
        "sentence-transformers/all-MiniLM-L6-v2": 384,
        BASE_MODEL: 768,
        FT_MODEL: 768,
    }
    for name in PRETRAINED:
        tag = tags[name]
        place_cache(ROOT / "results" / ("emb_%s.npy" % tag),
                    out_dir / ("emb_%s.npy" % tag), 135907, expected_dims[name])
    place_cache(base_vecs, out_dir / ("emb_%s.npy" % model_tag(BASE_MODEL)), 135907, 768)
    place_cache(fine_vecs, out_dir / ("emb_%s.npy" % model_tag(FT_MODEL)), 135907, 768)

    print("Output directory: %s" % out_dir)
    print("This run does not retrain MPNet or overwrite results/ in the repository.")
    print("Missing BGE/MiniLM caches will be generated; on CPU, that may take a long time.")

    run_step("BM25 and TF-IDF", [sys.executable, str(SRC / "run_baselines.py")], env)
    dense_list = ",".join(PRETRAINED)
    run_step("Pretrained dense models", [sys.executable, str(SRC / "run_dense.py"), "--models", dense_list], env)
    all_models = dense_list + "," + FT_MODEL
    run_step("Bootstrap table (including published fine-tuned vectors)",
             [sys.executable, str(SRC / "bootstrap_ci.py"), "--models", all_models,
              "--B", str(args.bootstrap)], env)
    add_main_paired_vs_original(out_dir, args.bootstrap)

    run_step("Casual BM25 and pretrained MPNet",
             [sys.executable, str(SRC / "evaluate_casual_queries.py"),
              "--models", BASE_MODEL, "--doc-embeddings", str(base_vecs)], env)
    run_step("Casual fine-tuned MPNet",
             [sys.executable, str(SRC / "evaluate_casual_queries.py"),
              "--models", FT_MODEL, "--doc-embeddings", str(fine_vecs), "--skip-bm25"], env)
    write_casual_paired_report(out_dir, args.bootstrap)

    # Keep the summary files, but remove temporary dense vectors to free disk space.
    removed = 0
    for cache in out_dir.glob("*.npy"):
        cache.unlink()
        removed += 1
    print("Removed %d temporary vector cache(s); source assets and results were left untouched." % removed)

    print("\nMain results have been written to:")
    print("  %s" % out_dir)
    print("Review these fresh outputs against the committed reports before copying or committing anything.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as e:
        print("\nStep failed with exit code %s: %s" % (e.returncode, e.cmd), file=sys.stderr)
        raise SystemExit(e.returncode)
