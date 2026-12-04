"""Evaluate casual descriptions against the full OPTED dictionary.

Run from the repository root, for example:
    python src/evaluate_casual_queries.py
    python src/evaluate_casual_queries.py --models sentence-transformers/all-mpnet-base-v2

The query's target-word entries remain in the candidate index, as required for the
casual-description experiment. BM25 always runs; dense models are optional. Dense
embeddings are cached under results/ and should not be committed.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rexdict as R  # noqa: E402
from run_baselines import BM25, topk_from_scores  # noqa: E402


def norm_word(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s).casefold())


def model_tag(name: str) -> str:
    base = str(name).rstrip("/\\").split("/")[-1].split("\\")[-1]
    return re.sub(r"[^a-zA-Z0-9]+", "_", base).strip("_").lower() or "model"


def load_queries(path: Path) -> pd.DataFrame:
    q = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"target_word", "query_group", "casual_description"}
    missing = required - set(q.columns)
    if missing:
        raise SystemExit("query CSV missing columns: " + ", ".join(sorted(missing)))
    if len(q) != 100:
        raise SystemExit("expected 100 casual queries; found %d" % len(q))
    if q["target_word"].duplicated().any():
        dupes = q.loc[q["target_word"].duplicated(), "target_word"].tolist()
        raise SystemExit("duplicate target words: " + ", ".join(dupes))
    if q["casual_description"].str.strip().eq("").any():
        raise SystemExit("at least one casual_description is blank")
    groups = q["query_group"].str.casefold().value_counts().to_dict()
    if groups != {"single": 50, "multiple": 50}:
        raise SystemExit("expected 50 single and 50 multiple queries; found %s" % groups)
    for word, text in zip(q["target_word"], q["casual_description"]):
        if R.contains_headword(word, text):
            raise SystemExit("target word/stem leaked into its query: %s" % word)
    return q


def target_wids(df: pd.DataFrame, q: pd.DataFrame) -> np.ndarray:
    lookup: dict[str, set[int]] = {}
    for word, wid in zip(df["word"], df["wid"]):
        lookup.setdefault(norm_word(word), set()).add(int(wid))
    out = []
    missing = []
    ambiguous = []
    for word in q["target_word"]:
        matches = lookup.get(norm_word(word), set())
        if not matches:
            missing.append(word)
        elif len(matches) != 1:
            ambiguous.append(word)
        else:
            out.append(next(iter(matches)))
    if missing or ambiguous:
        msg = []
        if missing:
            msg.append("not found in cleaned dictionary: " + ", ".join(missing))
        if ambiguous:
            msg.append("ambiguous target spelling: " + ", ".join(ambiguous))
        raise SystemExit("; ".join(msg))
    return np.asarray(out, dtype=np.int64)


def recall_summary(ranks: np.ndarray, bootstrap: int, seed: int) -> dict:
    capped = np.minimum(ranks, R.MAX_RANK)
    metrics = {
        "n_queries": int(len(ranks)),
        "recall@1": float(np.mean(ranks <= 1)),
        "recall@10": float(np.mean(ranks <= 10)),
        "recall@100": float(np.mean(ranks <= 100)),
        "median_rank": float(np.median(capped)),
        "pct_not_in_top1000": float(np.mean(ranks > 1000) * 100),
    }
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, len(ranks), size=(bootstrap, len(ranks)))
    ci = {}
    for name, values in (
        ("recall@1", (ranks <= 1).astype(float)),
        ("recall@10", (ranks <= 10).astype(float)),
        ("recall@100", (ranks <= 100).astype(float)),
        ("median_rank", capped.astype(float)),
    ):
        estimates = values[samples].mean(axis=1) if name.startswith("recall") else np.median(values[samples], axis=1)
        lo, hi = np.quantile(estimates, [0.025, 0.975])
        ci[name] = [float(lo), float(hi)]
    metrics["bootstrap_95_ci"] = ci
    return metrics


def ranks_from_rows(ranked: np.ndarray, doc_wids: np.ndarray, gold_wids: np.ndarray) -> np.ndarray:
    ranked_wids = doc_wids[ranked]
    ranks = np.full(len(gold_wids), 1001, dtype=np.int64)
    for i, gold in enumerate(gold_wids):
        hits = np.flatnonzero(ranked_wids[i] == gold)
        if len(hits):
            ranks[i] = int(hits[0]) + 1
    return ranks


def run_bm25(df: pd.DataFrame, q: pd.DataFrame, gold: np.ndarray, top_k: int) -> np.ndarray:
    doc_tokens = df["definition"].map(R.tokens).tolist()
    model = BM25(doc_tokens)
    ranked = np.empty((len(q), min(top_k, len(df))), dtype=np.int64)
    for i, text in enumerate(q["casual_description"]):
        scores = model.scores(R.tokens(text))
        ranked[i] = topk_from_scores(scores, ranked.shape[1])
    return ranks_from_rows(ranked, df["wid"].to_numpy(), gold)


def run_dense(df: pd.DataFrame, q: pd.DataFrame, gold: np.ndarray, name: str,
              results_dir: Path, top_k: int, max_len: int, force_encode: bool,
              doc_embeddings_path: str = "") -> np.ndarray:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise SystemExit("sentence-transformers is required for dense models; install requirements.txt") from e

    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        device = "cpu"
    print("Loading dense model %s on %s" % (name, device), flush=True)
    model = SentenceTransformer(name, device=device)
    model.max_seq_length = max_len
    tag = model_tag(name)
    cache = results_dir / ("casual_docs_%s.npy" % tag)
    texts = df["definition"].astype(str).tolist()
    E = None
    if doc_embeddings_path:
        emb_path = Path(doc_embeddings_path)
        if not emb_path.is_file():
            raise SystemExit("definition embeddings file not found: %s" % emb_path)
        try:
            E = np.load(emb_path, mmap_mode="r")
        except Exception as e:
            raise SystemExit("could not load definition embeddings %s: %s" % (emb_path, e))
        expected_dim = model.get_sentence_embedding_dimension()
        if E.ndim != 2 or E.shape != (len(texts), expected_dim):
            raise SystemExit("embedding shape mismatch: got %s, expected (%d, %s) for the cleaned dictionary" %
                             (E.shape, len(texts), expected_dim))
        # The release matrices are expected to be normalized. Check a sample before
        # cosine ranking; normalize to unit length only if the artifact is not.
        sample_idx = np.linspace(0, len(E) - 1, min(1000, len(E)), dtype=np.int64)
        sample_norms = np.linalg.norm(np.asarray(E[sample_idx], dtype=np.float32), axis=1)
        if not np.allclose(sample_norms, 1.0, atol=1e-2):
            E = np.asarray(E, dtype=np.float32)
            norms = np.linalg.norm(E, axis=1, keepdims=True)
            E /= np.maximum(norms, 1e-12)
            norm_cache = results_dir / ("casual_docs_%s_normalized.npy" % tag)
            np.save(norm_cache, E)
            E = np.load(norm_cache, mmap_mode="r")
            print("Loaded and normalized external definition embeddings %s" % (E.shape,), flush=True)
        else:
            print("Using external definition embeddings %s from %s" % (E.shape, emb_path), flush=True)
    if E is None and cache.is_file() and not force_encode:
        try:
            old = np.load(cache, mmap_mode="r")
            if old.shape[0] == len(texts):
                E = old
                print("Using cached document embeddings %s" % (old.shape,), flush=True)
        except Exception:
            pass
    if E is None:
        t0 = time.time()
        E = model.encode(texts, batch_size=128, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=True)
        E = np.asarray(E, dtype=np.float32)
        np.save(cache, E)
        print("Encoded %d definitions in %.1fs" % (len(texts), time.time() - t0), flush=True)

    Q = model.encode(q["casual_description"].astype(str).tolist(), batch_size=32,
                     normalize_embeddings=True, convert_to_numpy=True,
                     show_progress_bar=False)
    Q = np.asarray(Q, dtype=np.float32)
    k = min(top_k, len(df))
    ranked = np.empty((len(q), k), dtype=np.int64)
    for i in range(len(q)):
        scores = np.asarray(E @ Q[i], dtype=np.float32)
        ranked[i] = topk_from_scores(scores, k)
    return ranks_from_rows(ranked, df["wid"].to_numpy(), gold)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", default="splits/casual_query_records.csv")
    ap.add_argument("--models", default="", help="comma-separated SentenceTransformer model IDs or local paths")
    ap.add_argument("--top-k", type=int, default=1000)
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=R.SEED)
    ap.add_argument("--force-encode", action="store_true")
    ap.add_argument("--doc-embeddings", default="", help="optional .npy document embedding matrix matching cleaned dictionary row order")
    ap.add_argument("--skip-bm25", action="store_true")
    args = ap.parse_args()

    query_path = Path(args.queries)
    q = load_queries(query_path)
    df, meta = R.load()
    gold = target_wids(df, q)
    results_dir = Path(os.environ.get("REXDICT_RESULTS", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    print("Full dictionary: %d rows, %d words; casual queries: %d" %
          (len(df), meta["n_words"], len(q)))
    print("Protocol: full dictionary, including every target word's rows")

    all_ranks = {}
    if not args.skip_bm25:
        print("Running BM25", flush=True)
        all_ranks["bm25"] = run_bm25(df, q, gold, args.top_k)
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    for name in models:
        print("Running dense model: %s" % name, flush=True)
        all_ranks[name] = run_dense(df, q, gold, name, results_dir, args.top_k,
                                    args.max_len, args.force_encode, args.doc_embeddings)

    result = {
        "protocol": "full_dictionary_including_target",
        "n_queries": int(len(q)),
        "query_groups": q["query_group"].value_counts().to_dict(),
        "corpus_meta": {k: meta.get(k) for k in ("rows", "n_words", "rows_raw", "csv")},
        "methods": {},
    }
    ranks_out = q[[c for c in ("target_word", "query_group", "casual_description", "confidence") if c in q]].copy()
    for name, ranks in all_ranks.items():
        result["methods"][name] = recall_summary(ranks, args.bootstrap, args.seed)
        ranks_out[name + "_rank"] = ranks
        print("%s R@1 %.3f R@10 %.3f R@100 %.3f median-rank %.1f" %
              (name, result["methods"][name]["recall@1"],
               result["methods"][name]["recall@10"],
               result["methods"][name]["recall@100"],
               result["methods"][name]["median_rank"]))
    json_path = results_dir / "casual_eval.json"
    csv_path = results_dir / "casual_query_ranks.csv"
    key_cols = ["target_word", "query_group", "casual_description", "confidence"]
    previous_ranks = None
    same_queries = False
    if csv_path.is_file():
        try:
            previous_ranks = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
            current_keys = ranks_out[key_cols].astype(str).reset_index(drop=True)
            previous_keys = previous_ranks[key_cols].astype(str).reset_index(drop=True)
            same_queries = len(previous_ranks) == len(ranks_out) and previous_keys.equals(current_keys)
        except Exception:
            previous_ranks = None
            same_queries = False
    if same_queries and previous_ranks is not None:
        for col in ranks_out.columns:
            if col not in key_cols:
                previous_ranks[col] = ranks_out[col].to_numpy()
        ranks_out = previous_ranks
        try:
            previous_result = json.load(json_path.open(encoding="utf-8"))
            if (previous_result.get("protocol") == result["protocol"] and
                    previous_result.get("n_queries") == result["n_queries"]):
                result["methods"] = {**previous_result.get("methods", {}), **result["methods"]}
                print("Merged methods with existing results for the same 100 queries", flush=True)
        except Exception:
            pass
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    ranks_out.to_csv(csv_path, index=False)
    print("Wrote %s and %s" % (json_path, csv_path))


if __name__ == "__main__":
    main()
