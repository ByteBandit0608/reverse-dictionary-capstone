"""Gradio demo: describe a word, get the top 10 words from the untrained and the fine-tuned MPNet.
    python src/fetch_assets.py      # once: model and saved vectors
    python app.py                   # then open the printed address
    python app.py --share           # temporary public link
    python app.py --check           # print results for a few test queries and exit

each word is shown once, with its best-matching definition. the whole dictionary is searched
and nothing is removed from the index, which is what a real user meets.
if a vector file is missing it is built by encoding the dictionary, which takes about half an hour
on a CPU.
"""
import argparse
import os
import sys
from pathlib import Path

# keep the machine responsive: half the cores, no download progress bars flooding the terminal.
# these must be set before torch is imported
os.environ.setdefault("OMP_NUM_THREADS", str(max(2, (os.cpu_count() or 4) // 2)))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
import rexdict as R  # noqa: E402

BASE_MODEL = os.environ.get("DEMO_BASE_MODEL", "sentence-transformers/all-mpnet-base-v2")
FT_MODEL = os.environ.get("DEMO_FT_MODEL", str(ROOT / "models" / "mpnet_finetuned_final"))
BASE_VECS = ROOT / "assets" / "base_embeddings.npy"
FT_VECS = ROOT / "assets" / "fine_tuned_embeddings.npy"
MAX_LEN = 64  # the same limit the dictionary vectors were built with
TOP_N = 10
EXAMPLES = ["a person who studies the stars",
            "fear of open or crowded places",
            "to make something less severe",
            "the feeling of being sad about the past",
            "a small round fruit that grows on a vine and is made into wine"]


def rank_words(E, qvec, wids, k=TOP_N):
    """top k distinct words for one query vector. E is [rows, dim] with unit rows, qvec has
    unit length, so the dot product is the cosine. a word with several definitions appears once,
    at its best-matching row. returns [(row, score)]."""
    sims = np.asarray(E @ qvec, dtype=np.float32)
    pool = max(5 * k, 50)
    while True:
        pool = min(pool, len(sims))
        top = np.argpartition(-sims, pool - 1)[:pool]
        top = top[np.lexsort((top, -sims[top]))]
        seen, out = set(), []
        for r in top:
            w = int(wids[r])
            if w not in seen:
                seen.add(w)
                out.append((int(r), float(sims[r])))
                if len(out) == k:
                    return out
        if pool >= len(sims):
            return out
        pool *= 4


class Searcher:
    def __init__(self, label, model_name, vec_path, df):
        self.label, self.df, self.error, self.model = label, df, None, None
        self.wids = df["wid"].to_numpy()
        self.words = df["word"].tolist()
        self.defs = df["definition"].astype(str).tolist()
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.model.max_seq_length = MAX_LEN
            self.E = self._vectors(vec_path)
        except Exception as e:  # keep the other column working
            self.error = "%s: %s" % (type(e).__name__, str(e)[:200])
            print("[%s] not available, %s" % (label, self.error), flush=True)

    def _vectors(self, path):
        if path.exists():
            E = np.load(path, mmap_mode="r")  # read from disk as needed, not copied into memory
            if E.shape[0] != len(self.df):
                raise ValueError("%s has %d rows, the cleaned dictionary has %d"
                                 % (path.name, E.shape[0], len(self.df)))
            print("[%s] loaded %s %s" % (self.label, path.name, E.shape), flush=True)
            return E
        print("[%s] %s not found, encoding the dictionary (slow)" % (self.label, path.name), flush=True)
        E = self.model.encode(self.defs, batch_size=128, normalize_embeddings=True,
                              show_progress_bar=True, convert_to_numpy=True).astype(np.float32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, E)
        return E

    def search(self, text, k=TOP_N):
        q = self.model.encode([text], normalize_embeddings=True, convert_to_numpy=True)[0]
        return [(self.words[r], self.defs[r], s) for r, s in rank_words(self.E, q.astype(np.float32), self.wids, k)]

    def table(self, text):
        if self.error:
            return [["-", "model not available", self.error, ""]]
        rows = []
        for i, (w, d, s) in enumerate(self.search(text), 1):
            d = " ".join(d.split())
            rows.append([i, w, d if len(d) <= 160 else d[:157] + "...", "%.3f" % s])
        return rows


def results_markdown():
    parts = ["## Results on the 500 held-out dictionary definitions", ""]
    p = ROOT / "results" / "bootstrap_ci.md"
    parts.append(p.read_text(encoding="utf-8") if p.exists() else "results/bootstrap_ci.md not found.")
    c = ROOT / "results" / "stage6_finetuning" / "model_comparison.csv"
    if c.exists():
        import csv
        rows = list(csv.DictReader(open(c, encoding="utf-8")))
        parts += ["", "## Untrained and fine-tuned MPNet on the same 500", "",
                  "| scoring | metric | untrained MPNet | fine-tuned MPNet |", "|---|---|---|---|"]
        parts += ["| %s | %s | %s | %s |" % (r["Evaluation"], r["Metric"], r["Original_MPNet"], r["Fine_tuned_MPNet"])
                  for r in rows]
    cas = ROOT / "results" / "casual_eval_comparison.md"
    if cas.exists():
        parts += ["", "## Casual descriptions (100 queries)", "", cas.read_text(encoding="utf-8")]
    return "\n".join(parts)


def build(base, ft):
    import gradio as gr

    def run(text):
        text = (text or "").strip()
        if not text:
            return [], [], "Type a description first."
        return base.table(text), ft.table(text), "Top %d words, best-matching definition for each." % TOP_N

    headers = ["#", "word", "best-matching definition", "score"]
    with gr.Blocks(title="Reverse dictionary") as demo:
        gr.Markdown("# Reverse dictionary\nDescribe a word in your own words. The dictionary is "
                    "Webster 1913, so some results use old wording. Search runs over every "
                    "definition, nothing is hidden.")
        with gr.Tabs():
            with gr.Tab("Search"):
                box = gr.Textbox(label="Describe the word", lines=2,
                                 placeholder="a person who studies the stars")
                btn = gr.Button("Find words", variant="primary")
                note = gr.Markdown()
                with gr.Row():
                    left = gr.Dataframe(headers=headers, label="Untrained MPNet", wrap=True, interactive=False)
                    right = gr.Dataframe(headers=headers, label="Fine-tuned MPNet", wrap=True, interactive=False)
                gr.Examples(EXAMPLES, inputs=box)
                btn.click(run, box, [left, right, note])
                box.submit(run, box, [left, right, note])
            with gr.Tab("Results table"):
                gr.Markdown(results_markdown())
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--check", action="store_true", help="print top words for the examples and exit")
    a = ap.parse_args()
    df, meta = R.load()
    print("dictionary: %d definitions, %d words" % (len(df), meta["n_words"]), flush=True)
    base = Searcher("untrained MPNet", BASE_MODEL, BASE_VECS, df)
    ft = Searcher("fine-tuned MPNet", FT_MODEL, FT_VECS, df)
    if a.check:
        for text in EXAMPLES:
            print("\n>>", text)
            for s in (base, ft):
                if s.error:
                    print("  %-18s unavailable (%s)" % (s.label, s.error))
                else:
                    print("  %-18s %s" % (s.label, ", ".join(w for w, _, _ in s.search(text))))
        return
    build(base, ft).launch(server_port=a.port, share=a.share)


if __name__ == "__main__":
    main()