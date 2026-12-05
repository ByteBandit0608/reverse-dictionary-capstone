## Demo

A Gradio app that searches the whole dictionary and shows the top 10 words from the untrained
and the fine-tuned MPNet side by side, plus a tab with the results tables.

1. Install the requirements: `pip install -r requirements.txt` (this includes `gradio`).
2. Download the fine-tuned model and the saved definition vectors (about 820 MB, once):
   `python src/fetch_assets.py`. The files are release assets of this repository
   (v1.0.0): `mpnet_finetuned_final.zip`, `fine_tuned_embeddings.npy`, `base_embeddings.npy`.
   They are not committed. The model is unzipped to `models/mpnet_finetuned_final` and the
   vectors go to `assets/`.
3. Start the app: `python app.py`, then open the address it prints (http://127.0.0.1:7860).
   `python app.py --share` makes a temporary public link. The untrained
   `sentence-transformers/all-mpnet-base-v2` is downloaded from the Hugging Face hub on the
   first run (about 440 MB).
4. Quick check without the browser: `python app.py --check` prints the top words for five
   example descriptions.

Notes: each word appears once, with its best-matching definition. The index contains every
definition, nothing is removed, as a real user would meet it. If a vector file is missing, the
app encodes the dictionary itself, which takes about half an hour on a CPU. Dictionary vectors
must come from the same cleaned dictionary (135,907 definitions); the app stops with a clear
message if the row count differs.