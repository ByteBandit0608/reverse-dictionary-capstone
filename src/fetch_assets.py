"""download the fine-tuned MPNet model and the saved definition vectors for the demo.
    python src/fetch_assets.py
puts the vectors in assets/ and the unzipped model in models/mpnet_finetuned_final, which
python app.py reads. both folders are ignored by git. files that are already there are skipped.
the files are published as release assets, set ASSET_BASE_URL to use another location with the
same three file names.
"""
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = os.environ.get("ASSET_BASE_URL",
                      "https://github.com/ByteBandit0608/reverse-dictionary-capstone/releases/download/v1.0.0")
FILES = {
    "fine_tuned_embeddings.npy": ROOT / "assets" / "fine_tuned_embeddings.npy",
    "base_embeddings.npy": ROOT / "assets" / "base_embeddings.npy",
    "mpnet_finetuned_final.zip": ROOT / "models" / "mpnet_finetuned_final.zip",
}


def fetch(name, dest):
    if dest.exists():
        print("have", dest.relative_to(ROOT))
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    def hook(blocks, size, total):
        if total > 0 and blocks % 400 == 0:
            print("\r  %s %3d%%" % (name, min(100, int(blocks * size * 100 / total))), end="", flush=True)

    print("downloading", name)
    urllib.request.urlretrieve("%s/%s" % (BASE, name), tmp, hook)
    tmp.rename(dest)
    print("\r  %s done        " % name)


def main():
    for name, dest in FILES.items():
        fetch(name, dest)
    zpath = FILES["mpnet_finetuned_final.zip"]
    target = ROOT / "models"
    if zpath.exists() and not (target / "mpnet_finetuned_final").exists():
        with zipfile.ZipFile(zpath) as z:
            z.extractall(target)
        print("unzipped to", (target / "mpnet_finetuned_final").relative_to(ROOT))
    ok = (target / "mpnet_finetuned_final" / "config.json").exists()
    print("model folder ok" if ok else "WARNING: models/mpnet_finetuned_final/config.json not found")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()