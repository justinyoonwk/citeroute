"""Download raw data (Phase 0/1). Everything lands under data/raw (gitignored)."""
import os, tarfile, urllib.request
from huggingface_hub import snapshot_download

R = "data/raw"
os.makedirs(R, exist_ok=True)
for repo, pat in [("princeton-nlp/LitSearch", ["query/*", "corpus_clean/*", "README.md"]),
                  ("BeIR/scidocs", None), ("BeIR/scifact", None),
                  ("BeIR/scidocs-qrels", None), ("BeIR/scifact-qrels", None)]:
    p = snapshot_download(repo, repo_type="dataset", local_dir=f"{R}/{repo.split('/')[1]}", allow_patterns=pat)
    print("ok", repo, flush=True)
tgz = f"{R}/scifact_release.tar.gz"
if not os.path.exists(tgz):
    urllib.request.urlretrieve("https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz", tgz)
    tarfile.open(tgz).extractall(f"{R}/scifact_release")
print("ok scifact release", flush=True)
snapshot_download("librarian-bots/arxiv-metadata-snapshot", repo_type="dataset", local_dir=f"{R}/arxiv")
print("ok arxiv", flush=True)
