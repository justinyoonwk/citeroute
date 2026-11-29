"""Download local models into the HF cache (shared with the vLLM container)."""
from huggingface_hub import snapshot_download
for repo in ["BAAI/bge-reranker-base", "cross-encoder/ms-marco-MiniLM-L-6-v2",
             "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli", "cross-encoder/nli-deberta-v3-base",
             "Qwen/Qwen2.5-7B-Instruct-AWQ"]:
    snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "tokenizer*", "*.py", "spm*"])
    print("ok", repo, flush=True)
