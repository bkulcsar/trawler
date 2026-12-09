"""The encoder models of the BERT research, and their download.

    research/.venv/Scripts/python research/bert/models.py      # download all models

Only the weights, the config and the tokenizer files are downloaded (no optimizer state, no
ONNX or TensorFlow copies). No model needs custom code: trust_remote_code stays off.
"""

from __future__ import annotations

import os
from pathlib import Path

HF_HOME = Path("data/research/hf")
os.environ.setdefault("HF_HOME", str(HF_HOME.resolve()))

# name: (repository, max tokens of the model)
MODELS = {
    "mmbert-base": ("jhu-clsp/mmBERT-base", 8192),
    "mmbert-base-hun": ("alphaedge-ai/mmBERT-base-hun-16384", 8192),
    "mmbert-small": ("jhu-clsp/mmBERT-small", 8192),
    "mmbert-small-hun": ("alphaedge-ai/mmBERT-small-hun-32768", 8192),
    "xlmr-base": ("FacebookAI/xlm-roberta-base", 512),
    "hubert": ("SZTAKI-HLT/hubert-base-cc", 512),
    "modernbert-hu": ("magyar-nlp-szine-java/ModernBERT-HU-4k", 4096),
}
FILES = ["*.json", "*.txt", "*.model", "model.safetensors", "pytorch_model.bin"]


def local_path(name: str) -> str:
    from huggingface_hub import snapshot_download
    repo = MODELS[name][0]
    # The download skipped pytorch_model.bin when the repository has model.safetensors.
    path = snapshot_download(repo, allow_patterns=[p for p in FILES if p != "pytorch_model.bin"],
                             local_files_only=True)
    if (Path(path) / "model.safetensors").exists():
        return path
    return snapshot_download(repo, allow_patterns=FILES, local_files_only=True)


def download() -> None:
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    for name, (repo, _) in MODELS.items():
        files = {s.rfilename for s in api.model_info(repo).siblings}
        patterns = [p for p in FILES if not (p == "pytorch_model.bin" and "model.safetensors" in files)]
        path = snapshot_download(repo, allow_patterns=patterns)
        size = sum(f.stat().st_size for f in Path(path).iterdir() if f.is_file())
        print(f"{name:18} {repo:42} {size / 1e6:8.0f} MB")


if __name__ == "__main__":
    download()
