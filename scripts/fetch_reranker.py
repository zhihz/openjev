"""Download an explicitly separate quality baseline; never overwrite our trained head."""
import json
import os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_DISABLE_XET"] = "1"
path = ROOT / "data/reranker-assets.json"
old = json.loads(path.read_text()) if path.exists() else {}
repo = "Qwen/Qwen3-Reranker-0.6B"
revision = old.get("model_revision") or HfApi().model_info(repo).sha
snapshot = snapshot_download(repo, revision=revision, cache_dir=str(ROOT/".cache/huggingface/hub"),
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "README.md", "LICENSE"], max_workers=4)
path.write_text(json.dumps({"model_repo": repo, "model_revision": revision, "model_path": snapshot,
                           "license": "Apache-2.0", "purpose": "cross-encoder baseline, not shared-state model"}, indent=2))
print(path.read_text())
