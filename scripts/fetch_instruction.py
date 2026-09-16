"""Fetch a frozen general instruction baseline; no project-specific training."""
import argparse
import json
import os
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[1]
os.environ["HF_HUB_DISABLE_XET"] = "1"
parser = argparse.ArgumentParser()
parser.add_argument("--repo", default="Qwen/Qwen3-0.6B")
parser.add_argument("--out", default="data/instruction-assets.json")
parser.add_argument("--revision", help="Pin the exact upstream model revision")
args = parser.parse_args()
path = ROOT / args.out
path.parent.mkdir(parents=True, exist_ok=True)
repo = args.repo
old = json.loads(path.read_text()) if path.exists() else {}
if old and old["model_repo"] != repo:
    raise ValueError("Use a separate assets file for a different model")
if args.revision and old.get("model_revision") not in (None, args.revision):
    raise ValueError("Existing assets refer to another revision; use a separate output file")
revision = args.revision or old.get("model_revision") or HfApi().model_info(repo).sha
snapshot = snapshot_download(repo, revision=revision, cache_dir=str(ROOT / ".cache/huggingface/hub"),
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "README.md", "LICENSE"], max_workers=4)
path.write_text(json.dumps({"model_repo": repo, "model_revision": revision, "model_path": snapshot,
    "license": "Apache-2.0", "purpose": "Frozen instruction baseline; no project training; not shared-state"}, indent=2))
print(path.read_text())
