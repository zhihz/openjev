"""Explicit download step. No paid APIs; pins upstream model revision."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def main():
    from huggingface_hub import HfApi, snapshot_download
    repo = "Qwen/Qwen3-Embedding-0.6B"
    manifest_path = ROOT / "data/assets.json"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    revision = old.get("model_revision") or HfApi().model_info(repo).sha
    path = snapshot_download(repo, revision=revision,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "README.md", "LICENSE"], max_workers=4)
    raw = ROOT / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)
    url = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
    archive = raw / "massive-1.1.tar.gz"
    if not archive.exists():
        print("Downloading MASSIVE 1.1", flush=True)
        tmp = archive.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=120) as source, tmp.open("wb") as dst:
            shutil.copyfileobj(source, dst)
        tmp.rename(archive)
    with tarfile.open(archive) as tar:
        for member in tar:
            if Path(member.name).name in {"en-US.jsonl", "zh-CN.jsonl"} and member.isfile():
                with tar.extractfile(member) as source, (raw / Path(member.name).name).open("wb") as dst:
                    shutil.copyfileobj(source, dst)
    for locale in ["en-US", "zh-CN"]:
        if not (raw / f"{locale}.jsonl").exists():
            raise RuntimeError(f"Missing {locale} in archive")
    manifest = {"model_repo": repo, "model_revision": revision, "model_path": path,
                "model_license": "Apache-2.0", "dataset_url": url,
                "dataset_license": "CC-BY-4.0", "dataset_version": "MASSIVE 1.1",
                "archive_sha256": hashlib.file_digest(archive.open("rb"), "sha256").hexdigest()}
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
