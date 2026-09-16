"""Download only official English/Chinese Belebele evaluation data."""
import hashlib
import json
import os
from pathlib import Path
os.environ['HF_HUB_DISABLE_XET']='1'
from huggingface_hub import HfApi, hf_hub_download

ROOT=Path(__file__).resolve().parents[1]
repo='facebook/belebele';manifest=ROOT/'data/belebele-assets.json'
old=json.loads(manifest.read_text()) if manifest.exists() else {}
revision=old.get('revision') or HfApi().dataset_info(repo).sha
root=ROOT/'data/raw/belebele';files={}
for name in ['data/eng_Latn.jsonl','data/zho_Hans.jsonl','README.md']:
    path=Path(hf_hub_download(repo,name,repo_type='dataset',revision=revision,local_dir=root))
    files[name]={'path':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
manifest.write_text(json.dumps({'repo':repo,'revision':revision,'files':files,
    'purpose':'Evaluation only; never training or validation','license':'CC-BY-SA-4.0',
    'source':'https://github.com/facebookresearch/belebele'},indent=2))
print(manifest)
