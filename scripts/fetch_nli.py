"""Fetch official XNLI parquet assets for a local research experiment."""
import json, os
from pathlib import Path
from huggingface_hub import HfApi,hf_hub_download
ROOT=Path(__file__).resolve().parents[1]
os.environ["HF_HUB_DISABLE_XET"]="1"
repo="facebook/xnli"
info=HfApi().dataset_info(repo)
files=[x.rfilename for x in info.siblings if x.rfilename.startswith(("en/","zh/")) and x.rfilename.endswith(".parquet")]
print(files,flush=True)
out=ROOT/"data/raw/xnli";out.mkdir(parents=True,exist_ok=True)
paths={}
for name in ["README.md"]+files:
    paths[name]=hf_hub_download(repo,name,repo_type="dataset",revision=info.sha,local_dir=out)
manifest={"repo":repo,"revision":info.sha,"card":info.card_data.to_dict() if info.card_data else {},"files":paths}
(ROOT/"data/nli-assets.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
