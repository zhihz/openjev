"""Create a separate local 8-bit copy of the pinned source model."""
import hashlib
import json
from pathlib import Path
from mlx_lm import convert

ROOT = Path(__file__).resolve().parents[1]
assets = json.loads((ROOT/'data/instruction-4b-assets.json').read_text())
folder = ROOT/'checkpoints/instruction-4b-mlx8'
convert(hf_path=assets['model_path'], mlx_path=str(folder), quantize=True,
        q_bits=8, q_group_size=64, dtype='float16')
files = {}
for path in folder.iterdir():
    if path.suffix in ['.json', '.safetensors', '.jinja']:
        with path.open('rb') as f: files[path.name] = hashlib.file_digest(f, 'sha256').hexdigest()
assets.update(model_path=str(folder), source_model_path=assets['model_path'],
    quantization={'bits':8,'group_size':64,'dtype':'float16'}, artifact_files=files,
    artifact_sha256=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest())
(ROOT/'data/instruction-4b-mlx8-assets.json').write_text(json.dumps(assets,indent=2))
