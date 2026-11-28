"""Build and verify an allowlisted source-only GitHub upload directory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'dist' / 'openjev'
DOCS = ['README.md', 'README.zh-CN.md', 'LICENSE', '.gitignore', 'pyproject.toml',
        'requirements.lock.txt', 'requirements-mlx.lock.txt', 'PERFORMANCE.md',
        'ROADMAP_AND_POSITIONING.md']

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify():
    manifest = json.loads((OUT/'UPLOAD-MANIFEST.json').read_text())
    actual = {str(p.relative_to(OUT)): digest(p) for p in OUT.rglob('*')
              if p.is_file() and '.git' not in p.parts and p.name != 'UPLOAD-MANIFEST.json'}
    if actual != manifest['files']:
        raise SystemExit('Bundle contents do not match manifest')
    for name in actual:
        p=OUT/name
        if p.stat().st_size > 2_000_000 or p.suffix in {'.pt','.safetensors','.log','.jsonl'}:
            raise SystemExit(f'Unexpected publication artifact: {name}')
        if p.suffix == '.png':
            if not p.read_bytes().startswith(bytes([137,80,78,71,13,10,26,10])):
                raise SystemExit(f'Invalid PNG: {name}')
            continue
        content=p.read_text()
        if ('/'+'Users/') in content or ('/'+'private/var/') in content:
            raise SystemExit(f'Local absolute path in {name}')
    print(f'Verified {len(actual)} files; source-only bundle: {OUT}')

if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true');args=parser.parse_args()
    if not args.verify:
        if OUT.exists():
            raise SystemExit('Output already exists. Review and move it before rebuilding.')
        paths=[ROOT/name for name in DOCS]
        for folder in ['decisionmaking','eval','scripts','tests','web','release','docs','reports']:
            paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file()
                         and '__pycache__' not in p.parts and (p.name == 'LICENSE' or p.suffix in {'.py','.sh','.js','.css','.html','.md','.json','.png','.svg','.cjs'}))
        for source in paths:
            destination=OUT/source.relative_to(ROOT)
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,destination)
        for folder in ['data','reports','checkpoints']:
            (OUT/folder).mkdir(exist_ok=True)
            (OUT/folder/'.gitkeep').write_text('')
        # Public previews link to the same bilingual documents and aggregate evidence.
        for name in ['README.md','README.zh-CN.md']:
            shutil.copy2(ROOT/name,OUT/'web'/name)
        manifest={'project':'Open JEV','snapshot':'2026-09-17','publication':'not uploaded',
                  'files':{str(p.relative_to(OUT)):digest(p) for p in OUT.rglob('*') if p.is_file()}}
        (OUT/'UPLOAD-MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    verify()
