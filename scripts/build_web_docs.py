"""Render publication documents locally; no remote assets or markdown execution."""
from pathlib import Path
import html
import re
import shutil
from markdown_it import MarkdownIt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'web/docs'
DOCS=['README.md','README.zh-CN.md','PERFORMANCE.md','ROADMAP_AND_POSITIONING.md',
      'release/FREEZE.md','release/PUBLISHING.md']
md=MarkdownIt('commonmark',{'html':False}).enable('table')
for name in DOCS:
    source=ROOT/name;dest=OUT/Path(name).with_suffix('.html');dest.parent.mkdir(parents=True,exist_ok=True)
    body=md.render(source.read_text())
    body=re.sub(r'href="([^":]+)\.md(#[^"]*)?"',lambda m:'href="'+m[1]+'.html'+(m[2] or '')+'"',body)
    lang='zh-CN' if name in ['README.zh-CN.md','PERFORMANCE.md','ROADMAP_AND_POSITIONING.md'] else 'en'
    dest.write_text('<!doctype html><html lang="'+lang+'"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Open JEV · '+html.escape(source.stem)+'</title><style>body{max-width:900px;margin:40px auto;padding:0 24px;font:16px/1.7 system-ui;color:#183c33;background:#f5f7f3}a{color:#27664b}pre{overflow:auto;padding:16px;background:#e6ede5}table{display:block;overflow:auto;border-collapse:collapse}th,td{padding:8px;border:1px solid #bdcdbf}code{font-size:13px}blockquote{border-left:3px solid #6b8872;padding-left:20px}h1{font-size:40px}img{max-width:100%;height:auto}</style><body>'+body+'</body></html>')
for name in ['LICENSE','release/benchmark-summary.json','release/model-identity.json']:
    dest=OUT/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/name,dest)
shutil.copytree(ROOT/'docs/images', OUT/'docs/images', dirs_exist_ok=True)
shutil.copytree(ROOT/'docs/images', ROOT/'web/docs/images', dirs_exist_ok=True)
for name in ['README.md','README.zh-CN.md']:
    shutil.copy2(ROOT/name, ROOT/'web'/name)
print('Rendered bilingual publication documentation')
