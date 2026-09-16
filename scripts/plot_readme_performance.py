"""Generate README charts from frozen aggregate evidence (requires matplotlib)."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--font', help='Optional path to a font with Chinese glyphs')
args=parser.parse_args()
candidates=[args.font,'/System/Library/Fonts/Supplemental/Arial Unicode.ttf',
            '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']
font=next((Path(p) for p in candidates if p and Path(p).exists()),None)
if not font:
    raise SystemExit('Supply --font with a Chinese-capable font file')
font_manager.fontManager.addfont(str(font))
plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
                     'font.size':12,'axes.unicode_minus':False})
data=json.loads((ROOT/'release/benchmark-summary.json').read_text())['results']['latency-summary.json']
out=ROOT/'docs/images';out.mkdir(parents=True,exist_ok=True)
for lang in ['en','zh']:
    zh=lang=='zh'
    fig,axes=plt.subplots(1,2,figsize=(14,7.2),gridspec_kw={'width_ratios':[1,1.3]})
    bg='#f5f7f3';ink='#183c33';muted='#64776a';green='#2c684c';gray='#a6b8a9'
    fig.patch.set_facecolor(bg)
    fig.subplots_adjust(left=.08,right=.95,top=.70,bottom=.27,wspace=.4)
    fig.text(.06,.92,'Open JEV',fontsize=24,fontweight='bold',color=ink)
    fig.text(.06,.855,'本机推理性能 · 冻结观察值' if zh else 'Local inference performance · frozen observations',fontsize=19,color=ink)
    fig.text(.06,.805,'Apple M3 · 16 GB · Qwen3-4B-Instruct-2507 · 2026-09-17',fontsize=12,color=muted)
    values=[[data['before']['median_ms'],data['mlx8']['median_ms']],
            [data['before']['first_ms'],data['mlx8']['first_ms'],data['mlx8-after-idle']['first_ms']]]
    labels=[['FP16','MLX 8-bit'],['FP16','MLX 8-bit','MLX 空闲后' if zh else 'MLX after idle']]
    titles=['八个短请求的中位耗时' if zh else 'Median of eight short requests',
            '不同轮次的首次请求' if zh else 'First request in separate runs']
    for ax,vals,labs,title in zip(axes,values,labels,titles):
        ax.set_facecolor(bg);bars=ax.bar(range(len(vals)),vals,color=[gray]+[green]*(len(vals)-1),width=.55)
        ax.set_xticks(range(len(vals)),labs);ax.set_ylim(0,max(vals)*1.25)
        ax.set_ylabel('毫秒 · 越低越好' if zh else 'Milliseconds · lower is better',color=muted)
        ax.set_title(title,loc='left',pad=22,color=ink,fontsize=14)
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['left','bottom']].set_color('#cbd7ce')
        ax.tick_params(colors=muted);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
        for bar,value in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,value+max(vals)*.045,f'{value:,.0f} ms',ha='center',fontsize=13,color=ink,fontweight='bold')
    gain=(1-data['mlx8']['median_ms']/data['before']['median_ms'])*100
    note=(f'观测中位延迟降低 {gain:.1f}%；不是普遍提升十倍。右图各柱来自不同运行条件。\n'
          '空闲后观测：84 秒无请求；未使用答案缓存或持续后台预热。\n'
          '同机顺序观察、小样本；不是严格控制负载的基准，也不是竞品对比。'
          if zh else
          f'Observed median reduction: {gain:.1f}%, not a general 10x speedup. Right-hand bars have different run conditions.\n'
          'Idle observation: 84 seconds without requests; no answer cache or continuous background warmup.\n'
          'Small, sequential same-machine observations; not a controlled benchmark or a competitor comparison.')
    fig.text(.06,.155,note,fontsize=10,color=muted,linespacing=1.7)
    fig.text(.06,.04,'Source: release/benchmark-summary.json · latency-summary.json',fontsize=9,color=muted)
    fig.savefig(out/f'performance-{lang}.png',dpi=150,facecolor=bg)
    plt.close(fig)
print('Rendered English and Chinese performance charts from frozen data')
