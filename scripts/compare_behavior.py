"""Compare identical diagnostic suites without treating them as unseen benchmarks."""
import argparse
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--before',default='reports/behavior-before.json')
    p.add_argument('--after',default='reports/behavior-revision.json')
    p.add_argument('--out',default='reports/behavior-comparison.md')
    args=p.parse_args()
    before,after=[json.loads(Path(x).read_text()) for x in [args.before,args.after]]
    if before['suite_sha256']!=after['suite_sha256']:
        raise ValueError('Cannot compare different suites')
    old={r['id']:r for r in before['results']}
    transitions={'fixed':[],'regressed':[],'still_wrong':[],'still_correct':[]}
    for r in after['results']:
        b=old[r['id']]['correct'];a=r['correct']
        key='still_correct' if a and b else 'fixed' if a else 'regressed' if b else 'still_wrong'
        transitions[key].append(r['id'])
    lines=['# 已知行为诊断对照','',
           f"原版 {before['correct']}/{before['n']} → 修订版 {after['correct']}/{after['n']}。",
           '这是用于开发的诊断集，不是未见任务泛化验收。','',
           '| 类别 | 原版 | 修订版 |','| --- | --- | --- |']
    for tag,group in before['groups'].items():
        other=after['groups'][tag]
        lines.append(f"| {tag} | {group['correct']}/{group['n']} | {other['correct']}/{other['n']} |")
    for name,ids in transitions.items():
        lines += ['',f'## {name} ({len(ids)})','']+[f'- `{i}`' for i in ids]
    Path(args.out).write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:len(v) for k,v in transitions.items()}))


if __name__=='__main__':main()
