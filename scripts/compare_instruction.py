"""Compare frozen models under one scoring protocol, without fitting scores."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decisionmaking.data import file_hash
from scripts.summarize_probability_quality import metrics


def compare(paths):
    reports = [json.loads(p.read_text()) for p in paths]
    reference = reports[0]
    for report in reports:
        if report['suite_sha256'] != reference['suite_sha256'] or report['protocol_sha256'] != reference['protocol_sha256']:
            raise ValueError('Comparison requires identical suite and scoring protocol')
        if report['project_training']:
            raise ValueError('Expected frozen baseline with no project training')
        if [(r['id'],r['request'],r['expected']) for r in report['results']] != [(r['id'],r['request'],r['expected']) for r in reference['results']]:
            raise ValueError('Evaluated requests or labels differ')
    models = []
    for path, report in zip(paths, reports):
        rows = report['results']; families = defaultdict(list)
        for row in rows: families[row['task_family']].append(row)
        models.append({'report':str(path),'report_sha256':file_hash(path),
            'revision':report['checkpoint_sha256_or_revision'],'dtype':report['dtype'],
            'correct':report['correct'],'n':report['n'],'screening_passed':report['screening_passed'],
            'probability_quality':metrics(rows),
            'median_inference_ms':statistics.median(r['elapsed_ms'] for r in rows),
            'by_task':{k:{'correct':sum(r['correct'] for r in v),'n':len(v)} for k,v in families.items()},
            'fixed_vs_first':sum(not a['correct'] and b['correct'] for a,b in zip(reference['results'],rows)),
            'regressed_vs_first':sum(a['correct'] and not b['correct'] for a,b in zip(reference['results'],rows))})
    return {'suite_sha256':reference['suite_sha256'],'protocol_sha256':reference['protocol_sha256'],
        'models':models,'accepted':False,
        'limitations':'Existing development suite with correlated bilingual views. Different pretraining/post-training and model chat templates; not a controlled parameter-count ablation. No calibration fitted.'}


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('reports', nargs='+', type=Path); p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    if args.out.exists(): raise ValueError('Choose a new output path; preserve previous comparisons')
    result = compare(args.reports)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False, indent=2))
