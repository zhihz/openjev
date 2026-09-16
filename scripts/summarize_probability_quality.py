"""Describe held-out prediction scores without fitting a calibration parameter."""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


def metrics(rows):
    nll = brier = 0.0
    bins = defaultdict(list)
    for row in rows:
        ps = row['prediction']['probabilities']
        expected = row['expected']
        if expected not in ps or any(not math.isfinite(p) or p < 0 or p > 1 for p in ps.values()):
            raise ValueError('Invalid probability vector or expected answer')
        if not math.isclose(sum(ps.values()), 1, abs_tol=1e-5):
            raise ValueError('Probability vector must sum to one')
        nll -= math.log(max(ps[expected], 1e-12))
        brier += sum((p - float(k == expected))**2 for k,p in ps.items())
        top = max(ps, key=ps.get); confidence = ps[top]
        bins[min(int(confidence*10), 9)].append((confidence, float(top == expected)))
    if not rows:
        raise ValueError('Empty predictions')
    n = len(rows)
    ece = sum(abs(sum(c-y for c,y in pairs)) for pairs in bins.values())/n
    return {'n':n, 'nll':nll/n, 'multiclass_brier_sum':brier/n,
            'top_label_ece_10_equal_width_bins':ece,
            'bin_counts':{str(i):len(bins.get(i, [])) for i in range(10)}}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('report'); p.add_argument('--out', required=True)
    args = p.parse_args()
    path = Path(args.report); report = json.loads(path.read_text())
    groups = defaultdict(list)
    for r in report['results']:
        groups[r['task_family']+'/'+r['state_language']+'->'+r['query_language']].append(r)
    result = {'source_report':str(path), 'source_report_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
              'overall':metrics(report['results']), 'groups':{k:metrics(v) for k,v in groups.items()},
              'fitted_calibration':False,
              'limitations':'Development diagnostics, small groups and correlated bilingual views; ECE is bin-dependent. NLL probabilities floored at 1e-12. No claim of calibrated real-world correctness.'}
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result['overall'], indent=2))
