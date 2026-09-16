"""Audit matching controls and summarize feasibility separately from quality."""
import argparse,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--frozen-report',default='reports/frozen-80.json')
    p.add_argument('--lora-report',default='reports/lora-80.json')
    p.add_argument('--out',default='reports/adaptation-comparison.json')
    args=p.parse_args()
    runs={n:json.loads((ROOT/path).read_text()) for n,path in [('frozen',args.frozen_report),('lora',args.lora_report)]}
    a,b=runs.values()
    assert a['initial_sha256']==b['initial_sha256']
    assert a['dataset_audit']==b['dataset_audit']
    assert [s['record_ids'] for s in a['history']]==[s['record_ids'] for s in b['history']]
    assert [r['id'] for r in a['before']['records']]==[r['id'] for r in b['before']['records']]
    assert abs(a['before']['macro_source_language_nll']-b['before']['macro_source_language_nll'])<1e-5
    results={}
    for name,r in runs.items():
        durations=[s['seconds'] for s in r['history']]
        results[name]={'steps':len(durations),'batch_size':r['args']['batch_size'],'trainable_parameters':r['trainable_parameters'],'before_nll':r['before']['macro_source_language_nll'],'after_nll':r['after']['macro_source_language_nll'],'step_median_seconds':statistics.median(durations),'training_seconds':sum(durations),'total_seconds':r['total_seconds'],'max_observed_mps_driver_bytes':max(s.get('mps_driver_bytes',0) for s in r['history']),'process_peak_rss_bytes':r['process_peak_rss_bytes'],'adapter_update_norm':r['adapter_update_norm']}
    report={'matched_initial_data_schedule_validation':True,'validation_records':len(a['before']['records']),'runs':results,'note':'Matched steps and data, not matched compute. Development slice is not generalization acceptance. GPU memory is observed end-of-step allocation, not a sampled peak. No cloud run.'}
    (ROOT/args.out).write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
