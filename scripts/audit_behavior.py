import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from decisionmaking.data import file_hash, load_records
from decisionmaking.runtime import DecisionRuntime
from decisionmaking.schema import DecisionRequest
from decisionmaking.training import collect_logits

ROOT = Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",default="checkpoints/pilot.pt")
    p.add_argument("--out",default="reports/behavior-before.json")
    p.add_argument("--backend",choices=["shared","reranker"],default="shared")
    p.add_argument("--require-all",action="store_true",help="Exit nonzero if any behavioral regression fails")
    args=p.parse_args()
    torch.set_num_threads(4)
    if args.backend=="shared":
        rt=DecisionRuntime(ROOT/args.checkpoint,ROOT/"data/assets.json","cpu")
    else:
        from decisionmaking.reranker import RerankerBaseline
        rt=RerankerBaseline(ROOT/"data/reranker-assets.json","cpu")
    cases=[json.loads(x) for x in (ROOT/"data/behavior-suite.jsonl").read_text().splitlines()]
    results=[]
    for case in cases:
        result=rt.decide(DecisionRequest.model_validate(case["request"]))
        pred=result["results"][0]
        row={**case,"prediction":pred,"correct":pred["choice"]==case["expected"],"elapsed_ms":result["elapsed_ms"]}
        results.append(row)
        print(case["id"],row["correct"],pred["choice"],flush=True)
    groups=defaultdict(list)
    for r in results:
        groups[r["tag"]].append(r["correct"])
    summary={k:{"correct":sum(v),"n":len(v)} for k,v in groups.items()}
    parity=None
    if args.backend=="shared" and args.checkpoint=="checkpoints/pilot.pt":
        features=torch.load(ROOT/"data/features/test.pt",weights_only=True)
        all_rows=load_records(ROOT/"data/processed/test.jsonl")
        rows=[next(r for r in all_rows if r.language==lang and r.question.type==kind) for lang in ["en","zh"] for kind in ["choice","binary"]]
        zs=collect_logits(rt.head,rows,features,rt.encoder.device)
        errors=[]
        for r,z in zip(rows,zs):
            offline=(z/rt.metadata["temperatures"][r.question.type]).softmax(-1).tolist()
            online=rt.decide(DecisionRequest(state=r.state,questions=[r.question]))["results"][0]["probabilities"]
            errors.append(max(abs(p-online[o.id]) for p,o in zip(offline,r.question.options)))
        parity={"checked_records":len(rows),"max_abs_probability_error":max(errors),"same_top1":all(
            max(range(len(z)),key=z.__getitem__)==max(range(len(r.question.options)),key=lambda j:rt.decide(DecisionRequest(state=r.state,questions=[r.question]))["results"][0]["probabilities"][r.question.options[j].id]) for r,z in zip(rows,zs))}
    payload={"backend":args.backend,"suite_sha256":file_hash(ROOT/"data/behavior-suite.jsonl"),
             "checkpoint_sha256":rt.checkpoint_sha256 if args.backend=="shared" else None,
             "correct":sum(r["correct"] for r in results),"n":len(results),"groups":summary,
             "parity":parity,"results":results,"note":"Authored diagnosis and user regressions, not independent benchmark or calibration evaluation"}
    (ROOT/args.out).write_text(json.dumps(payload,ensure_ascii=False,indent=2))
    print(json.dumps({"correct":payload["correct"],"n":payload["n"],"groups":summary,"parity":parity},indent=2))
    if args.require_all and payload["correct"] != payload["n"]:
        raise SystemExit(1)


if __name__=="__main__":main()
