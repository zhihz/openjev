"""Score any schema-valid JSON request locally, without retraining."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from decisionmaking.instruction import InstructionBaseline
from decisionmaking.schema import DecisionRequest

ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('request', help='JSON request file; - reads stdin')
    p.add_argument('--device', default='cpu')
    p.add_argument('--out', required=True)
    p.add_argument('--assets', default='data/instruction-assets.json')
    p.add_argument('--dtype', choices=['float32','float16','bfloat16'], default='float32')
    args = p.parse_args()
    torch.set_num_threads(4)
    raw = sys.stdin.read() if args.request == '-' else Path(args.request).read_text()
    request = DecisionRequest.model_validate_json(raw)
    rt = InstructionBaseline(ROOT/args.assets, args.device, dtype=getattr(torch,args.dtype))
    result = rt.decide(request)
    Path(args.out).write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(f'Saved {len(result["results"])} question results to {args.out}')
