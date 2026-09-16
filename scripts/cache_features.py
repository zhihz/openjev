"""Encode once with a frozen backbone. Save raw hidden states, not trainable projections."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from decisionmaking.encoder import QwenEncoder, synchronize
from decisionmaking.data import load_records, file_hash
from decisionmaking.schema import candidate_text

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--pilot", action="store_true", help="Only encode 32 real records, report timing, then stop")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--feature-dir", default="data/features")
    p.add_argument("--report-name", default="feature-encoding")
    p.add_argument("--reuse", action="store_true", help="Reuse exact text features from the same frozen revision (CPU only)")
    args = p.parse_args()
    assets = json.loads((ROOT / "data/assets.json").read_text())
    begin = time.perf_counter()
    enc = QwenEncoder(assets["model_path"], args.device, cache_size=256)
    load_seconds = time.perf_counter()-begin
    out = ROOT / args.feature_dir
    out.mkdir(exist_ok=True, parents=True)
    timing = {"device": str(enc.device), "torch": torch.__version__, "load_seconds": load_seconds, "model_revision": assets["model_revision"], "splits": {}}
    for split in ["train", "validation", "calibration", "test"]:
        path = ROOT / args.data_dir / f"{split}.jsonl"
        rows = load_records(path)
        if args.pilot:
            # Mix both languages rather than taking the first English records.
            rows = [r for lang in ["en", "zh"] for r in [x for x in rows if x.language == lang][:16]]
        states, candidates = {}, {}
        existing = out / f"{split}.pt"
        if args.reuse and existing.exists():
            if enc.device.type != "cpu":
                raise ValueError("Reuse is limited to the CPU float32 encoding pipeline")
            previous = torch.load(existing, weights_only=True)
            previous_device = previous.get("encoding_device")
            if previous_device is None:
                old_report = ROOT / f"reports/{args.report_name}.json"
                previous_device = json.loads(old_report.read_text()).get("device") if old_report.exists() else None
            if previous_device != "cpu":
                raise ValueError("CPU encoding provenance is required before reusing legacy features")
            if previous["model_revision"] != assets["model_revision"] or previous["input_dim"] != enc.dim:
                raise ValueError("Cannot reuse features from another backbone")
            states.update(previous["states"])
            candidates.update(previous["candidates"])
        texts = list(dict.fromkeys(r.state for r in rows))
        ct = list(dict.fromkeys(candidate_text(r.question, o) for r in rows for o in r.question.options))
        wanted_states, wanted_candidates = set(texts), set(ct)
        states = {k: v for k, v in states.items() if k in wanted_states}
        candidates = {k: v for k, v in candidates.items() if k in wanted_candidates}
        synchronize(enc.device)
        start = time.perf_counter()
        for kind, strings, store, limit in [("state", texts, states, 512), ("candidate", ct, candidates, 96)]:
            strings = [s for s in strings if s not in store]
            for i in range(0, len(strings), args.batch_size):
                chunk = strings[i:i+args.batch_size]
                hs = enc.encode(chunk, max_tokens=limit, batch_size=args.batch_size)
                for text, h in zip(chunk, hs):
                    store[text] = h.half() if kind == "state" else h[-1].clone()
                print(f"{split} {kind}: {min(i+args.batch_size,len(strings))}/{len(strings)}", flush=True)
        synchronize(enc.device)
        seconds = time.perf_counter()-start
        timing["splits"][split] = {"records": len(rows), "unique_states": len(texts), "unique_candidates": len(ct), "seconds": seconds}
        if args.pilot:
            timing["mps_allocated_bytes"] = torch.mps.current_allocated_memory() if enc.device.type == "mps" else None
            break
        torch.save({"states": states, "candidates": candidates, "dataset_sha256": file_hash(path),
                    "encoding_device": str(enc.device),
                    "model_revision": assets["model_revision"], "input_dim": enc.dim}, out / f"{split}.pt")
    target = ROOT / ("reports/encoder-pilot.json" if args.pilot else f"reports/{args.report_name}.json")
    target.write_text(json.dumps(timing, indent=2))
    print(json.dumps(timing, indent=2), flush=True)


if __name__ == "__main__":
    main()
