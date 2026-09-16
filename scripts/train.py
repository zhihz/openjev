"""Frozen-Qwen V0/V1 supervised training, validation selection, separate calibration."""
import argparse
import json
from pathlib import Path
import platform
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from decisionmaking.data import load_records, file_hash, audit_splits
from decisionmaking.encoder import choose_device, synchronize
from decisionmaking.metrics import classification_metrics
from decisionmaking.model import HeadConfig, DecisionHead
from decisionmaking.training import batch_features, collect_logits, fit_temperatures

ROOT = Path(__file__).resolve().parents[1]


def report_metrics(rows, logits, temps):
    report = {}
    for lang in ["en", "zh"]:
        for kind in ["choice", "binary"]:
            pairs = [(r, z) for r, z in zip(rows, logits) if r.language == lang and r.question.type == kind]
            if not pairs:
                continue
            schemas={tuple((o.id, o.description) for o in r.question.options) for r,z in pairs}
            if len(schemas)==1:
                metrics=classification_metrics([(z/temps.get(kind,1)).softmax(-1).tolist() for r,z in pairs],
                    [max(range(len(r.target)),key=r.target.__getitem__) for r,z in pairs])
            else:
                # Dynamic candidate positions are not global class labels. Do not report a bogus macro-F1.
                probs=[(z/temps.get(kind,1)).softmax(-1) for r,z in pairs]
                correct=[float(p.argmax().item()==max(range(len(r.target)),key=r.target.__getitem__)) for (r,z),p in zip(pairs,probs)]
                metrics={"n":len(pairs),"accuracy":sum(correct)/len(correct),"macro_f1":None,
                    "nll":sum(-(torch.tensor(r.target)*p.clamp_min(1e-12).log()).sum().item() for (r,z),p in zip(pairs,probs))/len(pairs),
                    "brier":sum(((p-torch.tensor(r.target))**2).sum().item() for (r,z),p in zip(pairs,probs))/len(pairs),
                    "note":"Mixed schemas: accuracy/NLL/Brier only, no pooled class-index F1"}
            report[f"{lang}/{kind}"]=metrics
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--set-comparison", action="store_true")
    p.add_argument("--output", default="checkpoints/pilot.pt")
    p.add_argument("--data-dir", default="data/processed")
    p.add_argument("--feature-dir", default="data/features")
    p.add_argument("--scope", default="MASSIVE 8-intent balanced pilot; binary derived from intent labels; score and arbitrary tasks unvalidated")
    args = p.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    device = choose_device(args.device)
    paths = {s: ROOT / args.data_dir / f"{s}.jsonl" for s in ["train", "validation", "calibration", "test"]}
    audit = audit_splits(paths)
    rows = {s: load_records(path) for s, path in paths.items()}
    features = {s: torch.load(ROOT / args.feature_dir / f"{s}.pt", weights_only=True) for s in paths}
    assets = json.loads((ROOT / "data/assets.json").read_text())
    for s, f in features.items():
        if f["dataset_sha256"] != file_hash(paths[s]) or f["model_revision"] != assets["model_revision"]:
            raise ValueError(f"Stale features in {s}; regenerate")
    config = HeadConfig(input_dim=features["train"]["input_dim"], set_comparison=args.set_comparison)
    model = DecisionHead(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    start, best, best_state = time.perf_counter(), float("inf"), None
    history = []
    for epoch in range(args.epochs):
        model.train()
        order = list(rows["train"])
        random.shuffle(order)
        losses = []
        for offset in range(0, len(order), args.batch_size):
            b = order[offset:offset+args.batch_size]
            states, mask, q, groups, target = batch_features(b, features["train"], device, permute=True)
            z = model(states, mask, q, groups).masked_fill(groups < 0, -1e4)
            loss = -(target * F.log_softmax(z, -1)).sum(-1).mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; stopping")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            losses.append(loss.item())
        val = collect_logits(model, rows["validation"], features["validation"], device)
        val_loss = sum(-(torch.tensor(r.target)*z.log_softmax(-1)).sum().item()
                       for r, z in zip(rows["validation"], val))/len(val)
        item = {"epoch": epoch+1, "train_loss": sum(losses)/len(losses), "validation_nll": val_loss}
        history.append(item)
        print(json.dumps(item), flush=True)
        if val_loss < best:
            best = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    cal = collect_logits(model, rows["calibration"], features["calibration"], device)
    temps = fit_temperatures(rows["calibration"], cal)
    test = collect_logits(model, rows["test"], features["test"], device)
    # Same frozen backbone, cosine similarity baseline using final valid state token.
    from decisionmaking.schema import candidate_text
    def baseline_logits(split):
        output = []
        for row in rows[split]:
            state = features[split]["states"][row.state][-1].float()
            qs = torch.stack([features[split]["candidates"][candidate_text(row.question, o)] for o in row.question.options])
            output.append(F.cosine_similarity(state[None], qs, dim=-1))
        return output
    baseline = baseline_logits("test")
    baseline_temps = fit_temperatures(rows["calibration"], baseline_logits("calibration"))
    synchronize(device)
    metadata = {"status": "trained_pilot", "scope": args.scope,
                "model_revision": assets["model_revision"], "head_config": config.to_dict(), "temperatures": temps,
                "seed": args.seed, "device": str(device), "torch": str(torch.__version__), "python": platform.python_version(),
                "dataset_audit": audit, "training_seconds": time.perf_counter()-start, "history": history,
                "metrics_raw": report_metrics(rows["test"], test, {}), "metrics_calibrated": report_metrics(rows["test"], test, temps),
                "cosine_baseline_uncalibrated": report_metrics(rows["test"], baseline, {}),
                "cosine_baseline_calibrated": report_metrics(rows["test"], baseline, baseline_temps),
                "trainable_parameters": sum(p.numel() for p in model.parameters())}
    metadata["source_metrics"]={source:report_metrics([r for r in rows["test"] if r.source==source],
        [z for r,z in zip(rows["test"],test) if r.source==source],temps) for source in sorted({r.source for r in rows["test"]})}
    output = ROOT / args.output
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.save({"state_dict": best_state, "metadata": metadata}, output)
    report = ROOT / f"reports/{output.stem}-training.json"
    report.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    preds = [{"id": r.id, "language": r.language, "type": r.question.type, "target": r.target, "logits": z.tolist()}
             for r, z in zip(rows["test"], test)]
    (ROOT / f"reports/{output.stem}-predictions.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in preds)+"\n")
    print(json.dumps({"checkpoint": str(output), "seconds": metadata["training_seconds"], "metrics": metadata["metrics_calibrated"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
