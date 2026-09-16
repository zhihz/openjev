import json
import math
from pathlib import Path
import time

import torch

from .encoder import QwenEncoder, synchronize
from .model import DecisionHead, HeadConfig
from .schema import DecisionRequest, candidate_text
from .data import file_hash


class DecisionRuntime:
    def __init__(self, checkpoint, assets, device="auto", dtype=None):
        self.checkpoint_sha256 = file_hash(checkpoint)
        assets = json.loads(Path(assets).read_text())
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.metadata = payload["metadata"]
        if self.metadata["status"] not in {"trained_pilot", "adaptation_probe"}:
            raise ValueError("A trained checkpoint is required")
        if assets["model_revision"] != self.metadata["model_revision"]:
            raise ValueError("Backbone revision mismatch")
        self.encoder = QwenEncoder(assets["model_path"], device, dtype=dtype)
        if self.metadata.get("adapter"):
            from .adapters import inject_lora, load_adapter
            inject_lora(self.encoder.model, **self.metadata["adapter"])
            load_adapter(self.encoder.model, payload["adapter_state"])
            self.encoder.model.requires_grad_(False)
            self.encoder.model.eval()
            self.encoder.cache.clear()
        self.head = DecisionHead(HeadConfig(**self.metadata["head_config"])).to(self.encoder.device).eval()
        self.head.load_state_dict(payload["state_dict"])

    @torch.no_grad()
    def decide(self, request: DecisionRequest):
        synchronize(self.encoder.device)
        start = time.perf_counter()
        state = self.encoder.encode([request.state], max_tokens=512)[0].to(self.encoder.device)
        texts = [candidate_text(q, o) for q in request.questions for o in q.options]
        vectors = self.encoder.encode(texts, max_tokens=96)
        candidates = torch.stack([v[-1] for v in vectors]).to(self.encoder.device)
        group_ids = torch.tensor([[i for i, q in enumerate(request.questions) for _ in q.options]], device=self.encoder.device)
        logits = self.head(state[None], torch.ones(1, len(state), dtype=torch.bool, device=state.device), candidates[None], group_ids)[0]
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite model output")
        results, offset = [], 0
        for q in request.questions:
            temp = self.metadata["temperatures"].get(q.type, 1.0)
            probs = (logits[offset:offset+len(q.options)]/temp).softmax(-1).cpu().tolist()
            offset += len(q.options)
            values = {o.id: p for o, p in zip(q.options, probs)}
            entropy = -sum(p*math.log(p) for p in probs if p > 0)
            item = {"id": q.id, "type": q.type, "choice": q.options[max(range(len(probs)), key=probs.__getitem__)].id,
                    "probabilities": values, "distribution_concentration": 1-entropy/math.log(len(probs)),
                    "calibration": "Temperature fitted on checkpoint calibration split only; not a per-input correctness probability" if q.type in self.metadata["temperatures"] else "uncalibrated / no training validation for this task type"}
            if q.type == "binary":
                item["probability"] = values[q.positive_id]
            if q.type == "score":
                item["score"] = sum(p*o.value for p, o in zip(probs, q.options))
            results.append(item)
        synchronize(self.encoder.device)
        return {"results": results, "elapsed_ms": (time.perf_counter()-start)*1000,
                "model_revision": self.metadata["model_revision"], "device": str(self.encoder.device),
                "checkpoint_sha256": self.checkpoint_sha256,
                "status": self.metadata["status"], "scope": self.metadata["scope"]}
