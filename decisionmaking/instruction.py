"""Frozen instruction model: one next-token readout per arbitrary question.

The pretrained backbone is autoregressive. This adapter does not generate prose
or train on user questions. Label-token probabilities are conditional on the
provided candidates, not calibrated truth probabilities.
"""
import hashlib
import json
import time
from pathlib import Path
import torch
from .encoder import choose_device, synchronize

from .prompts import SYSTEM, LABELS, messages


class InstructionBaseline:
    def __init__(self, assets, device="cpu", dtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.assets = json.loads(Path(assets).read_text())
        self.device = choose_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(self.assets["model_path"], local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(self.assets["model_path"], local_files_only=True,
            dtype=dtype, attn_implementation="sdpa").to(self.device).eval()
        self.model.requires_grad_(False)
        tokens = [self.tokenizer.encode(label, add_special_tokens=False) for label in LABELS]
        if any(len(t) != 1 for t in tokens) or len({t[0] for t in tokens}) != len(LABELS):
            raise ValueError("Candidate labels must be distinct single tokens")
        self.label_ids = [t[0] for t in tokens]
        self.protocol = {"system": SYSTEM, "ordering": "description Unicode ascending",
                         "readout": "single next-token label softmax", "enable_thinking": False,
                         "max_input_tokens": 4096, "calibration": "none"}
        self.protocol_sha256 = hashlib.sha256(json.dumps(self.protocol, sort_keys=True).encode()).hexdigest()

    @torch.no_grad()
    def decide(self, request):
        synchronize(self.device)
        start = time.perf_counter()
        results = []
        timings = []
        for q in request.questions:
            question_start = time.perf_counter()
            chat, ordered = messages(request.state, q)
            prompt = self.tokenizer.apply_chat_template(chat, tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
            if inputs.input_ids.shape[1] > self.protocol["max_input_tokens"]:
                raise ValueError("Instruction baseline input exceeds 4096 tokens; no truncation applied")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            prepared = time.perf_counter()
            # One transfer/synchronization. The small final-vocabulary readout
            # runs on CPU instead of several separate Metal scalar round trips.
            logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
            forwarded = time.perf_counter()
            if not torch.isfinite(logits).all():
                raise ValueError("Non-finite instruction model output")
            z = logits[self.label_ids[:len(ordered)]]
            ps = z.softmax(-1).cpu().tolist()
            by_id = {o.id: p for o, p in zip(ordered, ps)}
            r = {"id": q.id, "type": q.type, "choice": ordered[z.argmax().item()].id,
                 "probabilities": {o.id: by_id[o.id] for o in q.options},
                 "raw_label_logits": {o.id: v for o, v in zip(ordered, z.cpu().tolist())},
                 "candidate_token_mass": float(torch.exp(torch.logsumexp(z, 0) - torch.logsumexp(logits, 0))),
                 "input_tokens": inputs["input_ids"].shape[1],
                 "calibration": "uncalibrated distribution conditional on supplied candidate labels"}
            if q.type == "binary":
                r["probability"] = by_id[q.positive_id]
            if q.type == "score":
                r["score"] = sum(by_id[o.id] * o.value for o in q.options)
            results.append(r)
            timings.append({"id": q.id, "prepare_ms": (prepared-question_start)*1000,
                            "forward_and_transfer_ms": (forwarded-prepared)*1000,
                            "readout_ms": (time.perf_counter()-forwarded)*1000})
        synchronize(self.device)
        return {"results": results, "elapsed_ms": (time.perf_counter()-start)*1000,
                "device": str(self.device), "model_revision": self.assets["model_revision"],
                "protocol_sha256": self.protocol_sha256, "status": "instruction_baseline",
                "timings": timings, "implementation": "torch-single-transfer-v1",
                "scope": "Frozen general instruction baseline; no project training; not shared-state"}
