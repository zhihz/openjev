"""Open-source competitor model runners behind BaseRunner.

All heavy dependencies (torch, transformers, laya, gliclass, requests) are
imported lazily inside load() so this module can be imported and unit-tested
in minimal environments without GPU libraries.
"""
import json
import math
import os
import subprocess
import sys
import time

from .runners import BaseRunner, _find_probs


def _select_torch_dtype(torch):
    """Select float16 on Turing (SM < 8, e.g. Colab T4) and bfloat16 on SM >= 8."""
    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    return torch.float32


def _softmax_dict(scores_by_id):
    """Numerically stable softmax over {id: float_score}."""
    if not scores_by_id:
        return {}
    m = max(scores_by_id.values())
    exps = {k: math.exp(v - m) for k, v in scores_by_id.items()}
    total = sum(exps.values())
    if total <= 0.0 or not math.isfinite(total):
        n = float(len(scores_by_id))
        return {k: 1.0 / n for k in scores_by_id}
    return {k: v / total for k, v in exps.items()}


def _normalize_probs(raw_by_id, option_ids):
    """Clamp non-finite/negative values and normalize so probabilities sum to 1."""
    cleaned = {}
    total = 0.0
    for oid in option_ids:
        val = raw_by_id.get(oid, 0.0)
        try:
            f = float(val)
        except (TypeError, ValueError):
            f = 0.0
        if not math.isfinite(f) or f < 0.0:
            f = 0.0
        cleaned[oid] = f
        total += f
    if total <= 0.0:
        n = float(len(option_ids))
        return {oid: 1.0 / n for oid in option_ids}
    return {oid: cleaned[oid] / total for oid in option_ids}


def _sorted_options(item, canonical_sort):
    opts = item["options"]
    return sorted(opts, key=lambda o: o["description"]) if canonical_sort else list(opts)


class BgeRerankerRunner(BaseRunner):
    """BAAI/bge-reranker-v2-m3 cross-encoder via pure transformers."""

    name = "bge-reranker-v2-m3"
    repo = "BAAI/bge-reranker-v2-m3"

    def load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = _select_torch_dtype(torch)
        self.tok = AutoTokenizer.from_pretrained(self.repo)
        try:
            model = AutoModelForSequenceClassification.from_pretrained(self.repo, dtype=dtype)
        except TypeError:
            model = AutoModelForSequenceClassification.from_pretrained(self.repo, torch_dtype=dtype)
        self.model = model.to(self.device).eval()

        tok_max = getattr(self.tok, "model_max_length", None)
        cfg_max = getattr(getattr(self.model, "config", None), "max_position_embeddings", None)
        candidates = [v for v in (tok_max, cfg_max, 8192) if isinstance(v, int) and 0 < v <= 32768]
        self.max_length = min(candidates) if candidates else 512

        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def _tokenize_pairs(self, pairs):
        try:
            return self.tok(
                pairs,
                padding=True,
                truncation="only_first",
                max_length=self.max_length,
                return_tensors="pt",
            )
        except (ValueError, TypeError):
            return self.tok(
                pairs,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

    def predict_one(self, item, canonical_sort=True):
        torch = self.torch
        opts = _sorted_options(item, canonical_sort)
        query = "%s\n\nQuestion: %s" % (item["state"], item["question"])
        pairs = [(query, o["description"]) for o in opts]
        inputs = self._tokenize_pairs(pairs)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        if self.device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            logits = self.model(**inputs).logits
        if self.device == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000

        if getattr(logits, "ndim", 1) == 2 and logits.shape[-1] > 1:
            logits_1d = logits[:, -1]
        else:
            logits_1d = logits.view(-1)
        scores = [float(v) for v in logits_1d.float().cpu().tolist()]
        raw_logits = {o["id"]: s for o, s in zip(opts, scores)}
        probs = _softmax_dict(raw_logits)
        return {
            "choice": max(probs, key=probs.get),
            "probabilities": probs,
            "raw_logits": raw_logits,
            "elapsed_ms": elapsed,
        }

    def peak_vram_mb(self):
        if getattr(self, "device", None) != "cuda":
            return None
        return self.torch.cuda.max_memory_allocated() / (2 ** 20)

    def unload(self):
        self.model = None
        self.tok = None
        super().unload()


class LayaRunner(BaseRunner):
    """convaiinnovations/laya-typed-decisions typed-decision runner."""

    name = "laya-421m"
    repo = "convaiinnovations/laya-typed-decisions"

    def load(self):
        import laya
        import torch

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.agent = laya.load(self.repo)
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def _build_questions(questions):
        qs = {}
        for q in questions:
            qs[q["id"]] = {
                "type": "choice",
                "instructions": q["question"],
                "criteria": {"o%d" % i: o["description"] for i, o in enumerate(q["options"])},
            }
        return qs

    @staticmethod
    def _extract_probs(result, qid, keys):
        if isinstance(result, dict):
            for container_key in ("answers", "questions"):
                container = result.get(container_key)
                if isinstance(container, dict) and qid in container:
                    qres = container[qid]
                    if isinstance(qres, dict):
                        for prob_key in ("probabilities", "probs", "scores"):
                            sub = qres.get(prob_key)
                            if isinstance(sub, dict):
                                found = _find_probs(sub, keys)
                                if found:
                                    return found
                    found = _find_probs(qres, keys)
                    if found:
                        return found
        found = _find_probs(result, keys)
        if found:
            return found
        raise RuntimeError("cannot parse laya response for %s: %s" % (qid, json.dumps(result, default=str)[:400]))

    def predict_one(self, item, canonical_sort=True):
        opts = _sorted_options(item, canonical_sort)
        q_item = dict(item, options=opts)
        questions = self._build_questions([q_item])

        if self.device == "cuda":
            self.torch.cuda.synchronize()
        start = time.perf_counter()
        result = self.agent.predict(item["state"], questions)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000

        keys = ["o%d" % i for i in range(len(opts))]
        found = self._extract_probs(result, item["id"], keys)
        mapped = {o["id"]: found["o%d" % i] for i, o in enumerate(opts)}
        probs = _normalize_probs(mapped, [o["id"] for o in opts])
        return {
            "choice": max(probs, key=probs.get),
            "probabilities": probs,
            "raw_logits": None,
            "elapsed_ms": elapsed,
        }

    def predict_multi(self, state, questions):
        uniq = [dict(q, id="q%d" % i) for i, q in enumerate(questions)]
        payload = self._build_questions(uniq)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        start = time.perf_counter()
        self.agent.predict(state, payload)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        return {"elapsed_ms": (time.perf_counter() - start) * 1000}

    def peak_vram_mb(self):
        if getattr(self, "device", None) != "cuda":
            return None
        return self.torch.cuda.max_memory_allocated() / (2 ** 20)

    def unload(self):
        self.agent = None
        super().unload()


class GLiClassRunner(BaseRunner):
    """knowledgator/gliclass zero-shot classifier."""

    name = "gliclass-multilang"
    repo = "knowledgator/gliclass-multilang-ultra"

    def load(self):
        import torch
        from gliclass import GLiClassModel, ZeroShotClassificationPipeline
        from transformers import AutoTokenizer

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = _select_torch_dtype(torch)
        self.tok = AutoTokenizer.from_pretrained(self.repo)
        try:
            model = GLiClassModel.from_pretrained(self.repo, torch_dtype=dtype)
        except TypeError:
            model = GLiClassModel.from_pretrained(self.repo)
        try:
            self.model = model.to(self.device, dtype=dtype).eval()
        except TypeError:
            self.model = model.to(self.device).eval()

        # Use multi-label so the pipeline returns scores for every candidate
        # instead of only top-1 (single-label zeros out others and distorts NLL/ECE).
        self.pipe = ZeroShotClassificationPipeline(
            self.model,
            self.tok,
            classification_type="multi-label",
            device=self.device,
        )
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()

    def _run_pipe(self, item, labels):
        text = "%s\n\nQuestion: %s" % (item["state"], item["question"])
        try:
            return self.pipe(text, labels, threshold=0.0)
        except Exception:
            # Fallback: truncate long context while preserving the question.
            short_state = item["state"][:1500]
            fallback_text = "%s\n\nQuestion: %s" % (short_state, item["question"])
            return self.pipe(fallback_text, labels, threshold=0.0)

    def predict_one(self, item, canonical_sort=True):
        opts = _sorted_options(item, canonical_sort)
        labels = [o["description"] for o in opts]

        if self.device == "cuda":
            self.torch.cuda.synchronize()
        start = time.perf_counter()
        raw = self._run_pipe(item, labels)
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000

        preds = raw[0] if isinstance(raw, list) and raw and isinstance(raw[0], list) else raw
        score_by_label = {}
        if isinstance(preds, list):
            for entry in preds:
                if isinstance(entry, dict) and "label" in entry and "score" in entry:
                    score_by_label[entry["label"]] = entry["score"]

        raw_scores = {o["id"]: score_by_label.get(o["description"], 0.0) for o in opts}
        probs = _normalize_probs(raw_scores, [o["id"] for o in opts])
        return {
            "choice": max(probs, key=probs.get),
            "probabilities": probs,
            "raw_logits": None,
            "elapsed_ms": elapsed,
        }

    def peak_vram_mb(self):
        if getattr(self, "device", None) != "cuda":
            return None
        return self.torch.cuda.max_memory_allocated() / (2 ** 20)

    def unload(self):
        self.pipe = None
        self.model = None
        self.tok = None
        super().unload()


class GLiClassLargeRunner(GLiClassRunner):
    """Lighter GLiClass fallback model for T4 VRAM safety."""

    name = "gliclass-large-v3"
    repo = "knowledgator/gliclass-large-v3.0"


class KevRunner(BaseRunner):
    """Base runner for jaredpalmer/kev-* models via local /v1/systemone server."""

    name = "kev-4b"
    repo = "jaredpalmer/kev-4b"
    port = 8009
    startup_timeout = 900
    request_timeout = 300

    def load(self):
        import requests
        import torch

        self.requests = requests
        self.torch = torch
        env = os.environ.copy()
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 8:
            env["KEV_DTYPE"] = "fp16"
        else:
            env.setdefault("KEV_DTYPE", "bf16")

        self.proc = subprocess.Popen(
            [sys.executable, "-m", "kev.serve", "--run", self.repo, "--port", str(self.port)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        deadline = time.time() + self.startup_timeout
        url = "http://127.0.0.1:%d/docs" % self.port
        while time.time() < deadline:
            if self.proc.poll() is not None:
                out = self.proc.stdout.read()[-1200:] if self.proc.stdout else ""
                raise RuntimeError("kev server (%s) exited with code %s: %s" % (self.repo, self.proc.returncode, out))
            try:
                if requests.get(url, timeout=2).status_code < 500:
                    return
            except Exception:  # noqa: BLE001
                time.sleep(5)
        self.unload()
        raise RuntimeError("kev server (%s) did not become ready within %ds" % (self.repo, self.startup_timeout))

    @staticmethod
    def _payload(state, questions):
        qs = {}
        for q in questions:
            qs[q["id"]] = {
                "type": "choice",
                "instructions": q["question"],
                "criteria": {"o%d" % i: o["description"] for i, o in enumerate(q["options"])},
            }
        return {"state": state, "questions": qs}

    def _post(self, payload):
        url = "http://127.0.0.1:%d/v1/systemone" % self.port
        try:
            resp = self.requests.post(url, json=payload, timeout=self.request_timeout)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError("kev request failed (%s): %s" % (self.repo, exc)) from exc
        if resp.status_code >= 400:
            raise RuntimeError("kev HTTP %d (%s): %s" % (resp.status_code, self.repo, resp.text[:400]))
        return resp.json()

    def predict_one(self, item, canonical_sort=True):
        opts = _sorted_options(item, canonical_sort)
        q_item = dict(item, options=opts)

        start = time.perf_counter()
        data = self._post(self._payload(item["state"], [q_item]))
        elapsed = (time.perf_counter() - start) * 1000

        keys = ["o%d" % i for i in range(len(opts))]
        found = None
        if isinstance(data, dict):
            for k in ("questions", "answers"):
                if k in data:
                    found = _find_probs(data[k], keys)
                    if found:
                        break
        if not found:
            found = _find_probs(data, keys)
        if not found:
            raise RuntimeError("cannot parse kev response (%s): %s" % (self.repo, json.dumps(data)[:400]))

        mapped = {o["id"]: found["o%d" % i] for i, o in enumerate(opts)}
        probs = _normalize_probs(mapped, [o["id"] for o in opts])
        return {
            "choice": max(probs, key=probs.get),
            "probabilities": probs,
            "raw_logits": None,
            "elapsed_ms": elapsed,
        }

    def predict_multi(self, state, questions):
        uniq = [dict(q, id="q%d" % i) for i, q in enumerate(questions)]
        start = time.perf_counter()
        self._post(self._payload(state, uniq))
        return {"elapsed_ms": (time.perf_counter() - start) * 1000}

    def unload(self):
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except Exception:  # noqa: BLE001
                    pass
            self.proc = None
        super().unload()


class Kev08BRunner(KevRunner):
    """jaredpalmer/kev-0.8b via local /v1/systemone server."""

    name = "kev-0.8b"
    repo = "jaredpalmer/kev-0.8b"
    port = 8010


COMPETITOR_REGISTRY = {
    c.name: c
    for c in (
        BgeRerankerRunner,
        LayaRunner,
        GLiClassRunner,
        GLiClassLargeRunner,
        KevRunner,
        Kev08BRunner,
    )
}
