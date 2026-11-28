"""Frozen instruction model: one next-token readout per arbitrary question.

The pretrained backbone is autoregressive. This adapter does not generate prose
or train on user questions. Label-token probabilities are conditional on the
provided candidates, not calibrated truth probabilities.
"""
import copy
import hashlib
import json
import math
import time
from pathlib import Path
import torch
from .encoder import choose_device, synchronize
from eval.adaptive_think import _make_answer_stopping_criteria
from eval.prefix_kv import MIN_PREFIX_TOKENS, _crop_cache_to, longest_common_prefix_len

from .modes import (
    DEFAULT_MAX_THINK_TOKENS,
    DEFAULT_MODE,
    MAX_INPUT_TOKENS,
    SUPPORTED_MODES,
    apply_dynamic_calibration,
    build_cyclic_pair_messages,
    build_think_messages,
    check_escalation,
    format_question_result,
    fuse_debiased_pair,
    load_calibrator,
)
from .prompts import SYSTEM, LABELS, messages


def _apply_chat_template(tokenizer, chat):
    try:
        return tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True
        )


def _to_id_list(encoded):
    ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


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
                         "max_input_tokens": MAX_INPUT_TOKENS, "calibration": "none"}
        self.protocol_sha256 = hashlib.sha256(json.dumps(self.protocol, sort_keys=True).encode()).hexdigest()

    def _tokenize_prompt(self, prompt):
        encoded = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        id_list = _to_id_list(encoded)
        return encoded, id_list

    def _forward_last_logits(self, inputs):
        dev_inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        logits = self.model(**dev_inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float().cpu()
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite instruction model output")
        return logits

    def _run_shared_prefix_forwards(self, tokenized_prompts):
        """Run shared-prefix KV reuse when supported, safely falling back for mocks."""
        token_lists = [ids for _, ids in tokenized_prompts]
        raw_lcp = longest_common_prefix_len(token_lists)
        min_len = min(len(ids) for ids in token_lists)
        prefix_len = min(raw_lcp, max(0, min_len - 1))

        if len(tokenized_prompts) >= 2 and prefix_len >= MIN_PREFIX_TOKENS:
            try:
                from transformers import DynamicCache
            except ImportError:
                DynamicCache = None

            if DynamicCache is not None:
                prefix_ids = token_lists[0][:prefix_len]
                prefix_t = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
                prefix_mask = torch.ones_like(prefix_t)
                prefix_out = self.model(
                    input_ids=prefix_t,
                    attention_mask=prefix_mask,
                    past_key_values=DynamicCache(),
                    use_cache=True,
                    logits_to_keep=1,
                )
                prefix_cache = getattr(prefix_out, "past_key_values", None)
                if prefix_cache is not None:
                    can_crop = hasattr(prefix_cache, "crop")
                    logits_list = []
                    for _, ids in tokenized_prompts:
                        suffix_ids = ids[prefix_len:]
                        suffix_t = torch.tensor([suffix_ids], dtype=torch.long, device=self.device)
                        full_mask = torch.ones((1, len(ids)), dtype=torch.long, device=self.device)
                        working_cache = prefix_cache if can_crop else copy.deepcopy(prefix_cache)
                        try:
                            out = self.model(
                                input_ids=suffix_t,
                                attention_mask=full_mask,
                                past_key_values=working_cache,
                                use_cache=True,
                                logits_to_keep=1,
                            )
                            logits = out.logits[0, -1].float().cpu()
                        finally:
                            if can_crop:
                                _crop_cache_to(prefix_cache, prefix_len)
                        if not torch.isfinite(logits).all():
                            raise ValueError("Non-finite instruction model output")
                        logits_list.append(logits)
                    return logits_list, prefix_len

        logits_list = [self._forward_last_logits(inputs) for inputs, _ in tokenized_prompts]
        return logits_list, 0

    def _extract_label_scores(self, logits, n_opts):
        z = logits[self.label_ids[:n_opts]]
        mass = float(torch.exp(torch.logsumexp(z, 0) - torch.logsumexp(logits, 0)))
        return [float(v) for v in z.tolist()], mass

    def _run_adaptive_think(self, state, question, ordered_a, max_tokens):
        think_chat = build_think_messages(state, question, ordered_a)
        think_prompt = _apply_chat_template(self.tokenizer, think_chat)
        think_inputs, think_ids = self._tokenize_prompt(think_prompt)
        think_len = len(think_ids)
        allowed_think = min(DEFAULT_MAX_THINK_TOKENS, max_tokens - think_len - 4)
        if allowed_think <= 0 or not hasattr(self.model, "generate"):
            return None, 0

        dev_inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in think_inputs.items()}
        stopping = _make_answer_stopping_criteria(self.tokenizer, think_len)
        gen_kwargs = {
            "max_new_tokens": allowed_think,
            "do_sample": False,
            "stopping_criteria": stopping,
        }
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self.tokenizer, "eos_token_id", None)
        if pad_id is not None:
            gen_kwargs["pad_token_id"] = pad_id

        out_ids = self.model.generate(**dev_inputs, **gen_kwargs)
        first_seq = out_ids[0].tolist() if hasattr(out_ids[0], "tolist") else list(out_ids[0])
        new_ids = first_seq[think_len:]
        thinking_tokens = len(new_ids)
        gen_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

        if "Answer:" in gen_text:
            prefix_text = gen_text.split("Answer:", 1)[0].rstrip()
            thought_suffix = (prefix_text + "\nAnswer: ") if prefix_text else "Answer: "
        else:
            thought_suffix = gen_text.rstrip() + "\nAnswer: "

        final_prompt = think_prompt + thought_suffix
        final_inputs, final_ids = self._tokenize_prompt(final_prompt)
        if len(final_ids) > max_tokens:
            final_prompt = think_prompt + "Answer: "
            final_inputs, final_ids = self._tokenize_prompt(final_prompt)
            if len(final_ids) > max_tokens:
                return None, 0

        s2_logits = self._forward_last_logits(final_inputs)
        z_s2, mass_s2 = self._extract_label_scores(s2_logits, len(ordered_a))
        m_max = max(z_s2)
        exps = [math.exp(v - m_max) for v in z_s2]
        total = sum(exps) or 1.0
        ps = [e / total for e in exps]
        probs = {o.id: p for o, p in zip(ordered_a, ps)}
        raw_logits = {o.id: v for o, v in zip(ordered_a, z_s2)}
        s2_pred = {
            "choice": ordered_a[max(range(len(z_s2)), key=lambda i: z_s2[i])].id,
            "probabilities": probs,
            "raw_logits": raw_logits,
            "candidate_token_mass": mass_s2,
            "input_tokens": len(final_ids),
        }
        return s2_pred, thinking_tokens

    @torch.no_grad()
    def decide(self, request):
        mode = getattr(request, "mode", DEFAULT_MODE) or DEFAULT_MODE
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode: {mode!r}")

        synchronize(self.device)
        start = time.perf_counter()
        max_tokens = self.protocol.get("max_input_tokens", MAX_INPUT_TOKENS)

        if mode == "base":
            results = []
            timings = []
            for q in request.questions:
                question_start = time.perf_counter()
                chat, ordered = messages(request.state, q)
                prompt = _apply_chat_template(self.tokenizer, chat)
                inputs = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
                if inputs.input_ids.shape[1] > max_tokens:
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
                r = {"id": q.id, "type": q.type, "mode": "base",
                     "choice": ordered[z.argmax().item()].id,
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
                    "mode": "base", "supported_modes": list(SUPPORTED_MODES),
                    "timings": timings, "implementation": "torch-single-transfer-v1",
                    "scope": "Frozen general instruction baseline; no project training; not shared-state"}

        # kv-debias+dyncal or adaptive-think+dyncal: build and validate all 2*N prompts first
        calibrator, _, priors = load_calibrator(mode)
        pair_meta = []
        tokenized_prompts = []
        for q in request.questions:
            (chat_a, ordered_a), (chat_b, ordered_b) = build_cyclic_pair_messages(request.state, q)
            prompt_a = _apply_chat_template(self.tokenizer, chat_a)
            prompt_b = _apply_chat_template(self.tokenizer, chat_b)
            enc_a, ids_a = self._tokenize_prompt(prompt_a)
            enc_b, ids_b = self._tokenize_prompt(prompt_b)
            if len(ids_a) > max_tokens or len(ids_b) > max_tokens:
                raise ValueError("Instruction baseline input exceeds 4096 tokens; no truncation applied")
            pair_meta.append((q, ordered_a, ordered_b, len(ids_a), len(ids_b)))
            tokenized_prompts.append((enc_a, ids_a))
            tokenized_prompts.append((enc_b, ids_b))

        all_logits, shared_prefix_tokens = self._run_shared_prefix_forwards(tokenized_prompts)

        results = []
        timings = []
        for idx, (q, ordered_a, ordered_b, len_a, len_b) in enumerate(pair_meta):
            q_start = time.perf_counter()
            logits_a = all_logits[2 * idx]
            logits_b = all_logits[2 * idx + 1]
            z_a, mass_a = self._extract_label_scores(logits_a, len(ordered_a))
            z_b, mass_b = self._extract_label_scores(logits_b, len(ordered_b))

            fused = fuse_debiased_pair(
                z_a, ordered_a, z_b, ordered_b,
                priors=priors,
                cand_mass_a=mass_a,
                cand_mass_b=mass_b,
                input_tokens=max(len_a, len_b),
            )

            extra = None
            if mode == "adaptive-think+dyncal":
                escalated, uncertainty = check_escalation(fused)
                thinking_tokens = 0
                if escalated:
                    s2_pred, thinking_tokens = self._run_adaptive_think(
                        request.state, q, ordered_a, max_tokens
                    )
                    if s2_pred is not None:
                        s2_pred["perm_tv_distance"] = fused["perm_tv_distance"]
                        fused = s2_pred
                    else:
                        escalated = False
                extra = {
                    "escalated": escalated,
                    "uncertainty_score": uncertainty,
                    "thinking_tokens": thinking_tokens,
                }

            calibrated = apply_dynamic_calibration(fused, calibrator)
            results.append(format_question_result(q, calibrated, mode, extra=extra))
            timings.append({"id": q.id, "readout_ms": (time.perf_counter() - q_start) * 1000})

        synchronize(self.device)
        return {
            "results": results,
            "elapsed_ms": (time.perf_counter() - start) * 1000,
            "device": str(self.device),
            "model_revision": self.assets["model_revision"],
            "protocol_sha256": self.protocol_sha256,
            "status": "instruction_baseline",
            "mode": mode,
            "supported_modes": list(SUPPORTED_MODES),
            "shared_prefix_tokens": shared_prefix_tokens,
            "timings": timings,
            "implementation": "torch-single-transfer-v1",
            "scope": "Frozen general instruction baseline; no project training; not shared-state",
        }
