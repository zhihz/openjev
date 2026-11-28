"""Same fixed candidate protocol, native MLX execution of local 8-bit weights."""
import hashlib
import json
import math
import time
from pathlib import Path
import mlx.core as mx
from mlx_lm import load
from eval.prefix_kv import MIN_PREFIX_TOKENS, longest_common_prefix_len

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


class MLXInstruction:
    runtime_dtype = "int8-float16"
    evaluation_backend = "instruction_mlx8"
    device = "mlx"

    def __init__(self, assets):
        self.assets = json.loads(Path(assets).read_text())
        self.model, self.tokenizer = load(self.assets['model_path'])
        self.model.eval()
        mx.set_cache_limit(256 * 1024 * 1024)
        self.label_ids = [self.tokenizer.encode(x, add_special_tokens=False) for x in LABELS]
        if any(len(x) != 1 for x in self.label_ids): raise ValueError('Labels must be single tokens')
        self.label_ids = [x[0] for x in self.label_ids]
        self.protocol = {"system": SYSTEM, "ordering": "description Unicode ascending",
                         "readout": "single next-token label softmax", "enable_thinking": False,
                         "max_input_tokens": MAX_INPUT_TOKENS, "calibration": "none"}
        self.protocol_sha256 = hashlib.sha256(json.dumps(self.protocol, sort_keys=True).encode()).hexdigest()

    def _project_hidden(self, h):
        tie = getattr(getattr(self.model, "args", None), "tie_word_embeddings", False)
        if tie:
            return self.model.model.embed_tokens.as_linear(h)[0, -1].astype(mx.float32)
        return self.model.lm_head(h)[0, -1].astype(mx.float32)

    def _forward_logits(self, tokens, cache=None):
        arr = mx.array([tokens])
        if cache is not None:
            h = self.model.model(arr, cache=cache)[:, -1:, :]
        else:
            h = self.model.model(arr)[:, -1:, :]
        logits = self._project_hidden(h)
        finite = mx.all(mx.isfinite(logits))
        mx.eval(logits, finite)
        if not finite.item():
            raise ValueError('Non-finite model output')
        return logits

    def _run_shared_prefix_forwards(self, token_lists):
        raw_lcp = longest_common_prefix_len(token_lists)
        min_len = min(len(t) for t in token_lists)
        prefix_len = min(raw_lcp, max(0, min_len - 1))

        if len(token_lists) >= 2 and prefix_len >= MIN_PREFIX_TOKENS:
            try:
                from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache
            except ImportError:
                make_prompt_cache, trim_prompt_cache = None, None

            if make_prompt_cache is not None:
                try:
                    cache = make_prompt_cache(self.model)
                    self.model.model(mx.array([token_lists[0][:prefix_len]]), cache=cache)
                    logits_list = []
                    for tokens in token_lists:
                        suffix = tokens[prefix_len:]
                        logits = self._forward_logits(suffix, cache=cache)
                        logits_list.append(logits)
                        if trim_prompt_cache is not None:
                            trim_prompt_cache(cache, len(suffix))
                    return logits_list, prefix_len
                except TypeError:
                    pass

        return [self._forward_logits(tokens) for tokens in token_lists], 0

    def _extract_label_scores(self, logits, n_opts):
        z = logits[mx.array(self.label_ids[:n_opts])]
        mass = mx.exp(mx.logsumexp(z) - mx.logsumexp(logits))
        mx.eval(z, mass)
        return [float(v) for v in z.tolist()], float(mass.item())

    def _run_adaptive_think(self, state, question, ordered_a, max_tokens):
        think_chat = build_think_messages(state, question, ordered_a)
        think_prompt = _apply_chat_template(self.tokenizer, think_chat)
        think_tokens = self.tokenizer.encode(think_prompt, add_special_tokens=False)
        allowed_think = min(DEFAULT_MAX_THINK_TOKENS, max_tokens - len(think_tokens) - 4)
        if allowed_think <= 0:
            return None, 0

        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        try:
            from mlx_lm.models.cache import make_prompt_cache
        except ImportError:
            make_prompt_cache = None

        kv_cache = None
        if make_prompt_cache is not None:
            try:
                kv_cache = make_prompt_cache(self.model)
            except Exception:
                kv_cache = None

        cur_tokens = list(think_tokens)
        new_ids = []
        gen_text = ""
        for step in range(allowed_think):
            if kv_cache is not None:
                step_tokens = cur_tokens if step == 0 else [cur_tokens[-1]]
                try:
                    next_logits = self._forward_logits(step_tokens, cache=kv_cache)
                except TypeError:
                    kv_cache = None
                    next_logits = self._forward_logits(cur_tokens)
            else:
                next_logits = self._forward_logits(cur_tokens)
            next_id_arr = mx.argmax(next_logits)
            mx.eval(next_id_arr)
            next_id = int(next_id_arr.item())
            new_ids.append(next_id)
            cur_tokens.append(next_id)
            if eos_id is not None and next_id == eos_id:
                break
            gen_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            if "Answer:" in gen_text:
                break
        if not gen_text and new_ids:
            gen_text = self.tokenizer.decode(new_ids, skip_special_tokens=True)

        thinking_tokens = len(new_ids)
        if "Answer:" in gen_text:
            prefix_text = gen_text.split("Answer:", 1)[0].rstrip()
            thought_suffix = (prefix_text + "\nAnswer: ") if prefix_text else "Answer: "
        else:
            thought_suffix = gen_text.rstrip() + "\nAnswer: "

        final_prompt = think_prompt + thought_suffix
        final_tokens = self.tokenizer.encode(final_prompt, add_special_tokens=False)
        if len(final_tokens) > max_tokens:
            final_prompt = think_prompt + "Answer: "
            final_tokens = self.tokenizer.encode(final_prompt, add_special_tokens=False)
            if len(final_tokens) > max_tokens:
                return None, 0

        s2_logits = self._forward_logits(final_tokens)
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
            "input_tokens": len(final_tokens),
        }
        return s2_pred, thinking_tokens

    def decide(self, request):
        mode = getattr(request, "mode", DEFAULT_MODE) or DEFAULT_MODE
        if mode not in SUPPORTED_MODES:
            raise ValueError(f"Unsupported mode: {mode!r}")

        start = time.perf_counter()
        max_tokens = self.protocol.get("max_input_tokens", MAX_INPUT_TOKENS)

        if mode == "base":
            results = []
            for q in request.questions:
                chat, ordered = messages(request.state, q)
                prompt = _apply_chat_template(self.tokenizer, chat)
                tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
                if len(tokens) > max_tokens: raise ValueError('Input exceeds 4096 tokens; no truncation applied')
                # Official Qwen3 forward, projecting only the final position, as in
                # the reference runtime's logits_to_keep=1. No output-answer cache.
                h = self.model.model(mx.array([tokens]))[:, -1:, :]
                logits = (self.model.model.embed_tokens.as_linear(h) if self.model.args.tie_word_embeddings
                          else self.model.lm_head(h))[0, -1].astype(mx.float32)
                z = logits[mx.array(self.label_ids[:len(ordered)])]
                ps = mx.softmax(z)
                mass = mx.exp(mx.logsumexp(z)-mx.logsumexp(logits))
                finite = mx.all(mx.isfinite(logits))
                mx.eval(ps, z, mass, finite)
                if not finite.item(): raise ValueError('Non-finite model output')
                values = ps.tolist(); raw = z.tolist()
                probs = {o.id:p for o,p in zip(ordered, values)}
                r = {'id':q.id,'type':q.type,'mode':'base','choice':ordered[max(range(len(raw)), key=raw.__getitem__)].id,
                     'probabilities':{o.id:probs[o.id] for o in q.options},
                     'raw_label_logits':{o.id:v for o,v in zip(ordered,raw)},
                     'candidate_token_mass':mass.item(),'input_tokens':len(tokens),
                     'calibration':'uncalibrated distribution conditional on supplied candidate labels'}
                if q.type=='binary':r['probability']=probs[q.positive_id]
                if q.type=='score':r['score']=sum(probs[o.id]*o.value for o in q.options)
                results.append(r)
            return {'results':results,'elapsed_ms':(time.perf_counter()-start)*1000,'device':'mlx',
                    'model_revision':self.assets['model_revision'],'artifact_sha256':self.assets['artifact_sha256'],
                    'protocol_sha256':self.protocol_sha256,'status':'instruction_baseline',
                    'mode':'base','supported_modes':list(SUPPORTED_MODES),
                    'implementation':'mlx-int8-v1','scope':'Frozen general instruction baseline; local 8-bit weights; no project training',
                    'active_memory_bytes':mx.get_active_memory(),'peak_memory_bytes':mx.get_peak_memory()}

        calibrator, _, priors = load_calibrator(mode)
        pair_meta = []
        token_lists = []
        for q in request.questions:
            (chat_a, ordered_a), (chat_b, ordered_b) = build_cyclic_pair_messages(request.state, q)
            prompt_a = _apply_chat_template(self.tokenizer, chat_a)
            prompt_b = _apply_chat_template(self.tokenizer, chat_b)
            tokens_a = self.tokenizer.encode(prompt_a, add_special_tokens=False)
            tokens_b = self.tokenizer.encode(prompt_b, add_special_tokens=False)
            if len(tokens_a) > max_tokens or len(tokens_b) > max_tokens:
                raise ValueError('Input exceeds 4096 tokens; no truncation applied')
            pair_meta.append((q, ordered_a, ordered_b, len(tokens_a), len(tokens_b)))
            token_lists.append(list(tokens_a))
            token_lists.append(list(tokens_b))

        all_logits, shared_prefix_tokens = self._run_shared_prefix_forwards(token_lists)

        results = []
        for idx, (q, ordered_a, ordered_b, len_a, len_b) in enumerate(pair_meta):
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

        return {
            'results': results,
            'elapsed_ms': (time.perf_counter() - start) * 1000,
            'device': 'mlx',
            'model_revision': self.assets['model_revision'],
            'artifact_sha256': self.assets['artifact_sha256'],
            'protocol_sha256': self.protocol_sha256,
            'status': 'instruction_baseline',
            'mode': mode,
            'supported_modes': list(SUPPORTED_MODES),
            'shared_prefix_tokens': shared_prefix_tokens,
            'implementation': 'mlx-int8-v1',
            'scope': 'Frozen general instruction baseline; local 8-bit weights; no project training',
            'active_memory_bytes': mx.get_active_memory(),
            'peak_memory_bytes': mx.get_peak_memory(),
        }
