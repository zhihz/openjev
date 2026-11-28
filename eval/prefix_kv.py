"""Shared-state prefix KV cache runner for Qwen3-4B-Instruct."""
import copy
import math
import time

from .runners import MAX_INPUT_TOKENS, Qwen3OpenJevRunner, _logsumexp_list

MIN_PREFIX_TOKENS = 16


def _crop_cache_to(cache, target_len):
    """Crop a DynamicCache (transformers 4.5x or 5.x) back to `target_len` tokens."""
    if hasattr(cache, "get_seq_length"):
        cur_len = cache.get_seq_length()
        if cur_len <= target_len:
            return
        try:
            cache.crop(-(cur_len - target_len))
            return
        except ValueError:
            cache.crop(target_len)
            return
    cache.crop(target_len)


def longest_common_prefix_len(token_id_lists):
    """Return the length of the longest common prefix across token ID sequences."""
    if not token_id_lists:
        return 0
    first = token_id_lists[0]
    prefix_len = len(first)
    for seq in token_id_lists[1:]:
        limit = min(prefix_len, len(seq))
        i = 0
        while i < limit and first[i] == seq[i]:
            i += 1
        prefix_len = i
        if prefix_len == 0:
            break
    return prefix_len


class SharedPrefixQwen3Runner(Qwen3OpenJevRunner):
    """Qwen3OpenJevRunner with shared prefix KV caching across questions or option orders."""
    name = "qwen3-4b-kv"

    @classmethod
    def from_loaded(cls, base_runner):
        """Construct a SharedPrefixQwen3Runner reusing an already-loaded Qwen3OpenJevRunner."""
        runner = cls()
        runner.torch = base_runner.torch
        runner.device = base_runner.device
        runner.tok = base_runner.tok
        runner.model = base_runner.model
        runner.label_ids = list(base_runner.label_ids)
        if hasattr(base_runner, "DynamicCache"):
            runner.DynamicCache = base_runner.DynamicCache
        return runner

    def load(self):
        super().load()
        from transformers import DynamicCache
        self.DynamicCache = DynamicCache

    def _get_dynamic_cache_cls(self):
        cls = getattr(self, "DynamicCache", None)
        if cls is None:
            from transformers import DynamicCache
            cls = DynamicCache
            self.DynamicCache = cls
        return cls

    def _sync_if_cuda(self):
        if self.device == "cuda":
            self.torch.cuda.synchronize()

    def _tokenize_item(self, item, canonical_sort):
        prompt, opts = self._prompt(item, canonical_sort)
        encoded = self.tok(prompt, add_special_tokens=False)
        input_ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded["input_ids"]
        if hasattr(input_ids, "tolist"):
            input_ids = input_ids.tolist()
        if input_ids and isinstance(input_ids[0], list):
            input_ids = input_ids[0]
        if len(input_ids) > MAX_INPUT_TOKENS:
            raise ValueError("input exceeds %d tokens" % MAX_INPUT_TOKENS)
        return list(input_ids), opts

    def _score_logits(self, logits, opts, elapsed_ms, input_tokens=None):
        z = logits[self.label_ids[:len(opts)]]
        ps = z.softmax(-1).tolist()
        probs = {o["id"]: p for o, p in zip(opts, ps)}
        z_list = [float(v) for v in z.tolist()]
        raw_logits = {o["id"]: v for o, v in zip(opts, z_list)}
        cand_mass = math.exp(_logsumexp_list(z_list) - _logsumexp_list([float(v) for v in logits.tolist()]))
        out = {
            "choice": opts[int(z.argmax())]["id"],
            "probabilities": probs,
            "elapsed_ms": elapsed_ms,
            "raw_logits": raw_logits,
            "candidate_token_mass": cand_mass,
        }
        if input_tokens is not None:
            out["input_tokens"] = int(input_tokens)
        return out

    def _predict_uncached_ids(self, input_ids, opts):
        torch = self.torch
        ids_t = torch.tensor([input_ids], dtype=torch.long, device=self.device)
        mask_t = torch.ones_like(ids_t)
        self._sync_if_cuda()
        start = time.perf_counter()
        with torch.no_grad():
            logits = self.model(
                input_ids=ids_t,
                attention_mask=mask_t,
                use_cache=False,
                logits_to_keep=1,
            ).logits[0, -1].float().cpu()
        self._sync_if_cuda()
        elapsed = (time.perf_counter() - start) * 1000
        return self._score_logits(logits, opts, elapsed, input_tokens=len(input_ids))

    def _run_shared_prefix(self, tokenized_items):
        """Run prefix prefill once and evaluate each item's suffix without KV leakage.

        tokenized_items: list of (input_ids, opts) tuples.
        Returns (predictions, prefix_len).
        """
        if not tokenized_items:
            return [], 0
        all_ids = [ids for ids, _ in tokenized_items]
        raw_lcp = longest_common_prefix_len(all_ids)
        min_len = min(len(ids) for ids in all_ids)
        # Ensure every suffix has at least 1 token so the model produces next-token logits.
        prefix_len = min(raw_lcp, max(0, min_len - 1))

        if len(tokenized_items) < 2 or prefix_len < MIN_PREFIX_TOKENS:
            preds = [self._predict_uncached_ids(ids, opts) for ids, opts in tokenized_items]
            return preds, prefix_len

        torch = self.torch
        cache_cls = self._get_dynamic_cache_cls()
        prefix_ids = all_ids[0][:prefix_len]
        prefix_t = torch.tensor([prefix_ids], dtype=torch.long, device=self.device)
        prefix_mask = torch.ones_like(prefix_t)

        self._sync_if_cuda()
        t0 = time.perf_counter()
        with torch.no_grad():
            prefix_out = self.model(
                input_ids=prefix_t,
                attention_mask=prefix_mask,
                past_key_values=cache_cls(),
                use_cache=True,
                logits_to_keep=1,
            )
        self._sync_if_cuda()
        prefix_ms = (time.perf_counter() - t0) * 1000
        prefix_cache = prefix_out.past_key_values

        can_crop = hasattr(prefix_cache, "crop")
        preds = []
        for idx, (ids, opts) in enumerate(tokenized_items):
            suffix_ids = ids[prefix_len:]
            suffix_t = torch.tensor([suffix_ids], dtype=torch.long, device=self.device)
            full_mask = torch.ones((1, len(ids)), dtype=torch.long, device=self.device)
            working_cache = prefix_cache if can_crop else copy.deepcopy(prefix_cache)

            self._sync_if_cuda()
            ts = time.perf_counter()
            try:
                with torch.no_grad():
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
            self._sync_if_cuda()
            suffix_ms = (time.perf_counter() - ts) * 1000
            elapsed = (prefix_ms + suffix_ms) if idx == 0 else suffix_ms
            preds.append(self._score_logits(logits, opts, elapsed, input_tokens=len(ids)))
        return preds, prefix_len

    def predict_multi(self, state, questions, canonical_sort=True):
        """Evaluate multiple questions sharing `state` with one prefix prefill."""
        if not questions:
            return {"elapsed_ms": 0.0, "predictions": [], "prefix_len": 0}
        tokenized = [self._tokenize_item(dict(q, state=state), canonical_sort) for q in questions]
        start = time.perf_counter()
        preds, prefix_len = self._run_shared_prefix(tokenized)
        total_ms = (time.perf_counter() - start) * 1000
        return {"elapsed_ms": total_ms, "predictions": preds, "prefix_len": prefix_len}

    def predict_pair_shared_prefix(self, item_a, item_b, canonical_sort=False):
        """Evaluate two option-order permutations sharing the [System + Context + Question] prefix."""
        tok_a = self._tokenize_item(item_a, canonical_sort)
        tok_b = self._tokenize_item(item_b, canonical_sort)
        preds, _ = self._run_shared_prefix([tok_a, tok_b])
        return preds[0], preds[1]
