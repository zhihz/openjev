import os
from collections import OrderedDict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))


def choose_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


class QwenEncoder:
    def __init__(self, path, device="auto", cache_size=128, dtype=None):
        from transformers import AutoModel, AutoTokenizer
        self.device = choose_device(device)
        self.path = str(Path(path).resolve())
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="right")
        self.model = AutoModel.from_pretrained(path, local_files_only=True,
            dtype=dtype or (torch.float32 if self.device.type == "cpu" else torch.float16),
            attn_implementation="sdpa").to(self.device).eval()
        self.model.requires_grad_(False)
        self.dim = self.model.config.hidden_size
        self.cache_size = cache_size
        self.cache = OrderedDict()

    @torch.no_grad()
    def encode(self, texts, max_tokens=512, batch_size=8):
        """CPU float32 token states; bounded cache tied to this frozen model instance."""
        keys = [(x, max_tokens) for x in texts]
        results = {}
        for key in keys:
            if key in self.cache:
                results[key] = self.cache[key]
                self.cache.move_to_end(key)
        missing = list(dict.fromkeys(k for k in keys if k not in results))
        for start in range(0, len(missing), batch_size):
            chunk = missing[start:start+batch_size]
            encoded = self.tokenizer([k[0] for k in chunk], padding=True, truncation=False, return_tensors="pt")
            lengths = encoded["attention_mask"].sum(-1)
            if lengths.max().item() > max_tokens:
                raise ValueError(f"Input has {lengths.max().item()} tokens; maximum is {max_tokens}. Shorten the input.")
            tensors = {k: v.to(self.device) for k, v in encoded.items()}
            hidden = self.model(**tensors, use_cache=False).last_hidden_state
            if not torch.isfinite(hidden).all():
                raise ValueError("Non-finite backbone activations")
            for idx, key in enumerate(chunk):
                value = hidden[idx, :int(lengths[idx])].float().cpu().clone()
                results[key] = value
                self.cache[key] = value
                while len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
        return [results[k] for k in keys]
