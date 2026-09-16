"""Minimal LoRA on Qwen attention projections; base weights stay frozen.

No hidden-state cache is valid across adapter updates. Adapter checkpoints contain
only explicit low-rank weights and must match the pinned backbone revision.
"""
import math
import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        if rank < 1 or alpha <= 0:
            raise ValueError('Positive rank and alpha required')
        self.base = base
        self.base.requires_grad_(False)
        self.scale = alpha / rank
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.T @ self.lora_B.T) * self.scale


def inject_lora(model, rank=8, alpha=16, targets=('q_proj', 'v_proj')):
    model.requires_grad_(False)
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split('.')[-1] in targets]
    if not names:
        raise ValueError('No matching adapter targets')
    for name in names:
        parent, _, leaf = name.rpartition('.')
        module = model.get_submodule(parent) if parent else model
        setattr(module, leaf, LoRALinear(getattr(module, leaf), rank, alpha))
    return names


def adapter_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.named_parameters() if k.endswith(('.lora_A', '.lora_B'))}


def load_adapter(model, state):
    params = dict(model.named_parameters())
    expected = {k for k in params if k.endswith(('.lora_A', '.lora_B'))}
    if not expected or set(state) != expected:
        raise ValueError('Adapter keys do not match the configured backbone')
    with torch.no_grad():
        for k, v in state.items():
            if params[k].shape != v.shape or not torch.isfinite(v).all():
                raise ValueError(f'Invalid adapter tensor: {k}')
            params[k].copy_(v)
