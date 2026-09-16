from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass
class HeadConfig:
    input_dim: int = 1024
    width: int = 256
    heads: int = 4
    layers: int = 2
    ff_dim: int = 1024
    set_comparison: bool = False

    def to_dict(self):
        return asdict(self)


class ReadBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c.width)
        self.attention = nn.MultiheadAttention(c.width, c.heads, dropout=0, batch_first=True)
        self.ff = nn.Sequential(nn.LayerNorm(c.width), nn.Linear(c.width, c.ff_dim),
                                nn.GELU(), nn.Linear(c.ff_dim, c.width))

    def forward(self, q, memory, mask):
        q = q + self.attention(self.norm(q), memory, memory,
                               key_padding_mask=~mask, need_weights=False)[0]
        return q + self.ff(q)


class DecisionHead(nn.Module):
    """B states; M candidate queries each; group_ids isolate questions in V1.

    State memory is projected once per batch. No autoregressive decoding.
    Candidate slots have no positional encodings. Padding never enters softmax.
    """
    def __init__(self, config=HeadConfig()):
        super().__init__()
        self.config = config
        self.state_proj = nn.Sequential(nn.LayerNorm(config.input_dim), nn.Linear(config.input_dim, config.width))
        self.query_proj = nn.Sequential(nn.LayerNorm(config.input_dim), nn.Linear(config.input_dim, config.width))
        self.blocks = nn.ModuleList([ReadBlock(config) for _ in range(config.layers)])
        if config.set_comparison:
            self.set_block = nn.TransformerEncoderLayer(config.width, config.heads,
                config.ff_dim, dropout=0, activation="gelu", batch_first=True, norm_first=True)
        self.scorer = nn.Sequential(nn.LayerNorm(config.width), nn.Linear(config.width, config.width),
                                    nn.GELU(), nn.Linear(config.width, 1))

    def forward(self, states, state_mask, candidates, group_ids=None):
        if not state_mask.any(dim=1).all():
            raise ValueError("Each state needs at least one valid token")
        memory, q = self.state_proj(states), self.query_proj(candidates)
        for block in self.blocks:
            q = block(q, memory, state_mask)
        if self.config.set_comparison:
            if group_ids is None:
                raise ValueError("V1 requires question group IDs")
            # Ragged groups: no attention path between distinct questions or padding.
            out = torch.zeros_like(q)
            for b in range(q.shape[0]):
                for gid in group_ids[b].unique():
                    if gid < 0:
                        continue
                    idx = group_ids[b] == gid
                    out[b, idx] = self.set_block(q[b:b+1, idx])[0]
            q = out
        return self.scorer(q).squeeze(-1)


def grouped_probabilities(logits, group_ids, temperature=1.0):
    if temperature <= 0 or not torch.isfinite(torch.tensor(temperature)):
        raise ValueError("Invalid temperature")
    result = torch.zeros_like(logits)
    for b in range(logits.shape[0]):
        for gid in group_ids[b].unique():
            if gid < 0:
                continue
            idx = group_ids[b] == gid
            if not torch.isfinite(logits[b, idx]).all():
                raise ValueError("Non-finite logits")
            result[b, idx] = (logits[b, idx] / temperature).softmax(-1)
    return result
