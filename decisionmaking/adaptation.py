"""Differentiable shared-State forward: same encoder, separate state/candidates.

Deliberately no persistent feature cache: both sides must see current adapters.
"""
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from .schema import candidate_text
from .adapters import inject_lora


class AdaptableDecisionModel(nn.Module):
    def __init__(self, backbone, tokenizer, head, adapter=None, checkpointing=True):
        super().__init__()
        self.backbone, self.tokenizer, self.head = backbone, tokenizer, head
        self.backbone.requires_grad_(False)
        self.adapter = adapter
        if adapter:
            inject_lora(self.backbone, **adapter)
            if checkpointing:
                self.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})

    def encode(self, texts, limit):
        inputs = self.tokenizer(texts, padding=True, truncation=False, return_tensors='pt')
        mask = inputs['attention_mask'].bool()
        if int(mask.sum(-1).max()) > limit:
            raise ValueError(f'Input exceeds {limit} tokens; no silent truncation')
        device = next(self.head.parameters()).device
        inputs = {k:v.to(device) for k,v in inputs.items()}
        # Even the frozen control is computed live, with identical batching/precision.
        with torch.set_grad_enabled(self.training and self.adapter is not None):
            hidden = self.backbone(**inputs, use_cache=False).last_hidden_state
        return hidden, mask.to(device)

    def forward(self, rows):
        states, mask = self.encode([r.state for r in rows], 512)
        texts = [candidate_text(r.question,o) for r in rows for o in r.question.options]
        hidden, cmask = self.encode(texts, 96)
        pooled = hidden[torch.arange(len(texts), device=hidden.device), cmask.sum(-1)-1]
        vectors, groups, targets = [], [], []
        offset = 0
        for r in rows:
            n=len(r.target)
            vectors.append(pooled[offset:offset+n]); offset+=n
            groups.append(torch.zeros(n,dtype=torch.long,device=hidden.device))
            targets.append(hidden.new_tensor(r.target))
        gids = pad_sequence(groups,batch_first=True,padding_value=-1)
        logits = self.head(states,mask,pad_sequence(vectors,batch_first=True),gids)
        return logits.masked_fill(gids<0,-1e4), pad_sequence(targets,batch_first=True)
