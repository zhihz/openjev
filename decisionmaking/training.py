import random

import torch
from torch.nn.utils.rnn import pad_sequence

from .schema import candidate_text


def batch_features(rows, features, device, permute=False):
    states, queries, targets, groups = [], [], [], []
    for row in rows:
        order = list(range(len(row.target)))
        if permute:
            random.shuffle(order)
        states.append(features["states"][row.state].float())
        queries.append(torch.stack([features["candidates"][candidate_text(row.question, row.question.options[j])] for j in order]).float())
        targets.append(torch.tensor([row.target[j] for j in order]))
        groups.append(torch.zeros(len(order), dtype=torch.long))
    lengths = torch.tensor([s.shape[0] for s in states])
    memory = pad_sequence(states, batch_first=True)
    mask = torch.arange(memory.shape[1])[None, :] < lengths[:, None]
    return (memory.to(device), mask.to(device), pad_sequence(queries, batch_first=True).to(device),
            pad_sequence(groups, batch_first=True, padding_value=-1).to(device),
            pad_sequence(targets, batch_first=True).to(device))


@torch.no_grad()
def collect_logits(model, rows, features, device, batch_size=32):
    model.eval()
    results = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start+batch_size]
        states, mask, q, groups, _ = batch_features(batch, features, device)
        z = model(states, mask, q, groups).cpu()
        results.extend(z[i, :len(r.target)].clone() for i, r in enumerate(batch))
    return results


def fit_temperatures(rows, logits):
    temperatures = {}
    # One scalar per task type; same scalar for both languages. No fitting on test.
    for kind in sorted({r.question.type for r in rows}):
        indices = [i for i, r in enumerate(rows) if r.question.type == kind]
        best = (float("inf"), 1.0)
        for t in torch.logspace(-1, 1, 81).tolist():
            losses = [-(torch.tensor(rows[i].target)*(logits[i]/t).log_softmax(-1)).sum().item() for i in indices]
            score = sum(losses)/len(losses)
            if score < best[0]:
                best = score, t
        temperatures[kind] = best[1]
    return temperatures
