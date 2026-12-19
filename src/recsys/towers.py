import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


class Towers(nn.Module):
    def __init__(self, category):
        super().__init__()
        self.register_buffer("cat", torch.as_tensor(category, dtype=torch.long))
        self.embedding = nn.Embedding(len(category), 24, padding_idx=0, sparse=True)
        self.genre = nn.Embedding(int(max(category)) + 1, 16, padding_idx=0)
        self.query = nn.Sequential(nn.Linear(80, 64), nn.ReLU(), nn.Linear(64, 32))
        self.product = nn.Sequential(nn.Linear(40, 64), nn.ReLU(), nn.Linear(64, 32))

    def features(self, ids):
        return torch.cat([self.embedding(ids), self.genre(self.cat[ids])], dim=-1)

    def users(self, ids):
        history = ids[:, 1:]
        pool = self.features(history).sum(1) / history.ne(0).sum(1, keepdim=True).clamp(
            min=1
        )
        return F.normalize(
            self.query(torch.cat([self.features(ids[:, 0]), pool], dim=1))
        )

    def items(self, ids):
        return F.normalize(self.product(self.features(ids)))


def contrastive(u, v, targets, groups):
    logits = u @ v.T / 0.08
    mask = (targets[:, None] == targets[None, :]) | (groups[:, None] == groups[None, :])
    mask.fill_diagonal_(False)
    return F.cross_entropy(
        logits.masked_fill(mask, -torch.inf), torch.arange(len(targets))
    )


def train(examples, prefix, category, current, history, seed, capture=None):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    # Index zero is padding. Restrict scoring to trained products.
    model = Towers(category)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p is not model.embedding.weight], lr=0.003
    )
    embeddings = torch.optim.SparseAdam(model.embedding.parameters(), lr=0.025)
    x = torch.as_tensor(
        np.column_stack([examples["itemid"].to_numpy(), prefix]) + 1, dtype=torch.long
    )
    y = torch.as_tensor(examples["dst"].to_numpy().astype("int64") + 1)
    group = torch.tensor(
        examples.select(["visitorid", "anchor"]).hash_rows().to_numpy().astype("int64")
    )
    losses = []
    for _ in range(3):
        total = 0.0
        for batch in torch.randperm(len(x)).split(512):
            opt.zero_grad()
            embeddings.zero_grad()
            loss = contrastive(
                model.users(x[batch]), model.items(y[batch]), y[batch], group[batch]
            )
            loss.backward()
            opt.step()
            embeddings.step()
            total += float(loss.detach()) * len(batch)
        losses.append(total / len(x))
    model.eval()
    with torch.no_grad():
        trained = torch.unique(y)
        items = np.zeros((len(category) - 1, 32), dtype=np.float32)
        items[trained.numpy() - 1] = torch.cat(
            [model.items(t) for t in trained.split(8192)]
        ).numpy()
        inputs = torch.as_tensor(
            np.column_stack([current, history]) + 1, dtype=torch.long
        )
        # Unknown embedding rows never updated by SGD must not act as features.
        learned = torch.zeros(len(category), dtype=torch.bool)
        learned[x.flatten()] = True
        learned[y] = True
        model.embedding.weight[~learned] = 0
        users = torch.cat([model.users(t) for t in inputs.split(2048)]).numpy()
    if capture is not None:
        capture.append(model)
    return items, users, losses
