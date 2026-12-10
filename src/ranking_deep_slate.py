"""Contextual ranker trained on the normalized gain of complete search results."""


from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from ranking_context import DISCOUNT, Features, group_batches, make_batch, predict_encoded
from ranking_metric import evaluator


class DeepSlateRanker(nn.Module):
    def __init__(self, features, width=48):
        super().__init__()
        self.features = features
        self.prior_columns = [features.numeric.index(name) for name in ("pctr_zscore", "joint_bge_zscore")]
        self.embeddings = nn.ModuleList(nn.Embedding(len(levels) + 1, 6, padding_idx=0)
                                        for levels in features.levels)
        input_size = len(features.numeric) + len(features.missing) + 6 * len(self.embeddings)
        self.encode = nn.Sequential(nn.Linear(input_size, width), nn.LayerNorm(width), nn.SiLU(), nn.Dropout(0.09))
        self.summarize = nn.Sequential(nn.Linear(3 * width, width), nn.LayerNorm(width), nn.SiLU())
        self.compare = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Dropout(0.10))
        self.rank = nn.Linear(width, 1)
        self.events = nn.Linear(width, 3)
        nn.init.normal_(self.rank.weight, std=0.01)
        nn.init.zeros_(self.rank.bias)

    def forward(self, numeric, categories, valid, *, predict_events=False):
        embeddings = [embed(categories[..., index]) for index, embed in enumerate(self.embeddings)]
        rows = self.encode(torch.cat([numeric, *embeddings], dim=-1))
        prior = numeric[..., self.prior_columns]
        uniform = valid.to(rows.dtype) / valid.sum(dim=1, keepdim=True)
        focus = (1.35 * prior).masked_fill(~valid.unsqueeze(-1), -1e4).softmax(dim=1)
        pool_weights = torch.cat([uniform.unsqueeze(-1), focus], dim=-1)
        pools = pool_weights.transpose(1, 2) @ rows
        slate = self.summarize(pools.flatten(start_dim=1)).unsqueeze(1)
        compared = self.compare(torch.cat([rows, rows * slate, rows - slate], dim=-1)) + rows
        scores = self.rank(compared).squeeze(-1) + 0.55 * prior[..., 0] + 0.12 * prior[..., 1]
        if predict_events:
            return scores, self.events(compared)
        return scores


def slate_loss(scores, events, targets, valid):
    targets = targets.masked_fill(~valid, 0)
    cutoff = min(10, targets.shape[1])
    ideal = targets.topk(cutoff, dim=1).values @ DISCOUNT[:cutoff]
    gain = targets / ideal.clamp_min(1).unsqueeze(1)
    log_share = F.log_softmax(scores.masked_fill(~valid, -1e4), dim=1)
    listwise = -(gain * log_share).sum(dim=1).mean()

    # Train a shared representation that can distinguish contacts from opens.
    classes = (targets > 0).long() + (targets == 3).long()
    weights = (1 + 6 * (classes == 1) + 24 * (classes == 2)) * valid
    event_cost = F.cross_entropy(events.transpose(1, 2), classes, reduction="none")
    auxiliary = ((event_cost * weights).sum(dim=1) / weights.sum(dim=1)).mean()
    return listwise + 0.20 * auxiliary


def fit_deep_slate(train, valid, threads, *, epochs, seed=87):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    features = Features.fit(train)
    train_encoded = features.transform(train)
    valid_encoded = features.transform(valid) if valid is not None else None
    metric = evaluator(valid) if valid is not None else None
    model = DeepSlateRanker(features)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.985))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.00045)
    best_state, best_epoch, best_ndcg = None, 0, -np.inf

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in group_batches(train_encoded.sizes, random):
            numeric, categories, present, rows, _ = make_batch(train_encoded, batch)
            targets = torch.from_numpy(train_encoded.targets[rows].astype(np.float32))
            optimizer.zero_grad(set_to_none=True)
            scores, events = model(numeric, categories, present, predict_events=True)
            loss = slate_loss(scores, events, targets, present)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            average.update_parameters(model)
        schedule.step()

        if valid_encoded is None:
            print(f"Deep slate final epoch {epoch}/{epochs}", flush=True)
            continue
        predictions = predict_encoded(average.module, valid_encoded)
        ndcg = metric(predictions)
        print(f"Deep slate epoch {epoch}: NDCG@10 {ndcg:.8f}", flush=True)
        if ndcg > best_ndcg:
            best_ndcg, best_epoch = ndcg, epoch
            best_state = deepcopy(average.module.state_dict())

    result = average.module
    if best_state is not None:
        result.load_state_dict(best_state)
    return result.eval(), best_epoch if valid is not None else epochs
