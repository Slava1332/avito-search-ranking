"""Contextual PyTorch ranker over the complete candidate list of each search."""


from copy import deepcopy
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ranking_metric import NDCGAt10


CATEGORICAL = ("category", "location_id")


DISCOUNT = 1 / torch.log2(torch.arange(2, 12, dtype=torch.float32))


EPOCHS = 12


@dataclass
class EncodedSplit:
    numeric: np.ndarray
    categorical: np.ndarray
    targets: np.ndarray
    sizes: np.ndarray
    starts: np.ndarray


@dataclass
class Features:
    numeric: list[str]
    mean: np.ndarray
    scale: np.ndarray
    missing: list[int]
    levels: list[np.ndarray]

    @classmethod
    def fit(cls, split):
        numeric = [name for name in split.names if name not in CATEGORICAL
                   and name != "same_location_share" and not name.startswith(("attr_", "history_"))]
        mean, scale = np.zeros(len(numeric), np.float32), np.ones(len(numeric), np.float32)
        missing = []
        for index, name in enumerate(numeric):
            raw = split.x[:, split.names.index(name)]
            finite = np.isfinite(raw)
            if not finite.all():
                missing.append(index)
            present = raw[finite]
            if len(present):
                mean[index] = np.mean(present, dtype=np.float64)
                scale[index] = max(1e-4, np.std(present, dtype=np.float64))
        levels = []
        for name in CATEGORICAL:
            values = split.x[:, split.names.index(name)]
            unique, counts = np.unique(values[np.isfinite(values)], return_counts=True)
            levels.append(unique[counts >= 25])
        return cls(numeric, mean, scale, missing, levels)

    def transform(self, split):
        numeric = np.empty((len(split.x), len(self.numeric) + len(self.missing)), np.float32)
        for index, name in enumerate(self.numeric):
            raw = split.x[:, split.names.index(name)]
            finite = np.isfinite(raw)
            value = np.where(finite, raw, self.mean[index])
            numeric[:, index] = np.clip((value - self.mean[index]) / self.scale[index], -8, 8)
        for offset, index in enumerate(self.missing, len(self.numeric)):
            numeric[:, offset] = ~np.isfinite(split.x[:, split.names.index(self.numeric[index])])

        categories = np.zeros((len(split.x), len(CATEGORICAL)), dtype=np.int32)
        for index, (name, levels) in enumerate(zip(CATEGORICAL, self.levels)):
            if len(levels):
                raw = split.x[:, split.names.index(name)]
                positions = np.searchsorted(levels, raw)
                found = raw == levels[np.minimum(positions, len(levels) - 1)]
                categories[found, index] = positions[found] + 1
        starts = np.cumsum(split.sizes, dtype=np.int64) - split.sizes
        return EncodedSplit(numeric, categories, split.y, split.sizes, starts)


class ContextRanker(nn.Module):
    def __init__(self, features, width=32):
        super().__init__()
        self.features = features
        self.pctr_column = features.numeric.index("pctr_zscore")
        self.embeddings = nn.ModuleList(
            nn.Embedding(len(levels) + 1, 6, padding_idx=0) for levels in features.levels
        )
        in_width = len(features.numeric) + len(features.missing) + 6 * len(CATEGORICAL)
        self.encoder = nn.Sequential(nn.Linear(in_width, width), nn.LayerNorm(width), nn.SiLU())
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True, dropout=0.08)
        self.attention_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 2 * width), nn.SiLU(), nn.Dropout(0.08), nn.Linear(2 * width, width),
        )
        self.head = nn.Sequential(
            nn.Linear(3 * width, width), nn.SiLU(), nn.Dropout(0.08), nn.Linear(width, 1),
        )

    def forward(self, numeric, categories, valid):
        inputs = [numeric] + [embed(categories[..., index]) for index, embed in enumerate(self.embeddings)]
        candidates = self.encoder(torch.cat(inputs, dim=-1))
        attended, _ = self.attention(candidates, candidates, candidates, key_padding_mask=~valid,
                                      need_weights=False)
        hidden = self.attention_norm(candidates + attended)
        hidden = hidden + self.feed_forward(hidden)
        counts = valid.sum(dim=1, keepdim=True).unsqueeze(-1)
        context = hidden.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1, keepdim=True) / counts
        scores = self.head(torch.cat((candidates, hidden, context.expand_as(hidden)), dim=-1)).squeeze(-1)
        return scores + 0.25 * numeric[..., self.pctr_column]


def group_batches(sizes, random=None):
    lengths = (sizes - 1) // 8
    batches = []
    for length in np.unique(lengths):
        groups = np.flatnonzero(lengths == length)
        if random is not None:
            random.shuffle(groups)
        batch_size = min(160, max(1, 5500 // (8 * (length + 1))))
        batches.extend(groups[start:start + batch_size] for start in range(0, len(groups), batch_size))
    if random is not None:
        random.shuffle(batches)
    return batches


def make_batch(encoded, groups):
    sizes = encoded.sizes[groups]
    positions = np.arange(sizes.max())
    valid = positions < sizes[:, None]
    rows = encoded.starts[groups, None] + np.where(valid, positions, 0)
    numeric = torch.from_numpy(encoded.numeric[rows])
    categories = torch.from_numpy(encoded.categorical[rows])
    return numeric, categories, torch.from_numpy(valid), rows, valid


def ranking_loss(scores, targets, valid):
    ranked_scores = scores.masked_fill(~valid, -1e9)
    targets = targets.masked_fill(~valid, 0)
    cutoff = min(10, targets.shape[1])
    ideal = targets.topk(cutoff, dim=1).values @ DISCOUNT[:cutoff]
    gain = targets / ideal.clamp_min(1).unsqueeze(1)
    list_loss = -(gain * F.log_softmax(ranked_scores, dim=1)).sum(dim=1)

    # The pair loss emphasizes swaps that change the truncated DCG at the current ranks.
    order = ranked_scores.detach().argsort(dim=1, descending=True)
    discounts = torch.zeros_like(scores)
    discounts.scatter_(1, order[:, :cutoff], DISCOUNT[:cutoff].expand_as(order[:, :cutoff]))
    gain_change = (targets.unsqueeze(-1) - targets.unsqueeze(1)).clamp_min(0)
    discount_change = (discounts.unsqueeze(-1) - discounts.unsqueeze(1)).abs()
    weight = gain_change * discount_change * (valid.unsqueeze(-1) & valid.unsqueeze(1))
    margin = scores.unsqueeze(1) - scores.unsqueeze(-1)
    pair_loss = (weight * F.softplus(margin)).sum(dim=(1, 2)) / weight.sum(dim=(1, 2)).clamp_min(1)
    return (0.8 * list_loss + 0.2 * pair_loss).mean()


@torch.inference_mode()
def predict_encoded(model, encoded):
    model.eval()
    scores = np.empty(len(encoded.numeric), np.float32)
    for groups in group_batches(encoded.sizes):
        numeric, categories, valid, rows, present = make_batch(encoded, groups)
        prediction = model(numeric, categories, valid).numpy()
        scores[rows[present]] = prediction[present]
    return scores


def predict_context(model, split, threads=4):
    torch.set_num_threads(threads)
    return predict_encoded(model, model.features.transform(split))


def fit_context(train, valid=None, threads=4, epochs=EPOCHS, seed=21):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    features = Features.fit(train)
    encoded = features.transform(train)
    model = ContextRanker(features)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.015)

    best_state, best_epoch, best_score = None, 0, -np.inf
    if valid is not None:
        valid_encoded = features.transform(valid)
        groups = np.repeat(np.arange(len(valid.sizes)), valid.sizes)
        validation_metric = NDCGAt10(groups, np.arange(len(groups)), valid.y, presorted=True)
        if validation_metric.search_count == 0:
            raise ValueError("The context ranker needs an active validation search")

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in group_batches(encoded.sizes, random):
            numeric, categories, present, rows, _ = make_batch(encoded, batch)
            targets = torch.from_numpy(encoded.targets[rows].astype(np.float32))
            optimizer.zero_grad(set_to_none=True)
            loss = ranking_loss(model(numeric, categories, present), targets, present)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        if valid is not None:
            score = validation_metric(predict_encoded(model, valid_encoded))
            print(f"Context epoch {epoch}: NDCG@10={score:.8f}", flush=True)
            if score > best_score:
                best_state, best_epoch, best_score = deepcopy(model.state_dict()), epoch, score
            if epoch - best_epoch >= 4:
                break
        else:
            print(f"Context final training epoch {epoch}/{epochs}", flush=True)

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.eval(), best_epoch if valid is not None else epochs


def train_context(earlier, threads=4, *, valid=None, rounds=None):
    return fit_context(earlier, valid=valid, threads=threads, epochs=EPOCHS if rounds is None else rounds)
