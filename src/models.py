"""Fit CatBoost and contextual neural rankers."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from catboost import CatBoostRanker, FeaturesData, Pool
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from metrics import NDCGAt10, evaluator


CATBOOST_LOSS = "YetiRank:mode=NDCG;top=10;dcg_type=Base;dcg_denominator=LogPosition;permutations=4;num_neighbors=3"
CATBOOST_METRIC = "NDCG:top=10;type=Base;denominator=LogPosition"
CATBOOST_CATEGORICAL = {"category", "location_id"}

def feature_data(split):
    names = [name for name in split.names if name != "same_location_share"
             and not name.startswith(("history_", "attr_"))]
    numeric = [name for name in names if name not in CATBOOST_CATEGORICAL]
    categorical = [name for name in names if name in CATBOOST_CATEGORICAL]
    num_data = np.ascontiguousarray(split.x[:, [split.names.index(name) for name in numeric]], dtype=np.float32)
    cat_data = None
    if categorical:
        values = split.x[:, [split.names.index(name) for name in categorical]]
        cat_data = np.where(np.isfinite(values), values, -1).astype(np.int32).astype(str).astype(object)
    return FeaturesData(
        num_feature_data=num_data, cat_feature_data=cat_data,
        num_feature_names=numeric, cat_feature_names=categorical or None,
    )

def labeled_pool(split, threads):
    groups = np.repeat(np.arange(len(split.sizes), dtype=np.int32), split.sizes)
    return Pool(feature_data(split), label=split.y, group_id=groups, thread_count=threads)

def train_catboost(train, threads, *, valid=None, rounds=None):
    training = labeled_pool(train, threads)
    validation = labeled_pool(valid, threads) if valid is not None else None
    params = {
        "loss_function": CATBOOST_LOSS, "eval_metric": CATBOOST_METRIC,
        "iterations": rounds or 144, "depth": 6, "learning_rate": 0.075,
        "l2_leaf_reg": 5, "border_count": 80, "max_ctr_complexity": 1,
        "random_seed": 31, "thread_count": threads, "allow_writing_files": False,
        "use_best_model": False, "verbose": False,
    }
    if validation is not None:
        params["od_type"] = "Iter"
        params["od_wait"] = 36
    model = CatBoostRanker(**params)
    model.fit(training, eval_set=validation)
    best_iteration = model.tree_count_
    if valid is not None:
        exact = evaluator(valid)
        period = 8
        best = -np.inf
        for step, scores in enumerate(model.staged_predict(validation, eval_period=period, thread_count=threads), 1):
            iteration = min(step * period, model.tree_count_)
            score = exact(scores)
            if score > best:
                best, best_iteration = score, iteration
        native_best = model.get_best_iteration() + 1
        if 1 <= native_best <= model.tree_count_:
            native_exact = exact(model.predict(validation, ntree_end=native_best, thread_count=threads))
            if native_exact > best:
                best_iteration = native_best
        model.shrink(ntree_end=best_iteration)
    return model, best_iteration

def predict_catboost(model, split, threads):
    candidates = Pool(feature_data(split), thread_count=threads)
    return model.predict(candidates, thread_count=threads)


CONTEXT_CATEGORICAL = ("category", "location_id")
DISCOUNT = 1 / torch.log2(torch.arange(2, 12, dtype=torch.float32))
CONTEXT_EPOCHS = 12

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
        numeric = [name for name in split.names if name not in CONTEXT_CATEGORICAL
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
        for name in CONTEXT_CATEGORICAL:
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

        categories = np.zeros((len(split.x), len(CONTEXT_CATEGORICAL)), dtype=np.int32)
        for index, (name, levels) in enumerate(zip(CONTEXT_CATEGORICAL, self.levels)):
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
        in_width = len(features.numeric) + len(features.missing) + 6 * len(CONTEXT_CATEGORICAL)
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

def fit_context(train, valid=None, threads=4, epochs=CONTEXT_EPOCHS, seed=21):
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
    return fit_context(earlier, valid=valid, threads=threads, epochs=CONTEXT_EPOCHS if rounds is None else rounds)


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


CONTACT_BOOSTS = {"contact175": 1.75, "contact300": 3.0}
CONTACT_EPOCHS = 6
CONTACT_SCHEDULE_EPOCHS = 10
CONTACT_SEED = 87

def contact_weighted_loss(scores, events, targets, present, boost):
    original = slate_loss(scores, events, targets, present)
    targets = targets.masked_fill(~present, 0)
    cutoff = min(10, targets.shape[1])
    ideal = targets.topk(cutoff, dim=1).values @ DISCOUNT[:cutoff]
    contact_gain = 3.0 * (targets == 3) / ideal.clamp_min(1).unsqueeze(1)
    share = F.log_softmax(scores.masked_fill(~present, -1e4), dim=1)
    extra = -(contact_gain * share).sum(dim=1).mean()
    return original + (boost - 1.0) * extra

def fit_contact(train, threads, boost):
    torch.set_num_threads(threads)
    torch.manual_seed(CONTACT_SEED)
    random = np.random.default_rng(CONTACT_SEED)
    features = Features.fit(train)
    encoded = features.transform(train)
    targets = encoded.targets.astype(np.float32)
    model = DeepSlateRanker(features)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.985))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CONTACT_SCHEDULE_EPOCHS, eta_min=0.00045)

    for epoch in range(1, CONTACT_EPOCHS + 1):
        model.train()
        for batch in group_batches(encoded.sizes, random):
            numeric, categories, present, rows, _ = make_batch(encoded, batch)
            optimizer.zero_grad(set_to_none=True)
            scores, events = model(numeric, categories, present, predict_events=True)
            loss = contact_weighted_loss(scores, events, torch.from_numpy(targets[rows]), present, boost)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            average.update_parameters(model)
        schedule.step()
        print(f"Contact weight {boost:g}, epoch {epoch}/{CONTACT_EPOCHS}", flush=True)
    return average.module.eval()
