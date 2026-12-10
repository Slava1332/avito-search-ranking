"""Fit DeepSlate with a higher contact weight in its normalized listwise loss."""


import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from ranking_context import DISCOUNT, Features, group_batches, make_batch
from ranking_deep_slate import DeepSlateRanker, slate_loss


BOOSTS = {"contact175": 1.75, "contact300": 3.0}


EPOCHS = 6


SCHEDULE_EPOCHS = 10


SEED = 87


def contact_weighted_loss(scores, events, targets, present, boost):
    original = slate_loss(scores, events, targets, present)
    targets = targets.masked_fill(~present, 0)
    cutoff = min(10, targets.shape[1])
    ideal = targets.topk(cutoff, dim=1).values @ DISCOUNT[:cutoff]
    contact_gain = 3.0 * (targets == 3) / ideal.clamp_min(1).unsqueeze(1)
    share = F.log_softmax(scores.masked_fill(~present, -1e4), dim=1)
    extra = -(contact_gain * share).sum(dim=1).mean()
    return original + (boost - 1.0) * extra


def fit(train, threads, boost):
    torch.set_num_threads(threads)
    torch.manual_seed(SEED)
    random = np.random.default_rng(SEED)
    features = Features.fit(train)
    encoded = features.transform(train)
    targets = encoded.targets.astype(np.float32)
    model = DeepSlateRanker(features)
    average = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.985))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.018)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=SCHEDULE_EPOCHS, eta_min=0.00045)

    for epoch in range(1, EPOCHS + 1):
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
        print(f"Contact weight {boost:g}, epoch {epoch}/{EPOCHS}", flush=True)
    return average.module.eval()
