"""Compute the competition metric and count contact hits."""

import numpy as np


class NDCGAt10:
    """Evaluate aligned arrays, breaking score ties by lexical item ID.

    Pass presorted=True only when rows are already ordered by search ID and
    then item ID, both in lexical order. Keep identifiers as strings to retain
    leading zeros.
    """

    def __init__(self, search_ids, item_ids, targets, *, presorted=False):
        search_ids = np.asarray(search_ids)
        item_ids = np.asarray(item_ids)
        targets = np.asarray(targets)
        if (
            targets.ndim != 1
            or search_ids.shape != targets.shape
            or item_ids.shape != targets.shape
        ):
            raise ValueError("Search IDs, item IDs and targets must be aligned vectors")
        if not np.isin(targets, (0, 1, 3)).all():
            raise ValueError("Targets must be 0, 1 or 3")

        self._row_count = targets.size
        self.search_count = 0
        if not targets.size:
            return

        if presorted:
            row_order = np.arange(targets.size)
        else:
            lexical_keys = (item_ids.astype(str, copy=False), search_ids.astype(str, copy=False))
            row_order = np.lexsort(lexical_keys)
        sorted_search_ids = search_ids[row_order]
        sorted_targets = targets[row_order]
        starts = np.r_[0, np.flatnonzero(sorted_search_ids[1:] != sorted_search_ids[:-1]) + 1]
        group_sizes = np.diff(starts, append=targets.size)
        contacts = np.add.reduceat(sorted_targets == 3, starts)
        opens = np.add.reduceat(sorted_targets == 1, starts)

        discounts = 1.0 / np.log2(np.arange(2, 12))
        cumulative_discounts = np.r_[0.0, np.cumsum(discounts)]
        contact_limit = np.minimum(contacts, 10)
        action_limit = np.minimum(contacts + opens, 10)
        ideal = 2.0 * cumulative_discounts[contact_limit] + cumulative_discounts[action_limit]
        has_action = ideal > 0.0
        self.search_count = int(has_action.sum())
        if not self.search_count:
            return

        active = np.repeat(has_action, group_sizes)
        self._active_rows = row_order[active]
        self._targets = sorted_targets[active].astype(np.uint8)
        active_sizes = group_sizes[has_action]
        self._groups = np.repeat(np.arange(self.search_count, dtype=np.int32), active_sizes)
        active_starts = np.cumsum(active_sizes) - active_sizes
        ranks = np.arange(10)
        valid_ranks = ranks < active_sizes[:, None]
        self._top_positions = (active_starts[:, None] + ranks)[valid_ranks]
        self._weights = (discounts / ideal[has_action, None])[valid_ranks]

    def __call__(self, scores):
        """Return the mean NDCG, or NaN when every search has zero gain."""
        scores = np.asarray(scores, dtype=np.float64)
        if scores.shape != (self._row_count,) or not np.isfinite(scores).all():
            raise ValueError("Scores must be a finite vector aligned with the metric input")
        if not self.search_count:
            return float("nan")

        # lexsort is stable, so ties retain the precomputed lexical item order.
        rank_order = np.lexsort((-scores[self._active_rows], self._groups))
        top_targets = self._targets[rank_order[self._top_positions]]
        return float(np.sum(top_targets * self._weights) / self.search_count)

def evaluator(split):
    row_groups = np.repeat(np.arange(len(split.sizes)), split.sizes)
    return NDCGAt10(row_groups, np.arange(len(row_groups)), split.y, presorted=True)


def contact_evaluator(split):
    starts = np.cumsum(split.sizes, dtype=np.int64) - split.sizes
    contains_contact = np.maximum.reduceat(split.y, starts) == 3
    row_mask = np.repeat(contains_contact, split.sizes)
    contact = split.subset(contains_contact)
    if not len(contact.sizes):
        return 0, lambda _: (None, None)
    metric = evaluator(contact)
    groups = np.repeat(np.arange(len(contact.sizes)), contact.sizes)
    starts = np.cumsum(contact.sizes, dtype=np.int64) - contact.sizes
    top = np.arange(len(contact.y)) - np.repeat(starts, contact.sizes) < 10

    def evaluate(scores):
        scores = scores[row_mask]
        # The prepared rows within each search are in lexical item order.
        ranked = np.lexsort((-scores, groups))
        hits = np.logical_or.reduceat((contact.y[ranked] == 3) & top, starts)
        return metric(scores), float(np.mean(hits))

    return len(contact.sizes), evaluate


def contacts_in_top10(split, scores):
    groups = np.repeat(np.arange(len(split.sizes)), split.sizes)
    starts = np.cumsum(split.sizes, dtype=np.int64) - split.sizes
    ranks = np.arange(len(scores)) - starts[groups]
    order = np.lexsort((-scores, groups))
    return int(np.count_nonzero((split.y[order] == 3) & (ranks < 10)))
