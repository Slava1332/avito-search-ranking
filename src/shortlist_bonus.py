"""Normalize the BGE scores of shortlisted candidates."""


import numpy as np


def cross_residual(raw_scores, mapped, sizes, *, row_order=False):
    rows, pair_ids = mapped
    if row_order:
        if len(raw_scores) != len(rows):
            raise ValueError("The cross scores do not align with mapped rows")
        raw = np.asarray(raw_scores, dtype=np.float64)
    else:
        if pair_ids.size and pair_ids.max() >= len(raw_scores):
            raise ValueError("The cross scores do not cover every mapped text pair")
        raw = np.asarray(raw_scores[pair_ids], dtype=np.float64)
    residual = np.zeros(int(sizes.sum()), dtype=np.float64)
    if not len(rows):
        return residual

    groups = np.searchsorted(np.cumsum(sizes, dtype=np.int64), rows, side="right")
    counts = np.bincount(groups, minlength=len(sizes)).clip(min=1)
    mean = np.bincount(groups, weights=raw, minlength=len(sizes)) / counts
    centered = raw - mean[groups]
    variance = np.bincount(groups, weights=centered**2, minlength=len(sizes)) / counts
    # A pooled floor keeps very small raw differences from becoming large moves.
    scale_floor = max(0.25 * np.sqrt(np.mean(centered**2)), 1e-10)
    scaled = np.clip(centered / np.maximum(np.sqrt(variance[groups]), scale_floor), -2.0, 2.0)
    clipped_mean = np.bincount(groups, weights=scaled, minlength=len(sizes)) / counts
    residual[rows] = scaled - clipped_mean[groups]
    return residual
