"""Store BGE logits and their within-search features."""


import numpy as np
from ranking_semantic import relative_features


MODEL = "BAAI/bge-reranker-v2-m3"


REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"


MODEL_MAX_LENGTH = 128


FEATURE_NAMES = [
    "joint_bge_logit",
    "joint_bge_rank",
    "joint_bge_percentile",
    "joint_bge_gap_to_best",
    "joint_bge_centered",
    "joint_bge_zscore",
    "joint_bge_group_std",
    "joint_bge_available_share",
    "joint_bge_missing",
]


def save_features(output, part, raw, sizes, days):
    relative = relative_features(raw, sizes)
    features = np.column_stack((relative, ~np.isfinite(raw)))
    np.savez(output / f"joint_bge_{part}.npz", x=features, names=FEATURE_NAMES, sizes=sizes, day=days)
    print(f"{part}: {len(raw):,} rows, finite BGE logits for {np.isfinite(raw).mean():.4%}", flush=True)
