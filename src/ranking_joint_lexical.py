"""Prepare slate-relative exact-match features for the joint ranker."""


from collections import Counter
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from ranking_lexical_idf import tokens
from ranking_shortlist import checked_batches


FEATURE_NAMES = [
    "joint_lex_supported_residual",
    "joint_lex_weighted_coverage",
    "joint_lex_supported_coverage",
    "joint_lex_exact_coverage",
    "joint_lex_query_support",
    "joint_lex_rarest_match_idf",
]


def lexical_features(frame, sizes):
    """Use slate document frequencies with the scorer's exact token normalization."""
    queries = frame["query"].fillna("").to_numpy()
    titles = frame["title"].fillna("").to_numpy()
    boundaries = np.r_[0, np.cumsum(sizes, dtype=np.int64)]
    features = np.zeros((len(frame), len(FEATURE_NAMES)), dtype=np.float32)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        query = tokens(queries[start])
        if not query:
            continue
        matches = [query & tokens(title) for title in titles[start:stop]]
        document_frequency = Counter(term for match in matches for term in match)
        if not document_frequency:
            continue

        slate_size = stop - start
        idf = {term: log((slate_size + 1.0) / (document_frequency[term] + 0.5))
               for term in sorted(document_frequency)}
        supported_weight = sum(idf.values())
        supported_count = len(idf)
        query_count = len(query)
        full_weight = supported_weight + (query_count - supported_count) * log((slate_size + 1.0) / 0.5)
        support = supported_count / query_count
        for index, match in enumerate(matches, start):
            weights = [idf[term] for term in sorted(match)]
            matched_weight = sum(weights)
            supported_coverage = matched_weight / supported_weight
            features[index] = (
                supported_coverage - len(match) / supported_count,
                matched_weight / full_weight,
                supported_coverage,
                len(match) / query_count,
                support,
                max(weights, default=0.0),
            )
    return features


def prepare(source, base_cache, output):
    is_train = source.name == "train.csv.gz"
    part = "train" if is_train else "test"
    layouts = sorted(base_cache.glob(f"{part}_[0-9][0-9][0-9].npz"))
    if not layouts:
        raise ValueError(f"No prepared {part} batches in {base_cache}")

    feature_batches, size_batches, day_batches = [], [], []
    total_rows = 0
    for layout, (frame, starts, sizes) in zip(layouts, checked_batches(source), strict=True):
        day = frame["day"].to_numpy()[starts]
        target = np.empty(0, dtype=np.int8)
        if is_train:
            target = frame["target"].to_numpy()
            active = np.maximum.reduceat(target, starts) > 0
            keep = np.repeat(active, sizes)
            frame = frame.loc[keep]
            day, sizes, target = day[active], sizes[active], target[keep]

        with np.load(layout, allow_pickle=False) as cached:
            pctr_column = cached["names"].tolist().index("pctr")
            matches_layout = (
                np.array_equal(sizes, cached["sizes"])
                and np.array_equal(day, cached["day"])
                and np.array_equal(target, cached["y"])
                and np.array_equal(frame["pctr"].to_numpy(), cached["x"][:, pctr_column], equal_nan=True)
            )
        if not matches_layout:
            raise ValueError(f"Candidate layout differs from {layout}")

        feature_batches.append(lexical_features(frame, sizes))
        size_batches.append(sizes)
        day_batches.append(day)
        total_rows += len(frame)
        if len(feature_batches) % 4 == 0:
            print(f"{part}: {len(feature_batches)} batches, {total_rows:,} rows prepared", flush=True)

    features = np.concatenate(feature_batches)
    sizes = np.concatenate(size_batches)
    day = np.concatenate(day_batches)
    if features.shape != (int(sizes.sum()), len(FEATURE_NAMES)) or not np.isfinite(features).all():
        raise ValueError(f"Invalid {part} lexical feature matrix")
    path = output / f"joint_lexical_{part}.npz"
    with TemporaryDirectory(dir=output) as staging:
        temporary = Path(staging) / path.name
        np.savez(temporary, x=features, names=FEATURE_NAMES, sizes=sizes, day=day)
        temporary.replace(path)
    print(f"{path}: {total_rows:,} rows, {len(sizes):,} searches", flush=True)
