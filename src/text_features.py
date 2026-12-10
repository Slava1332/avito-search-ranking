"""Build E5, BGE and exact-match features in candidate order."""

import json
import re
from collections import Counter
from functools import lru_cache
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from features import REDACTED, WORD_PATTERN, search_batches


PARTS = ("train", "test")
TEXT_DIR = "semantic_text"
REDACTION = re.compile(r"\[скрыто\]", re.IGNORECASE)
SEMANTIC_FEATURE_NAMES = [
    "semantic_cosine",
    "semantic_rank",
    "semantic_percentile",
    "semantic_gap_to_best",
    "semantic_centered",
    "semantic_zscore",
    "semantic_group_std",
    "semantic_available_share",
]

def normalize_text(value):
    return " ".join(REDACTION.sub(" ", value).split())

def encode_ids(values, index, output):
    ids = np.empty(len(values), dtype=np.int32)
    for row, value in enumerate(values.fillna("")):
        text = normalize_text(value)
        code = index.get(text)
        if code is None:
            code = len(index)
            index[text] = code
            output.write(text + "\n")
        ids[row] = code
    return ids

def export_part(path, staging, indices, outputs, part):
    rows = {key: [] for key in ("query", "title", "sizes")}
    previous_search = ""
    total = 0
    for frame in search_batches(path):
        searches = frame["search_id"].to_numpy()
        items = frame["item_id"].to_numpy()
        if searches[0] <= previous_search or np.any(searches[1:] < searches[:-1]):
            raise ValueError(f"Searches must be in lexical order in {path.name}")
        same = searches[1:] == searches[:-1]
        if np.any(items[1:][same] <= items[:-1][same]):
            raise ValueError(f"Items must be unique and in lexical order in {path.name}")
        previous_search = searches[-1]

        starts = np.r_[0, np.flatnonzero(~same) + 1]
        sizes = np.diff(np.r_[starts, len(frame)]).astype(np.int32)
        if part == "train":
            active = np.maximum.reduceat(frame["target"].to_numpy(), starts) > 0
            frame = frame.loc[np.repeat(active, sizes)]
            sizes = sizes[active]

        for key in ("query", "title"):
            rows[key].append(encode_ids(frame[key], indices[key], outputs[key]))
        rows["sizes"].append(sizes)
        total += len(frame)

    np.savez(staging / f"semantic_mapping_{part}.npz",
             **{key: np.concatenate(batches) for key, batches in rows.items()})
    print(f"{part}: indexed {total:,} candidate rows", flush=True)
    return total

def export_texts(data, cache):
    cache.mkdir(parents=True, exist_ok=True)
    text_dir = cache / TEXT_DIR
    text_dir.mkdir(exist_ok=True)
    indices = {key: {"": 0} for key in ("query", "title")}
    with TemporaryDirectory(prefix="semantic_export_", dir=cache) as directory:
        staging = Path(directory)
        with (staging / "queries.txt").open("w", encoding="utf-8", newline="\n") as qs, (
            staging / "titles.txt"
        ).open("w", encoding="utf-8", newline="\n") as ts:
            outputs = {"query": qs, "title": ts}
            for output in outputs.values():
                output.write("\n")
            rows = {
                part: export_part(data / f"{part}.csv.gz", staging, indices, outputs, part)
                for part in PARTS
            }
        counts = {key: len(index) for key, index in indices.items()}
        for name in ("queries.txt", "titles.txt"):
            (staging / name).replace(text_dir / name)
        for part in PARTS:
            name = f"semantic_mapping_{part}.npz"
            (staging / name).replace(cache / name)
        manifest = {"counts_including_blank": counts, "candidate_rows": rows}
        (staging / "manifest.json").write_text(json.dumps(manifest) + "\n", encoding="utf-8")
        (staging / "manifest.json").replace(text_dir / "manifest.json")
    print(f"Unique queries: {counts['query'] - 1:,}; unique titles: {counts['title'] - 1:,}", flush=True)

def cosine_scores(query_indices, title_indices, query_vectors, title_vectors, chunk_rows=16_384):
    scores = np.full(query_indices.size, np.nan, dtype=np.float32)
    rows = np.flatnonzero((query_indices > 0) & (title_indices > 0))
    for offset in range(0, rows.size, chunk_rows):
        indices = rows[offset:offset + chunk_rows]
        query = np.asarray(query_vectors[query_indices[indices]], dtype=np.float32)
        title = np.asarray(title_vectors[title_indices[indices]], dtype=np.float32)
        numerator = np.einsum("ij,ij->i", query, title)
        norm_product = np.linalg.norm(query, axis=1) * np.linalg.norm(title, axis=1)
        if not np.isfinite(numerator).all() or not np.isfinite(norm_product).all() or (norm_product <= 0).any():
            raise ValueError("A nonblank query or title has an invalid embedding")
        scores[indices] = np.clip(numerator / norm_product, -1, 1)
    return scores

def relative_features(cosine, sizes):
    starts = np.cumsum(sizes) - sizes
    groups = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    valid = np.isfinite(cosine)
    counts = np.add.reduceat(valid.astype(np.int32), starts)
    sums = np.add.reduceat(np.where(valid, cosine, 0.0), starts)
    means = sums / np.maximum(counts, 1)
    centered = cosine - means[groups]
    variances = np.add.reduceat(np.where(valid, centered**2, 0.0), starts) / np.maximum(counts, 1)
    spread = np.sqrt(variances)
    spread[counts == 0] = np.nan
    best = np.maximum.reduceat(np.where(valid, cosine, -np.inf), starts)
    best[counts == 0] = np.nan

    positions = np.arange(cosine.size)
    order = np.lexsort((-cosine, groups))
    ordered_scores = cosine[order]
    ordered_groups = groups[order]
    new_rank = np.ones(cosine.size, dtype=bool)
    new_rank[1:] = (ordered_groups[1:] != ordered_groups[:-1]) | (ordered_scores[1:] != ordered_scores[:-1])
    first_position = np.maximum.accumulate(np.where(new_rank, positions, 0))
    rank = np.empty(cosine.size, dtype=np.float32)
    rank[order] = first_position - starts[ordered_groups] + 1
    rank[~valid] = np.nan

    features = (
        cosine,
        rank,
        rank / np.maximum(counts[groups], 1),
        best[groups] - cosine,
        centered,
        centered / np.maximum(spread[groups], 1e-6),
        spread[groups],
        counts[groups] / sizes[groups],
    )
    return np.column_stack(features).astype(np.float32, copy=False)

def build_semantic_features(cache, embeddings, *, output=None, chunk_rows=16_384):
    if chunk_rows < 1:
        raise ValueError("chunk_rows must be positive")
    manifest = json.loads((cache / TEXT_DIR / "manifest.json").read_text(encoding="utf-8"))
    counts = manifest["counts_including_blank"]
    matrices = {
        key: np.load(embeddings / f"{key}_embeddings.npy", mmap_mode="r", allow_pickle=False)
        for key in ("query", "title")
    }
    for key, vectors in matrices.items():
        if vectors.ndim != 2 or vectors.shape[0] != counts[key] or vectors.dtype.kind != "f":
            raise ValueError(f"{key}_embeddings.npy must contain {counts[key]:,} rows of float vectors")
    if matrices["query"].shape[1] != matrices["title"].shape[1]:
        raise ValueError("Query and title embeddings must have the same width")

    output_dir = output if output is not None else cache
    output_dir.mkdir(parents=True, exist_ok=True)
    for part in PARTS:
        with np.load(cache / f"semantic_mapping_{part}.npz", allow_pickle=False) as mapping:
            queries, titles, sizes = (mapping[key] for key in ("query", "title", "sizes"))
        if (queries.size != titles.size or queries.size != sizes.sum() or
            queries.size != manifest["candidate_rows"][part]):
            raise ValueError(f"Cached {part} row indices disagree with the export manifest")
        cosine = cosine_scores(queries, titles, matrices["query"], matrices["title"], chunk_rows)
        features = relative_features(cosine, sizes)
        with TemporaryDirectory(prefix="semantic_features_", dir=output_dir) as directory:
            staged = Path(directory) / f"semantic_{part}.npz"
            np.savez(staged, x=features, names=SEMANTIC_FEATURE_NAMES)
            staged.replace(output_dir / staged.name)
        print(f"{part}: {len(cosine):,} rows, finite E5 scores for {np.isfinite(cosine).mean():.2%}", flush=True)


SHORTLIST_SIZE = 30

def top_rows(sizes, scores):
    groups = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    ranks = np.arange(scores.size) - np.repeat(starts, sizes)
    # Source rows within each contiguous group already have lexical item_id order.
    order = np.lexsort((-scores, groups))
    return np.sort(order[ranks < SHORTLIST_SIZE])

class UniquePairs:
    def __init__(self, output):
        self.ids = {}
        self.output = output
        self.normalize = lru_cache(maxsize=32768)(normalize_text)

    def encode(self, query, title):
        query = self.normalize(query)
        title = self.normalize(title)
        if not query or not title:
            return None
        key = (query, title)
        code = self.ids.get(key)
        if code is None:
            code = len(self.ids)
            self.ids[key] = code
            self.output.write(json.dumps(key, ensure_ascii=False, separators=(",", ":")) + "\n")
        return code

def checked_batches(path):
    previous = ""
    for frame in search_batches(path):
        searches = frame["search_id"].to_numpy()
        items = frame["item_id"].to_numpy()
        if searches[0] <= previous or np.any(searches[1:] < searches[:-1]):
            raise ValueError(f"Searches must be in lexical order in {path.name}")
        same = searches[1:] == searches[:-1]
        if np.any(items[1:][same] <= items[:-1][same]):
            raise ValueError(f"Items must be unique and in lexical order in {path.name}")
        starts = np.r_[0, np.flatnonzero(~same) + 1]
        sizes = np.diff(np.r_[starts, len(frame)]).astype(np.int32)
        previous = searches[-1]
        yield frame, starts, sizes


BGE_FEATURE_NAMES = [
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

def save_bge_features(output, part, raw, sizes, days):
    relative = relative_features(raw, sizes)
    features = np.column_stack((relative, ~np.isfinite(raw)))
    np.savez(output / f"joint_bge_{part}.npz", x=features, names=BGE_FEATURE_NAMES, sizes=sizes, day=days)
    print(f"{part}: {len(raw):,} rows, finite BGE logits for {np.isfinite(raw).mean():.4%}", flush=True)


CORRECTION_WEIGHT = 0.40

@lru_cache(maxsize=50_000)
def tokens(text):
    normalized = (text or "").lower().replace("ё", "е").replace(REDACTED, " ")
    return frozenset(WORD_PATTERN.findall(normalized))


LEXICAL_FEATURE_NAMES = [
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
    features = np.zeros((len(frame), len(LEXICAL_FEATURE_NAMES)), dtype=np.float32)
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

def prepare_lexical(source, base_cache, output):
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
    if features.shape != (int(sizes.sum()), len(LEXICAL_FEATURE_NAMES)) or not np.isfinite(features).all():
        raise ValueError(f"Invalid {part} lexical feature matrix")
    path = output / f"joint_lexical_{part}.npz"
    with TemporaryDirectory(dir=output) as staging:
        temporary = Path(staging) / path.name
        np.savez(temporary, x=features, names=LEXICAL_FEATURE_NAMES, sizes=sizes, day=day)
        temporary.replace(path)
    print(f"{path}: {total_rows:,} rows, {len(sizes):,} searches", flush=True)


BGE_WEIGHT = 0.20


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
