"""Export unique query/title texts and build E5 similarity features in row order."""


import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np


PARTS = ("train", "test")


TEXT_DIR = "semantic_text"


REDACTION = re.compile(r"\[скрыто\]", re.IGNORECASE)


FEATURE_NAMES = [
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
    from ranking_features import search_batches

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
            np.savez(staged, x=features, names=FEATURE_NAMES)
            staged.replace(output_dir / staged.name)
        print(f"{part}: {len(cosine):,} rows, finite E5 scores for {np.isfinite(cosine).mean():.2%}", flush=True)
