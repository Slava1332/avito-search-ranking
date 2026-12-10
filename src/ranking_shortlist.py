"""Read sorted candidates and map text pairs for reranking."""


import json
from functools import lru_cache
import numpy as np
from ranking_features import search_batches
from ranking_semantic import normalize_text


CUTOFF = 30


def read_layout(cache, part, columns):
    batches = sorted(cache.glob(f"{part}_[0-9][0-9][0-9].npz"))
    if not batches:
        raise ValueError(f"No {part} cache batches found in {cache}")
    arrays = {column: [] for column in columns}
    for path in batches:
        with np.load(path, allow_pickle=False) as batch:
            for column in columns:
                arrays[column].append(batch[column])
    return [np.concatenate(arrays[column]) for column in columns]


def top_rows(sizes, scores):
    groups = np.repeat(np.arange(len(sizes)), sizes)
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    ranks = np.arange(scores.size) - np.repeat(starts, sizes)
    # Source rows within each contiguous group already have lexical item_id order.
    order = np.lexsort((-scores, groups))
    return np.sort(order[ranks < CUTOFF])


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
