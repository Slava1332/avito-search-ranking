"""Cached search groups and within-search score normalization."""


from dataclasses import dataclass
import numpy as np


@dataclass
class Split:
    x: np.ndarray
    y: np.ndarray
    sizes: np.ndarray
    day: np.ndarray
    names: list[str]

    def subset(self, use_groups):
        rows = np.repeat(use_groups, self.sizes)
        return Split(self.x[rows], self.y[rows], self.sizes[use_groups], self.day[use_groups], self.names)


def read_split(cache, part):
    batches = sorted(cache.glob(f"{part}_[0-9][0-9][0-9].npz"))
    if not batches:
        raise ValueError(f"No prepared {part} data in {cache}")
    arrays = {key: [] for key in ("x", "y", "sizes", "day")}
    for path in batches:
        with np.load(path) as batch:
            for key in arrays:
                arrays[key].append(batch[key])
            names = batch["names"].tolist()
    joined = {key: np.concatenate(value) for key, value in arrays.items()}
    history_path = cache / f"history_{part}.npz"
    if history_path.is_file():
        with np.load(history_path) as history:
            joined["x"] = np.column_stack((joined["x"], history["x"]))
            names.extend(history["names"].tolist())
    return Split(**joined, names=names)


def adjust_test_recency(test):
    hours = 24 * np.repeat(test.day - test.day.min(), test.sizes)
    for key in ("log_user_item_hours_since_view", "log_user_logcat_hours_since_view"):
        index = test.names.index(key)
        original = np.expm1(test.x[:, index])
        test.x[:, index] = np.log1p(np.maximum(original - hours, 0))


def scale_scores(scores, sizes):
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    means = np.add.reduceat(scores, starts) / sizes
    centered = scores - np.repeat(means, sizes)
    scale = np.sqrt(np.dot(centered, centered) / len(centered))
    return centered / max(scale, 1e-10)
