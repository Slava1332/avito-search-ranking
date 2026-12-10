"""Read feature caches and normalize scores within each search."""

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


BLOCKS = {"attributes": "attr_", "semantic": "semantic_"}

def load_data(cache, part, phase):
    split = read_split(cache, part)
    blocks = ("attributes",) if phase == "local" else tuple(BLOCKS)
    matrices = [split.x]
    names = list(split.names)
    for block in blocks:
        path = cache / f"{block}_{part}.npz"
        if not path.exists():
            raise FileNotFoundError(f"Prepare the {block} features at {path} before this phase.")
        with np.load(path, allow_pickle=False) as saved:
            x = saved["x"].astype(np.float32, copy=False)
            columns = saved["names"].tolist()
        if not columns or x.shape != (len(split.x), len(columns)):
            raise ValueError(f"Rows or columns in {path} do not align with {part}")
        if any(not isinstance(name, str) or not name.startswith(BLOCKS[block]) for name in columns):
            raise ValueError(f"Unexpected feature names in {path}: {columns}")
        if len(set(columns)) != len(columns) or set(columns).intersection(names) or np.isinf(x).any():
            raise ValueError(f"Duplicate names or infinite feature values in {path}")
        matrices.append(x)
        names.extend(columns)
    return Split(np.column_stack(matrices), split.y, split.sizes, split.day, names)


def joint_columns(args, part):
    blocks = ("lexical",) if args.lexical_only else ("bge", "lexical")
    return [args.joint / f"joint_{block}_{part}.npz" for block in blocks]

def read_joint(args, part):
    split = load_data(args.cache, part, "all")
    matrices = [split.x]
    names = list(split.names)
    for path in joint_columns(args, part):
        with np.load(path, allow_pickle=False) as extra:
            values = extra["x"].astype(np.float32, copy=False)
            added_names = extra["names"].tolist()
            if (not np.array_equal(extra["sizes"], split.sizes)
                    or not np.array_equal(extra["day"], split.day)):
                raise ValueError(f"Search order differs from the base data at {path}")
        if (values.shape != (len(split.x), len(added_names)) or np.isinf(values).any()
                or len(set(names + added_names)) != len(names) + len(added_names)):
            raise ValueError(f"Unexpected feature values or names at {path}")
        matrices.append(values)
        names.extend(added_names)
    return Split(np.column_stack(matrices), split.y, split.sizes, split.day, names)

def candidate_scores(baseline, joint_scores, sizes, weight):
    starts = np.cumsum(sizes, dtype=np.int64) - sizes
    group_mean = np.add.reduceat(baseline, starts) / sizes
    centered = baseline - np.repeat(group_mean, sizes)
    scale = np.linalg.norm(centered) / np.sqrt(len(centered))
    return (1.0 - weight) * baseline + weight * scale * joint_scores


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
