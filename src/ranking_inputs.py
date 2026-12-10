"""Load prepared features and evaluate contact hits."""


import numpy as np
from data_cache import Split, read_split
from ranking_metric import evaluator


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
