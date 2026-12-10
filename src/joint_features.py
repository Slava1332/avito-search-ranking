"""Attach BGE and lexical features and merge ranking scores."""


import numpy as np
from data_cache import Split
from ranking_inputs import load_data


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
