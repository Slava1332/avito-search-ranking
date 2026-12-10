"""Write and verify the competition submission."""


import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from make_submission import KEY_DTYPES, pack_and_verify, write_submission
from ranking_features import KEYS


BGE_WEIGHT = 0.20


def publish(args, test, scores):
    path = args.data / "test.csv.gz"
    keys = pd.read_csv(path, usecols=KEYS, dtype=KEY_DTYPES, keep_default_na=False)
    group_sizes = keys.groupby("search_id", sort=False).size().to_numpy()
    if not np.array_equal(group_sizes, test.sizes) or not pd.MultiIndex.from_frame(keys).is_monotonic_increasing:
        raise ValueError("Test row order does not agree with the feature cache")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as staging:
        csv_path = Path(staging) / "submission.csv"
        packed_path = Path(staging) / "submission-top10.txt"
        write_submission(keys, scores, args.data / "sample_submission.csv", csv_path)
        result = pack_and_verify(csv_path, path, packed_path)
        csv_path.replace(args.output / csv_path.name)
        packed_path.replace(args.output / packed_path.name)
    print(f"Verified submission: {json.dumps(result)}", flush=True)
