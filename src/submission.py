"""Write the sample-aligned CSV and verify the official packed answer."""

import base64
import hashlib
import json
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from features import KEYS


KEY_COLUMNS = ["search_id", "item_id"]
SUBMISSION_COLUMNS = [*KEY_COLUMNS, "score"]
KEY_DTYPES = dict.fromkeys(KEY_COLUMNS, "string")
PACKED_HEADER = "BOOTCAMP-TOP10-1"
CUTOFF = 10

def _read_keys(path):
    return pd.read_csv(path, usecols=KEY_COLUMNS, dtype=KEY_DTYPES, keep_default_na=False)

def _check_keys(frame):
    if frame.empty:
        raise ValueError("Candidate pairs must be nonempty")
    for column in KEY_COLUMNS:
        ids = frame[column]
        if pd.api.types.infer_dtype(ids, skipna=True) != "string":
            raise ValueError(f"{column} must contain string IDs")
        if ids.isna().any() or ids.eq("").any():
            raise ValueError(f"{column} must contain nonempty IDs")
    if frame.duplicated(KEY_COLUMNS).any():
        raise ValueError("Duplicate search_id,item_id pair")

def _check_scores(scores, row_count):
    scores = np.asarray(scores)
    if scores.shape != (row_count,) or np.iscomplexobj(scores):
        raise ValueError("Expected one real score per candidate pair")
    numeric = scores.astype(np.float64, copy=False)
    if not np.isfinite(numeric).all():
        raise ValueError("Every score must be finite")
    return numeric

def _align_predictions(keys, predictions):
    _check_keys(keys)
    _check_keys(predictions)
    if len(keys) != len(predictions):
        raise ValueError("Prediction count differs from the candidate count")
    aligned = keys[KEY_COLUMNS].merge(predictions, on=KEY_COLUMNS, how="left", sort=False)
    if aligned["score"].isna().any():
        raise ValueError("Prediction pairs differ from the candidate pairs")
    return aligned

def write_submission(test_df, scores, template_path, submission_path):
    """Write one score per template pair from scores in the input test row order."""
    numeric_scores = _check_scores(scores, len(test_df))
    predictions = test_df[KEY_COLUMNS].assign(score=numeric_scores)
    aligned = _align_predictions(_read_keys(template_path), predictions)
    path = Path(submission_path)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        temporary = Path(staging) / path.name
        aligned.to_csv(temporary, columns=SUBMISSION_COLUMNS, index=False, lineterminator="\n")
        temporary.replace(path)
    return len(aligned)

def verify_packed_submission(submission_path, candidates_path, packed_path):
    """Decode the packed text and check that every choice matches the ranked CSV."""
    candidates = _read_keys(candidates_path)
    predictions = pd.read_csv(
        submission_path, dtype=KEY_DTYPES, keep_default_na=False, float_precision="round_trip"
    )
    if list(predictions.columns) != SUBMISSION_COLUMNS:
        raise ValueError("Expected the CSV header search_id,item_id,score")
    predictions["score"] = _check_scores(predictions["score"], len(predictions))
    lexical = _align_predictions(candidates, predictions).sort_values(KEY_COLUMNS)
    groups = lexical.groupby("search_id", sort=False)
    group_sizes = groups.size().to_numpy()
    lexical["item_position"] = groups.cumcount()

    digest = hashlib.sha256()
    for search_id, item_id in lexical[KEY_COLUMNS].itertuples(index=False, name=None):
        digest.update(f"{len(search_id)}:{search_id}{len(item_id)}:{item_id}".encode("utf-8"))
    fingerprint = digest.hexdigest()

    packed = Path(packed_path)
    lines = packed.read_text(encoding="ascii").splitlines()
    if len(lines) != 3 or lines[0] != PACKED_HEADER or lines[1] != fingerprint:
        raise ValueError("Packed header or candidate fingerprint does not match")

    largest = group_sizes.max()
    index_dtype = np.dtype("u1" if largest <= 256 else "<u2" if largest <= 65536 else "<u4")
    top_count = int(np.minimum(group_sizes, CUTOFF).sum())
    expected_bytes = top_count * index_dtype.itemsize
    decoder = zlib.decompressobj()
    encoded = base64.b64decode(lines[2], validate=True)
    raw = decoder.decompress(encoded, expected_bytes + 1)
    if len(raw) != expected_bytes or not decoder.eof or decoder.unused_data:
        raise ValueError("Packed data length or compressed stream is invalid")
    positions = np.frombuffer(raw, dtype=index_dtype)

    ranked = lexical.sort_values(["search_id", "score", "item_id"], ascending=[True, False, True])
    top = ranked.groupby("search_id", sort=False).cumcount() < CUTOFF
    if not np.array_equal(positions, ranked.loc[top, "item_position"].to_numpy()):
        raise ValueError("Packed positions differ from the ranked CSV top 10")

    return {
        "pairs": len(lexical),
        "searches": len(group_sizes),
        "packed_positions": top_count,
        "packed_bytes": packed.stat().st_size,
    }

def pack_and_verify(submission_path, candidates_path, output_path, packer_path=None):
    """Run the supplied packer and publish the packed file after verification."""
    candidates = Path(candidates_path)
    output = Path(output_path)
    packer = Path(packer_path) if packer_path is not None else candidates.with_name("pack_submission.py")

    with tempfile.TemporaryDirectory(dir=output.parent) as staging:
        temporary = Path(staging) / output.name
        subprocess.run(
            [
                sys.executable, str(packer), str(submission_path),
                "--candidates", str(candidates), "--output", str(temporary),
            ],
            check=True,
        )
        result = verify_packed_submission(submission_path, candidates, temporary)
        temporary.replace(output)
    return result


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
