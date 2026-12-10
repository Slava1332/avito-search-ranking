"""Build local ranking features from train.csv.gz and test.csv.gz."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from data import read_layout
from features import prepare_attributes, prepare_candidates
from text_features import (
    TEXT_DIR, UniquePairs, build_semantic_features, checked_batches, export_texts,
    prepare_lexical, save_bge_features,
)
from text_models import (
    BGE_MAX_LENGTH, BGE_MODEL, BGE_REVISION, E5_MODEL, MODEL_FILES,
    encode_embeddings, fingerprint, score_pairs,
)


PARTS = ("train", "test")
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
E5_MAX_LENGTH = 48
CACHE_VERSION = 1

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def write_json(path, values):
    with TemporaryDirectory(dir=path.parent) as stage:
        temporary = Path(stage) / path.name
        temporary.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

def source_hashes(data):
    hashes = {}
    for part in PARTS:
        with (data / f"{part}.csv.gz").open("rb") as source:
            hashes[part] = hashlib.file_digest(source, "sha256").hexdigest()
    return hashes

def checkpoint(work, name, settings, action):
    marker = work / f"prepare_{name}.json"
    if marker.is_file():
        saved = read_json(marker)
        files = saved["files"]
        if saved["settings"] == settings and all(
            (path := work / filename).is_file() and path.stat().st_size == size
            for filename, size in files.items()
        ):
            print(f"Reuse {name}", flush=True)
            return
    paths = action()
    files = {path.relative_to(work).as_posix(): path.stat().st_size for path in paths}
    write_json(marker, {"settings": settings, "files": files})

def build_base(data, base, joint):
    with TemporaryDirectory(dir=base.parent) as stage:
        temporary = Path(stage)
        for part in PARTS:
            source = data / f"{part}.csv.gz"
            prepare_candidates(source, temporary)
            prepare_attributes(data, temporary, part)
            prepare_lexical(source, temporary, temporary)
        paths = []
        for artifact in sorted(temporary.glob("*.npz")):
            directory = joint if artifact.name.startswith("joint_lexical_") else base
            paths.append(artifact.replace(directory / artifact.name))
    return paths

def map_bge_part(source, base, part, pairs, output):
    sizes, days, targets = read_layout(base, part, ("sizes", "day", "y"))
    row_ids = np.full(int(sizes.sum()), -1, dtype=np.int32)
    row_offset = group_offset = 0
    for frame, starts, batch_sizes in checked_batches(source):
        batch_days = frame["day"].to_numpy()[starts]
        batch_targets = np.empty(0, dtype=np.int8)
        if part == "train":
            batch_targets = frame["target"].to_numpy()
            active = np.maximum.reduceat(batch_targets, starts) > 0
            keep = np.repeat(active, batch_sizes)
            frame, batch_targets = frame.loc[keep], batch_targets[keep]
            batch_sizes, batch_days = batch_sizes[active], batch_days[active]

        row_end = row_offset + len(frame)
        group_end = group_offset + len(batch_sizes)
        if (row_end > len(row_ids)
                or not np.array_equal(sizes[group_offset:group_end], batch_sizes)
                or not np.array_equal(days[group_offset:group_end], batch_days)
                or (part == "train" and not np.array_equal(targets[row_offset:row_end], batch_targets))):
            raise ValueError(f"Candidate order differs from the cached {part} split")
        texts = zip(frame["query"].fillna(""), frame["title"].fillna(""))
        for row, (query, title) in enumerate(texts, row_offset):
            code = pairs.encode(query, title)
            if code is not None:
                row_ids[row] = code
        row_offset, group_offset = row_end, group_end

    if row_offset != len(row_ids) or group_offset != len(sizes):
        raise ValueError(f"Candidate mapping did not cover the complete {part} split")
    np.savez(output, row_ids=row_ids, sizes=sizes, day=days)
    print(f"{part}: mapped {(row_ids >= 0).sum():,}/{len(row_ids):,} BGE rows", flush=True)

def export_bge_pairs(data, base, output):
    with TemporaryDirectory(dir=output) as stage:
        temporary = Path(stage)
        with gzip.open(temporary / "pairs.jsonl.gz", "wt", compresslevel=4, encoding="utf-8", newline="\n") as stream:
            pairs = UniquePairs(stream)
            for part in PARTS:
                map_bge_part(data / f"{part}.csv.gz", base, part, pairs, temporary / f"map_{part}.npz")
        count = len(pairs.ids)
        digest = fingerprint(temporary / "pairs.jsonl.gz")[1] if count else hashlib.sha256(b"").hexdigest()
        print(f"Unique BGE pairs across train and test: {count:,}", flush=True)
        write_json(temporary / "pairs.json", {"count": count, "sha256": digest})
        return [path.replace(output / path.name) for path in sorted(temporary.iterdir())]

def score_bge(output, batch_size, require_gpu):
    import torch

    pairs = read_json(output / "pairs.json")
    destination = output / "cross_scores.npy"
    manifest_path = output / "cross_manifest.json"
    if pairs["count"]:
        batch_size = batch_size or (128 if torch.cuda.device_count() else 16)
        score_pairs(output / "pairs.jsonl.gz", output, BGE_MODEL, batch_size, BGE_MAX_LENGTH, require_gpu,
              revision=BGE_REVISION)
        manifest = read_json(manifest_path)
        if (manifest["pairs"], manifest["pair_sha256"], manifest["revision"]) != (
                pairs["count"], pairs["sha256"], BGE_REVISION):
            raise ValueError("The BGE scores belong to different text pairs or a different checkpoint")
    else:
        np.save(destination, np.empty(0, dtype=np.float32), allow_pickle=False)
        write_json(manifest_path, {"pairs": 0, "pair_sha256": pairs["sha256"], "revision": BGE_REVISION})
    return [destination, manifest_path]

def build_bge_features(cache, joint):
    pairs = read_json(cache / "pairs.json")
    logits = np.load(cache / "cross_scores.npy", mmap_mode="r", allow_pickle=False)
    if logits.shape != (pairs["count"],) or not np.isfinite(logits).all():
        raise ValueError("Expected one finite BGE logit per unique text pair")
    with TemporaryDirectory(dir=joint) as stage:
        temporary = Path(stage)
        for part in PARTS:
            with np.load(cache / f"map_{part}.npz", allow_pickle=False) as mapping:
                ids, sizes, days = (mapping[key] for key in ("row_ids", "sizes", "day"))
            if ids.shape != (int(sizes.sum()),) or np.any((ids < -1) | (ids >= logits.size)):
                raise ValueError(f"Invalid BGE pair indices for {part}")
            raw = np.full(ids.size, np.nan, dtype=np.float32)
            known = ids >= 0
            raw[known] = logits[ids[known]]
            save_bge_features(temporary, part, raw, sizes, days)
        return [path.replace(joint / path.name) for path in sorted(temporary.iterdir())]

def encode_e5(cache, output, batch_size, require_gpu):
    from huggingface_hub import snapshot_download

    model = snapshot_download(E5_MODEL, revision=E5_REVISION, allow_patterns=MODEL_FILES)
    encode_embeddings(cache / TEXT_DIR, output, model, batch_size, E5_MAX_LENGTH, require_gpu)
    return [output / name for name in ("query_embeddings.npy", "title_embeddings.npy", "e5_manifest.json")]

def prepare(args):
    if args.require_gpu and args.phase != "base":
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Install CUDA-enabled PyTorch or omit --require-gpu.")

    args.work.mkdir(parents=True, exist_ok=True)
    base, joint, embedding, cross = (args.work / name for name in ("base", "joint", "e5", "bge"))
    source = {"version": CACHE_VERSION, "sources": source_hashes(args.data)}
    source_marker = args.work / "prepare_inputs.json"
    if source_marker.is_file() and read_json(source_marker) != source:
        raise ValueError("This work directory belongs to different inputs or a different cache version. Use a fresh --work directory.")
    write_json(source_marker, source)
    for directory in (base, joint):
        directory.mkdir(exist_ok=True)
    checkpoint(args.work, "base", source, lambda: build_base(args.data, base, joint))

    if args.phase in ("all", "e5"):
        def texts():
            export_texts(args.data, base)
            return [*(base / f"semantic_mapping_{part}.npz" for part in PARTS),
                    *(base / TEXT_DIR / name for name in ("queries.txt", "titles.txt", "manifest.json"))]

        def semantic():
            build_semantic_features(base, embedding)
            return [base / f"semantic_{part}.npz" for part in PARTS]

        e5 = {**source, "revision": E5_REVISION, "length": E5_MAX_LENGTH, "batch_size": args.e5_batch_size,
              "require_gpu": args.require_gpu}
        checkpoint(args.work, "e5_texts", source, texts)
        checkpoint(args.work, "e5_embeddings", e5,
                   lambda: encode_e5(base, embedding, args.e5_batch_size, args.require_gpu))
        checkpoint(args.work, "e5_features", e5, semantic)

    if args.phase in ("all", "bge"):
        cross.mkdir(exist_ok=True)
        bge = {**source, "revision": BGE_REVISION, "length": BGE_MAX_LENGTH, "batch_size": args.bge_batch_size,
               "require_gpu": args.require_gpu}
        checkpoint(args.work, "bge_pairs", source, lambda: export_bge_pairs(args.data, base, cross))
        checkpoint(args.work, "bge_scores", bge, lambda: score_bge(cross, args.bge_batch_size, args.require_gpu))
        checkpoint(args.work, "bge_features", bge, lambda: build_bge_features(cross, joint))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--work", type=Path, default=Path(".work"))
    parser.add_argument("--phase", choices=("all", "base", "e5", "bge"), default="all")
    parser.add_argument("--e5-batch-size", type=int)
    parser.add_argument("--bge-batch-size", type=int)
    parser.add_argument("--require-gpu", action="store_true", help="Stop if an embedding stage would run on CPU")
    args = parser.parse_args()
    if any(value is not None and value < 1 for value in (args.e5_batch_size, args.bge_batch_size)):
        parser.error("batch sizes must be positive")
    prepare(args)

if __name__ == "__main__":
    main()
