"""Score deduplicated query/title pairs with a multilingual cross-encoder."""


import gzip
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import numpy as np


MINILM = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


MODEL_FILES = [
    "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "sentencepiece.bpe.model", "vocab.txt", "added_tokens.json",
]


def open_pairs(path):
    with path.open("rb") as source:
        compressed = source.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rb") if compressed else path.open("rb")


def fingerprint(path):
    hash_value = hashlib.sha256()
    count = 0
    with open_pairs(path) as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            count += block.count(b"\n")
            hash_value.update(block)
    if count < 1:
        raise ValueError("Expected one JSON pair followed by a newline in each input row")
    return count, hash_value.hexdigest()


def score_worker(worker, workers, use_cuda, pairs, count, model_dir, batch_size, max_length, stage):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = "2"
    torch.set_num_threads(2 if use_cuda else min(8, os.cpu_count() or 1))
    device = torch.device(f"cuda:{worker}" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True,
    ).to(device=device, dtype=dtype).eval()
    device_name = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    first, last = count * worker // workers, count * (worker + 1) // workers
    print(f"Worker {worker}: {device_name}, pairs={last-first:,}, batch={batch_size}", flush=True)
    scores = np.lib.format.open_memmap(
        stage / f"cross_{worker}.npy", mode="w+", dtype=np.float32, shape=(last - first,),
    )
    began = last_report = perf_counter()
    progress = 0
    with open_pairs(pairs) as source, torch.inference_mode():
        lines = islice(source, first, last)
        while window := list(islice(lines, 8192)):
            texts = [json.loads(line) for line in window]
            order = sorted(range(len(texts)), key=lambda i: len(texts[i][0]) + len(texts[i][1]))
            for offset in range(0, len(order), batch_size):
                indices = order[offset:offset + batch_size]
                inputs = tokenizer(
                    [texts[i][0] for i in indices], [texts[i][1] for i in indices],
                    return_tensors="pt", truncation=True, max_length=max_length, padding=True,
                    pad_to_multiple_of=8 if use_cuda else None,
                ).to(device)
                logits = model(**inputs).logits
                if logits.ndim != 2 or logits.shape[1] != 1:
                    raise ValueError("Expected one cross-encoder logit per text pair")
                scores[progress + np.array(indices)] = logits[:, 0].float().cpu().numpy()
            progress += len(window)
            now = perf_counter()
            if now - last_report >= 35 or progress == last - first:
                print(f"Worker {worker}: {progress:,}/{last-first:,}, {progress/(now-began):,.0f} pairs/s", flush=True)
                last_report = now
    if progress != last - first or not np.isfinite(scores).all():
        raise ValueError(f"Worker {worker} did not score all its pairs with finite logits")
    scores.flush()
    del scores


def score(pairs, output, model_name=MINILM, batch_size=None, max_length=64, require_gpu=False,
          *, revision=None):
    import torch
    from huggingface_hub import snapshot_download

    pairs = Path(pairs)
    count, digest = fingerprint(pairs)
    devices = torch.cuda.device_count()
    if require_gpu and not devices:
        raise RuntimeError("The remote job did not receive a GPU")
    workers = min(count, max(1, devices))
    if max_length < 8 or max_length % 8:
        raise ValueError("max_length must be a positive multiple of eight")
    batch_size = batch_size or (320 if devices else 64)
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    local = Path(model_name)
    checkpoint = local if local.is_dir() else Path(snapshot_download(
        model_name, revision=revision, allow_patterns=MODEL_FILES,
    ))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temporary:
        stage = Path(temporary)
        args = (workers, bool(devices), pairs, count, checkpoint, batch_size, max_length, stage)
        if workers == 1:
            score_worker(0, *args)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                jobs = [pool.submit(score_worker, worker, *args) for worker in range(workers)]
                for job in jobs:
                    job.result()
        stitched = np.lib.format.open_memmap(stage / "cross_scores.npy", mode="w+", dtype=np.float32, shape=(count,))
        offset = 0
        for worker in range(workers):
            shard = np.load(stage / f"cross_{worker}.npy", mmap_mode="r", allow_pickle=False)
            stitched[offset:offset + len(shard)] = shard
            offset += len(shard)
            del shard
        stitched.flush()
        del stitched
        (stage / "cross_scores.npy").replace(output / "cross_scores.npy")
    manifest = {
        "model": model_name, "revision": None if local.is_dir() else checkpoint.name,
        "pairs": count, "pair_sha256": digest, "batch_size": batch_size, "max_length": max_length,
        "devices": [torch.cuda.get_device_name(i) for i in range(workers)] if devices else ["CPU"],
    }
    (output / "cross_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
