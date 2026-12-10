"""Encode deduplicated Avito queries and titles with multilingual E5."""


import gzip
import json
import os
import tempfile
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter
import numpy as np


E5_MODEL = "intfloat/multilingual-e5-small"


ROLES = (
    ("queries.txt", "query_embeddings.npy", "query: "),
    ("titles.txt", "title_embeddings.npy", "passage: "),
)


def read_lines(source):
    if source.is_file():
        with source.open(encoding="utf-8") as handle:
            rows = [line.rstrip("\n\r") for line in handle]
    else:
        with gzip.open(source.with_suffix(source.suffix + ".gz"), "rt", encoding="utf-8") as handle:
            rows = [line.rstrip("\n\r") for line in handle]
    if not rows or rows[0]:
        raise ValueError(f"Expected a missing-text sentinel in the first row of {source.name}")
    return rows


def encode_worker(worker, workers, data, stage, model_dir, batch_size, max_length, use_cuda):
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(2 if use_cuda else min(8, os.cpu_count() or 1))
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    device = torch.device(f"cuda:{worker}" if use_cuda else "cpu")
    dtype = torch.float16 if use_cuda else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True, use_safetensors=True)
    model = model.to(device=device, dtype=dtype).eval()
    details = torch.cuda.get_device_name(device) if use_cuda else "CPU"
    print(f"Worker {worker}: {details}, batch={batch_size}, max_length={max_length}", flush=True)

    for source, output, prefix in ROLES:
        texts = read_lines(data / source)
        start = len(texts) * worker // workers
        stop = len(texts) * (worker + 1) // workers
        size = stop - start
        out = np.lib.format.open_memmap(
            stage / f"{worker}-{output}", mode="w+", dtype=np.float16,
            shape=(size, model.config.hidden_size),
        )
        if start == 0 and size:
            out[0] = 0
        began = perf_counter()
        encoded = 0
        last_report = began
        with torch.inference_mode():
            for first in range(max(start, 1), stop, 8192):
                limit = min(first + 8192, stop)
                order = sorted(range(first, limit), key=lambda index: len(texts[index]))
                for part in range(0, len(order), batch_size):
                    indices = order[part:part + batch_size]
                    inputs = tokenizer(
                        [prefix + texts[index] for index in indices], return_tensors="pt",
                        max_length=max_length, padding=True, truncation=True,
                        pad_to_multiple_of=8 if use_cuda else None,
                    ).to(device)
                    hidden = model(**inputs).last_hidden_state.float()
                    mask = inputs.attention_mask.unsqueeze(-1)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                    vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
                    out[np.asarray(indices) - start] = vectors.to(dtype=torch.float16, device="cpu").numpy()
                encoded += len(order)
                now = perf_counter()
                if now - last_report >= 45 or limit == stop:
                    print(f"Worker {worker} {source}: {encoded:,}/{size:,} ({encoded / (now - began):,.0f}/s)", flush=True)
                    last_report = now
        out.flush()
        del out, texts


def copy_shards(stage, output, filename, workers):
    paths = [stage / f"{worker}-{filename}" for worker in range(workers)]
    if workers == 1:
        paths[0].replace(output / filename)
        return
    arrays = [np.load(path, mmap_mode="r") for path in paths]
    shape = (sum(len(array) for array in arrays), arrays[0].shape[1])
    target_path = output / filename
    merged = np.lib.format.open_memmap(target_path, mode="w+", dtype=np.float16, shape=shape)
    start = 0
    for array in arrays:
        merged[start:start + len(array)] = array
        start += len(array)
    merged.flush()
    del merged, arrays


def encode(data, output, model=E5_MODEL, batch_size=None, max_length=48, require_gpu=False):
    import torch
    from huggingface_hub import snapshot_download

    devices = torch.cuda.device_count()
    if require_gpu and not devices:
        raise RuntimeError("No CUDA device is available")
    workers = max(1, devices)
    batch_size = batch_size or (256 if devices else 64)
    if max_length <= 0 or max_length % 8:
        raise ValueError("--max-length must be a positive multiple of eight")
    model_path = Path(model)
    model_dir = model_path if model_path.is_dir() else Path(snapshot_download(
        model, allow_patterns=[
            "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "sentencepiece.bpe.model",
        ],
    ))
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="e5_shards_", dir=output) as tmp:
        stage = Path(tmp)
        worker_args = (workers, data, stage, model_dir, batch_size, max_length, bool(devices))
        if workers == 1:
            encode_worker(0, *worker_args)
        else:
            with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
                tasks = [pool.submit(encode_worker, worker, *worker_args) for worker in range(workers)]
                for task in tasks:
                    task.result()
        for _, filename, _ in ROLES:
            copy_shards(stage, output, filename, workers)
    manifest = {
        "model": model, "revision": model_dir.name if not model_path.is_dir() else None,
        "devices": [torch.cuda.get_device_name(i) for i in range(devices)],
        "batch_size": batch_size, "max_length": max_length,
    }
    (output / "e5_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
