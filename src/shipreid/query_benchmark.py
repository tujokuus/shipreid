"""Time complete CPU queries against gallery embeddings held in memory."""

from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

from .retrieval import (
    INPUT_SIZE, PREPROCESS, cached_embeddings, decode_crop, embedding_cache_dir,
    evaluation_protocols, load_transoss, retrieval_metrics, ship_ids,
    squared_euclidean, transoss_at_size, transoss_preprocess,
)
from .run_records import metric_row, run_context, write_run


NOTEBOOK = "notebooks/experiments/03_cached_gallery_query_latency.ipynb"
TIMING_SCOPE = "read and decode query TIFF, encode, score and rank"
FAST_SIZE = (128, 64)


def _encode(model, preprocess, image, modality, size_features):
    pixels = preprocess(image).unsqueeze(0)
    return F.normalize(model(pixels, cam_label=modality, img_wh=size_features), dim=1)


def _score(query, gallery):
    return squared_euclidean(query, gallery)[0]


def _query_methods(archive, standard_model, small_model, standard_gallery, small_gallery, shortlist_size):
    small_preprocess = transoss_preprocess(FAST_SIZE)

    def decode(member):
        image, modality, size_features, _ = decode_crop(archive, member)
        return image, torch.tensor([modality], dtype=torch.long), torch.tensor([size_features], dtype=torch.float32)

    def standard(member):
        query = _encode(standard_model, PREPROCESS, *decode(member))
        return np.argsort(_score(query, standard_gallery))

    def smaller(member):
        query = _encode(small_model, small_preprocess, *decode(member))
        return np.argsort(_score(query, small_gallery))

    def two_stage(member):
        crop = decode(member)
        small_query = _encode(small_model, small_preprocess, *crop)
        first_order = np.argsort(_score(small_query, small_gallery))
        shortlist = first_order[:shortlist_size]
        native_query = _encode(standard_model, PREPROCESS, *crop)
        shortlist_order = np.argsort(_score(native_query, standard_gallery[shortlist]))
        return np.concatenate((shortlist[shortlist_order], first_order[shortlist_size:]))

    return [
        ("Standard size · full gallery", standard),
        ("Smaller input · full gallery", smaller),
        (f"Standard size reranks top {shortlist_size}", two_stage),
    ]


@torch.inference_mode()
def _benchmark_protocol(protocol, query, gallery, methods, trials, warmups):
    for member in query[:warmups]:
        for _, rank in methods:
            rank(member)

    latencies = {name: [] for name, _ in methods}
    rankings = {name: [] for name, _ in methods}
    for trial in range(trials):
        for query_index, member in enumerate(query):
            # Rotate the order so each method takes every position once per query
            # across three trials and gets a balanced share of first reads.
            start_method = (trial + query_index) % len(methods)
            for name, rank in methods[start_method:] + methods[:start_method]:
                start = perf_counter()
                order = rank(member)
                latencies[name].append((perf_counter() - start) * 1000)
                if trial == 0:
                    rankings[name].append(order)
        print(f"{protocol}: completed trial {trial + 1} of {trials}.", flush=True)

    metrics, timings = [], []
    query_ids, gallery_ids = ship_ids(query), ship_ids(gallery)
    for name, _ in methods:
        positions = np.argsort(np.stack(rankings[name]), axis=1)
        score = retrieval_metrics(positions, query_ids, gallery_ids)
        metrics.append(metric_row(protocol, name, len(gallery), score))
        timings.append({
            "scope": TIMING_SCOPE,
            "workload": f"{protocol} · {name}",
            "protocol": protocol,
            "method": name,
            "median": float(np.median(latencies[name])),
            "p95": float(np.percentile(latencies[name], 95)),
            "unit": "ms/query",
            "trials": trials,
            "searches": len(latencies[name]),
            "gallery_crops": len(gallery),
            "gallery_cache": "standard-size and smaller gallery embeddings in RAM",
        })
    return metrics, timings


def run_cached_gallery_benchmark(
    project_root: Path, *, trials: int = 3, warmups: int = 2, shortlist_size: int = 20,
    source: str = "notebook run",
) -> Path:
    """Measure both cross-modal protocols and save an experiment run record."""
    if trials < 1 or warmups < 1 or shortlist_size < 1:
        raise ValueError("Trials, warmups, and shortlist size must be positive.")

    local_dir = project_root / ".local"
    archive_path = local_dir / "HOSS.zip"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    standard_model = load_transoss(local_dir)
    small_model = transoss_at_size(standard_model, FAST_SIZE)
    standard_cache = embedding_cache_dir(local_dir, archive_path)
    small_cache = embedding_cache_dir(local_dir, archive_path, FAST_SIZE)
    small_preprocess = transoss_preprocess(FAST_SIZE)

    metrics, timings = [], []
    with ZipFile(archive_path) as archive:
        protocols = evaluation_protocols(archive)
        for protocol in ("Optical → SAR", "SAR → Optical"):
            query, gallery = protocols[protocol]
            if shortlist_size > len(gallery):
                raise ValueError(f"Shortlist exceeds gallery size for {protocol}.")
            print(f"{protocol}: {len(query)} queries, {len(gallery)} gallery crops.", flush=True)
            standard_gallery = cached_embeddings(standard_model, archive_path, gallery, standard_cache, batch_size=8)
            small_gallery = cached_embeddings(
                small_model, archive_path, gallery, small_cache, batch_size=8, preprocess=small_preprocess,
            )
            methods = _query_methods(
                archive, standard_model, small_model, standard_gallery, small_gallery, shortlist_size,
            )
            protocol_metrics, protocol_timings = _benchmark_protocol(protocol, query, gallery, methods, trials, warmups)
            metrics.extend(protocol_metrics)
            timings.extend(protocol_timings)

    return write_run(
        project_root, "cached_gallery_query_latency", NOTEBOOK,
        configuration={
            "standard_input_size_hw": list(INPUT_SIZE), "smaller_input_size_hw": list(FAST_SIZE),
            "shortlist_size": shortlist_size, "trials": trials, "warmups_per_method_per_protocol": warmups,
            "query_archive_open_before_timing": True, "method_order": "rotated by query and trial",
        },
        context=run_context(project_root, batch_size=1), metrics=metrics, timings=timings, source=source,
    )
