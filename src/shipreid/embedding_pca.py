"""Fit a projection on HOSS training embeddings and evaluate retrieval."""

from functools import partial
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F

from .retrieval import (
    EMBEDDING_SIZE, INPUT_SIZE, InvalidSARCropError, cached_embeddings, decode_crop, embedding_cache_dir,
    evaluation_protocols, image_members, load_transoss, retrieval_metrics,
    ship_ids, squared_euclidean,
)
from .run_records import metric_row, run_context, write_run


NOTEBOOK = "notebooks/experiments/05_pca_embedding_dimensions.ipynb"
DIMENSIONS = (384, 256, 128)
TOP_K = 20
TIMING_TRIALS = 7
TIMING_WARMUPS = 8


def fit_pca(training: torch.Tensor, max_dimensions: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the training mean, principal directions, and explained variance fractions."""
    if not 0 < max_dimensions < min(training.shape):
        raise ValueError("PCA dimensions must be smaller than the training set and embedding sizes.")
    training64 = training.double()
    mean = training64.mean(dim=0)
    _, singular_values, directions = torch.linalg.svd(training64 - mean, full_matrices=False)
    variance = singular_values.square()
    explained = variance.cumsum(dim=0) / variance.sum()
    return mean.to(training.dtype), directions[:max_dimensions].T.contiguous().to(training.dtype), explained


def _project(embeddings, mean, basis):
    return F.normalize((embeddings - mean) @ basis, dim=1)


def _rank_query(query, gallery, project=None):
    if project is not None:
        query = project(query)
    return np.argsort(squared_euclidean(query, gallery)[0])


def _measure_search(protocol, method, dimensions, scope, queries, gallery, project=None):
    query_rows = queries.split(1)
    for query in query_rows[:TIMING_WARMUPS]:
        _rank_query(query, gallery, project)

    durations = []
    for _ in range(TIMING_TRIALS):
        for query in query_rows:
            start = perf_counter()
            _rank_query(query, gallery, project)
            durations.append((perf_counter() - start) * 1000)

    return {
        "scope": scope, "workload": f"{protocol} · {method}",
        "protocol": protocol, "method": method, "embedding_dimensions": dimensions,
        "median": float(np.median(durations)), "p95": float(np.percentile(durations, 95)),
        "unit": "ms/query", "searches": len(durations), "trials": TIMING_TRIALS,
        "gallery_crops": len(gallery), "gallery_cache": "gallery and query vectors in RAM",
    }


def run_pca_benchmark(project_root: Path, *, source: str = "notebook run") -> Path:
    """Compare the original and PCA-projected FP32 vectors on the official splits."""
    local_dir = project_root / ".local"
    archive_path = local_dir / "HOSS.zip"
    batch_size = 8
    torch.set_num_threads(min(4, torch.get_num_threads()))

    training_members, excluded = [], []
    with ZipFile(archive_path) as archive:
        for member in image_members(archive, "HOSS/bounding_box_train"):
            try:
                decode_crop(archive, member)
            except InvalidSARCropError:
                excluded.append(member)
                print(f"Excluded invalid training SAR crop: {member}", flush=True)
            else:
                training_members.append(member)
        protocols = evaluation_protocols(archive)
    queries, gallery = protocols["All-to-all"]
    test_members = [*queries, *gallery]
    training_ids = set(ship_ids(training_members))
    if training_ids.intersection(ship_ids(test_members)):
        raise ValueError("Training and test ship IDs overlap.")

    model = load_transoss(local_dir)
    cache = embedding_cache_dir(local_dir, archive_path)
    print(f"Preparing {len(training_members)} training embeddings for PCA.", flush=True)
    training = cached_embeddings(model, archive_path, training_members, cache, batch_size)
    mean, directions, explained = fit_pca(training, max(DIMENSIONS))

    print(f"Preparing {len(test_members)} test embeddings for evaluation.", flush=True)
    original = cached_embeddings(model, archive_path, test_members, cache, batch_size)
    variants = {EMBEDDING_SIZE: original}
    bases = {d: directions[:, :d].contiguous() for d in DIMENSIONS}
    for dimensions, basis in bases.items():
        variants[dimensions] = _project(original, mean, basis)

    indices = {member: index for index, member in enumerate(test_members)}
    metrics, coverage, timings = [], [], []
    for protocol, (query_members, gallery_members) in protocols.items():
        print(f"Measuring cached-vector search for {protocol}.", flush=True)
        query_indices = [indices[member] for member in query_members]
        gallery_indices = [indices[member] for member in gallery_members]
        query_ids, gallery_ids = ship_ids(query_members), ship_ids(gallery_members)
        original_queries = original[query_indices]
        for dimensions, embeddings in variants.items():
            method = "Standard size · full gallery" if dimensions == EMBEDDING_SIZE else f"PCA · {dimensions} dimensions"
            query_vectors = embeddings[query_indices]
            gallery_vectors = embeddings[gallery_indices]
            distances = squared_euclidean(query_vectors, gallery_vectors)
            score = retrieval_metrics(distances, query_ids, gallery_ids)
            row = metric_row(protocol, method, len(gallery_members), score)
            row["embedding_dimensions"] = dimensions
            row["gallery_vector_bytes"] = gallery_vectors.numel() * gallery_vectors.element_size()
            metrics.append(row)

            shortlist = np.argsort(distances, axis=1)[:, :TOP_K]
            hits = (gallery_ids[shortlist] == query_ids[:, None]).any(axis=1)
            coverage.append({
                "protocol": protocol, "method": method, "embedding_dimensions": dimensions,
                "shortlist_size": TOP_K, "queries_with_match": int(hits.sum()),
                "coverage_pct": float(hits.mean()) * 100,
            })
            timings.append(_measure_search(
                protocol, method, dimensions, "score and sort prepared embeddings", query_vectors, gallery_vectors,
            ))
            if dimensions in bases:
                timings.append(_measure_search(
                    protocol, method, dimensions, "PCA projection, score and sort", original_queries, gallery_vectors,
                    project=partial(_project, mean=mean, basis=bases[dimensions]),
                ))

    return write_run(
        project_root, "pca_embedding_dimensions", NOTEBOOK,
        configuration={
            "input_size_hw": list(INPUT_SIZE), "encoder_precision": "FP32",
            "pca_fit_split": "bounding_box_train", "pca_fit_crops": len(training_members),
            "pca_training_crops_total": len(training_members) + len(excluded),
            "pca_excluded_training_members": excluded,
            "pca_fit_ship_ids": len(training_ids), "pca_whitening": False,
            "dimensions": [EMBEDDING_SIZE, *DIMENSIONS],
            "embedding_extraction_batch_size": batch_size,
            "ranking_trials": TIMING_TRIALS, "ranking_warmup_queries": TIMING_WARMUPS,
            "explained_training_variance_pct": {str(d): 100 * float(explained[d - 1]) for d in DIMENSIONS},
        },
        context=run_context(project_root, batch_size=1), metrics=metrics, timings=timings, coverage=coverage, source=source,
    )
