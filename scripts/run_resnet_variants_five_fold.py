"""Compare ResNet-18 variants on five training-only folds, then refit and test each."""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from statistics import mean
from time import perf_counter
from uuid import uuid4

import pandas as pd
import psutil
import torch
from filelock import FileLock
from torch import nn
from torch.nn import functional as F

import run_resnet_geometry as geometry
import run_resnet_sensor_experiments as sensors
from prepare_resnet_encoder import HOSS_SHA256, encoder_artifact
from run_resnet_geometry import base, comparison, h


OUT = base.LOCAL / "resnet_variants_five_fold"
CONDITIONS = ("pixels", "geometry", "sensor_stem", "sensor_conditioned", "alignment_0.1")
EPOCHS, THREADS = 60, 4
EXPECTED_FOLDS = (74, 72, 72, 72, 71)


class SensorConditionedResNet(h.ReIDModel):
    def __init__(self, classes, weights):
        super().__init__(base.LOCAL, "resnet18", classes)
        self.encoder.load_state_dict(weights)
        channels = self.projection.in_features
        self.conditioning = nn.Embedding(2, 2 * channels)
        nn.init.zeros_(self.conditioning.weight)

    def vectors(self, x, sar, size=None):
        scale, bias = self.conditioning(sar.long()).chunk(2, dim=1)
        return F.normalize(self.projection(self.encoder(x) * (1 + scale) + bias))


def model_factory(condition, fit):
    if condition == "geometry":
        def build(classes, weights):
            model = geometry.GeometryResNet(classes, geometry.geometry_values(pixels, fit.name))
            model.encoder.load_state_dict(weights)
            return model
        return build
    return {
        "pixels": None, "sensor_stem": sensors.SensorStemResNet,
        "sensor_conditioned": SensorConditionedResNet,
        "alignment_0.1": partial(sensors.AlignmentResNet, weight=.1),
    }[condition]


def development_split():
    rows, arms, folds, manifest = comparison.development_data(base.LOCAL / "HOSS.zip")
    if tuple(map(len, folds)) != EXPECTED_FOLDS:
        raise ValueError("Unexpected five-fold split")
    return rows, arms["raw"], folds, manifest


def initialize(phase, encoder_path):
    global train, pixels, folds, official, encoder
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    encoder = encoder_path
    if phase == "official":
        rows, pixels, _, official = h.read_hoss(base.LOCAL / "HOSS.zip")
        train = rows[rows.official_train]
        queries, gallery = official["All-to-all"]
        test_ids = {int(ship) for ship in h.ship_ids(queries + gallery) if ship >= 0}
        if train.ship.nunique() != 361 or len(test_ids) != 176 or set(train.ship) & test_ids:
            raise ValueError("Unexpected or overlapping official split")
    else:
        train, pixels, folds, _ = development_split()
    transform = h.PREPROCESS
    cache = {id(image): transform(image) for image in pixels.values()}
    h.PREPROCESS = lambda image: cache[id(image)]


def official_plan():
    protocols = dict(official)
    queries, gallery = protocols["All-to-all"]
    sar_queries, sar_gallery = ([n for n in side if n.endswith("_SAR.tif")] for side in (queries, gallery))
    gallery_by_ship = {}
    for name, ship in zip(sar_gallery, h.ship_ids(sar_gallery), strict=True):
        gallery_by_ship.setdefault(ship, set()).add(name)
    eligible = sum(bool(gallery_by_ship.get(ship, set()) - {name})
                   for name, ship in zip(sar_queries, h.ship_ids(sar_queries), strict=True))
    if eligible:
        protocols["SAR → SAR"] = (sar_queries, sar_gallery)
    return {"official_test": (protocols, len(sar_queries), eligible)}


def run_fit(folder, condition, fold):
    folder.mkdir(parents=True, exist_ok=True)
    if fold is None:
        fit, plans = train, official_plan()
    else:
        mask = train.ship.isin(folds[fold - 1])
        fit = train[~mask]
        plans = {"validation": geometry.retrieval_plans(fit, train[mask])["validation"]}
    with (folder / f"{condition}.log").open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
        return geometry.fit_model(folder, condition, fit, pixels, encoder, plans, EPOCHS, (EPOCHS,),
                                  build_model=model_factory(condition, fit))


def benchmark_job(folder, condition, job_number):
    fold = job_number % 5
    fit = train[~train.ship.isin(folds[fold])]
    tiny_fit = fit[fit.ship.isin(sorted(fit.ship.unique())[:32])]
    val = train[train.ship.isin(folds[fold])]
    plans = {"validation": geometry.retrieval_plans(tiny_fit, val)["validation"]}
    job = folder / f"job-{job_number:02d}"
    job.mkdir(parents=True, exist_ok=True)
    with (job / "training.log").open("w", encoding="utf-8") as log, redirect_stdout(log):
        geometry.fit_model(job, condition, tiny_fit, pixels, encoder, plans, 1, (1,),
                           build_model=model_factory(condition, tiny_fit))
    return os.getpid(), psutil.Process().memory_info().rss


def benchmark(folder, encoder_path):
    path = folder / "cpu_benchmark.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["workers"]
    measurements = []
    pilot = folder / "pilot" / uuid4().hex[:8]
    for workers in (3, 4):
        start = perf_counter()
        rss = {}
        with ProcessPoolExecutor(workers, initializer=initialize, initargs=("folds", encoder_path)) as pool:
            jobs = [pool.submit(benchmark_job, pilot / f"workers-{workers}",
                                CONDITIONS[i % len(CONDITIONS)], i) for i in range(12)]
            for job in as_completed(jobs):
                pid, memory = job.result()
                rss[pid] = max(memory, rss.get(pid, 0))
        seconds = perf_counter() - start
        measurements.append(dict(workers=workers, seconds=seconds, worker_rss_bytes=sum(rss.values())))
        print(f"CPU pilot {workers} x {THREADS}: 12 short jobs in {seconds:.1f}s", flush=True)
    workers = min(measurements, key=lambda row: row["seconds"])["workers"]
    h.save_json(path, dict(workers=workers, measurements=measurements))
    return workers


def run_phase(folder, encoder_path, workers, phase):
    folds_to_run = range(1, 6) if phase == "folds" else (None,)
    scores = []
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(phase, encoder_path)) as pool:
        jobs = {pool.submit(run_fit, folder / (f"fold-{fold}" if fold else "official"), condition, fold):
                (condition, fold) for fold in folds_to_run for condition in CONDITIONS}
        for job in as_completed(jobs):
            condition, fold = jobs[job]
            scores.extend(dict(fold=fold, **row) for row in job.result())
            h.save_scores(folder / f"{phase}_retrieval.csv", scores)
            print(f"{phase}: completed {condition}, fold {fold}", flush=True)
    frame = pd.DataFrame(scores)
    cross = frame[frame.protocol.isin(("Optical → SAR", "SAR → Optical"))]
    means = [dict(condition=condition, mean_cross_sensor_map=mean(group.mAP))
             for condition, group in cross.groupby("condition")]
    h.save_scores(folder / f"{phase}_summary.csv", sorted(means, key=lambda r: -r["mean_cross_sensor_map"]))


def main(workers, check_only):
    encoder_path, checksum = encoder_artifact()
    if h.file_sha256(base.LOCAL / "HOSS.zip") != HOSS_SHA256:
        raise ValueError("Unexpected HOSS archive")
    _, _, _, manifest = development_split()
    config = dict(archive=HOSS_SHA256, encoder=checksum, manifest=manifest, epochs=EPOCHS,
                  conditions=CONDITIONS, threads=THREADS, seed=base.SEED, ships=base.SHIPS,
                  learning_rate=base.LR, momentum=.9, weight_decay=.0001,
                  sources=[h.file_sha256(Path(p)) for p in
                           (__file__, geometry.__file__, sensors.__file__, h.__file__,
                            h.retrieval.__file__, comparison.__file__, base.__file__)])
    print(f"Verified five folds {EXPECTED_FOLDS}; 176 official test ships reserved.", flush=True)
    if check_only:
        return
    folder = OUT / h.fingerprint(config)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    h.save_json(folder / "config.json", config)
    print(f"Results: {folder}", flush=True)
    workers = workers or benchmark(folder, encoder_path)
    print(f"Running 25 development fits then 5 official fits, {workers} x {THREADS} CPU threads.", flush=True)
    run_phase(folder, encoder_path, workers, "folds")
    run_phase(folder, encoder_path, workers, "official")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3, 4), help="Skip the local CPU pilot")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        main(args.workers, True)
    else:
        OUT.mkdir(exist_ok=True)
        with FileLock(str(OUT / "run.lock"), timeout=0):
            main(args.workers, False)
