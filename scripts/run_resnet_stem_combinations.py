"""Compare sensor stems with native geometry or SAR intensity thresholding on five HOSS folds."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from filelock import FileLock
from torch.nn import functional as F

import run_resnet_geometry as geometry
import run_resnet_sensor_experiments as sensors
from prepare_resnet_encoder import HOSS_SHA256, encoder_artifact
from run_resnet_geometry import base, comparison, h


OUT = base.LOCAL / "resnet_stem_combinations"
REFERENCE = base.LOCAL / "resnet_variants_five_fold/fa5b42a3d428f518"
ARMS = {"geometry_stem": "raw", "denoised_stem": "mos"}
CROSS = ("Optical → SAR", "SAR → Optical")
MILESTONES = (60, 120)


class GeometryStem(geometry.GeometryResNet):
    def __init__(self, classes, weights, training_geometry):
        super().__init__(classes, training_geometry)
        self.encoder.load_state_dict(weights)
        self.sar_conv = deepcopy(self.encoder.conv1)

    def vectors(self, x, sar, size=None):
        features = sensors.SensorStemResNet.stem_features(self, x, sar)
        return F.normalize(self.projection(torch.cat((features, self.geometry(size)), dim=1)))


def initialize():
    global rows, arms, folds
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    rows, arms, folds, _ = comparison.development_data(base.LOCAL / "HOSS.zip")
    images = {id(image): image for pixels in arms.values() for image in pixels.values()}
    cache = {key: h.PREPROCESS(image) for key, image in images.items()}
    h.PREPROCESS = lambda image: cache[id(image)]


def run_job(folder, condition, fold, encoder):
    pixels = arms[ARMS[condition]]
    held_out = rows.ship.isin(folds[fold - 1])
    fit, val = rows[~held_out], rows[held_out]
    build = sensors.SensorStemResNet
    if condition == "geometry_stem":
        build = partial(GeometryStem, training_geometry=geometry.geometry_values(pixels, fit.name))
    plan = {"validation": geometry.retrieval_plans(fit, val)["validation"]}
    job = folder / f"fold-{fold}"
    job.mkdir(exist_ok=True)
    with (job / f"{condition}.log").open("a", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream):
        print(f"Starting {condition}, fold {fold}, {datetime.now().isoformat()}", flush=True)
        result = geometry.fit_model(job, condition, fit, pixels, encoder, plan, 120, MILESTONES,
                                    build_model=build, save_milestone_weights=True)
        print(f"Finished {datetime.now().isoformat()}", flush=True)
    return [dict(fold=fold, **row) for row in result]


def report(folder, results, reference):
    scores = pd.DataFrame(results)
    h.save_scores(folder / "retrieval.csv", results)
    cross = scores[scores.protocol.isin(CROSS)]
    fold_means = cross.groupby(["condition", "epoch", "fold"]).mAP.mean()
    summary = fold_means.groupby(["condition", "epoch"]).agg(["mean", "count"]).reset_index()
    h.save_scores(folder / "cross_sensor_summary.csv", summary.to_dict("records"))
    # candidates = total queries before eligibility filtering; gallery is separate.
    metrics = ["mAP", "Rank-1"]
    keys = ["fold", "epoch", "protocol", "queries", "candidates", "gallery"]
    paired = []
    for model, controls in {"geometry_stem": ("pixels", "geometry", "sensor_stem"),
                            "denoised_stem": ("sensor_stem",)}.items():
        new = scores[(scores.condition == model) & (scores.epoch == 60)]
        if new.empty:
            continue
        for control in controls:
            old = reference[reference.condition == control]
            merged = new.merge(old[keys + metrics], on=keys, suffixes=("", "_ref"), validate="one_to_one")
            if len(merged) != len(new):
                raise ValueError(f"Incompatible reference protocols: {model} vs {control}")
            for metric in metrics:
                merged[metric] -= merged[f"{metric}_ref"]
            both = merged[merged.protocol.isin(CROSS)].groupby("fold")[metrics].mean().reset_index()
            both["protocol"] = "Cross-sensor mean"
            for frame in (merged, both):
                paired.extend(frame[["fold", "protocol", *metrics]].assign(
                    condition=model, reference=control).to_dict("records"))
    h.save_scores(folder / "epoch60_paired_deltas_pp.csv", paired)
    means = pd.DataFrame(paired).groupby(["condition", "reference", "protocol"])[metrics].mean()
    h.save_scores(folder / "epoch60_mean_deltas_pp.csv", means.reset_index().to_dict("records"))


def main(reference_dir):
    encoder, checksum = encoder_artifact()
    archive = base.LOCAL / "HOSS.zip"
    _, _, _, manifest = comparison.development_data(archive)
    config = dict(archive=h.file_sha256(archive), encoder=checksum, manifest=manifest,
                  seed=base.SEED, ships=base.SHIPS, learning_rate=base.LR, momentum=.9, weight_decay=.0001)
    previous = json.loads((reference_dir / "config.json").read_text(encoding="utf-8"))
    if config["archive"] != HOSS_SHA256 or any(previous[k] != v for k, v in config.items()):
        raise ValueError("Reference data, folds, initialization or optimization recipe changed")
    reference = pd.read_csv(reference_dir / "folds_retrieval.csv")
    config.update(arms=ARMS, milestones=MILESTONES, workers=4, threads=4,
                  sources=[h.file_sha256(Path(p)) for p in (__file__, geometry.__file__, sensors.__file__,
                           h.__file__, comparison.__file__, h.retrieval.__file__, base.__file__)])
    folder = OUT / h.fingerprint(config)[:16]
    folder.mkdir(exist_ok=True)
    h.save_json(folder / "config.json", config)
    print(f"Results: {folder}", flush=True)
    results = []
    with ProcessPoolExecutor(4, initializer=initialize) as pool:
        jobs = {pool.submit(run_job, folder, model, fold, encoder): (model, fold)
                for fold in range(1, 6) for model in ARMS}
        for job in as_completed(jobs):
            results.extend(job.result())
            report(folder, results, reference)
            print(f"{datetime.now().isoformat()} Completed {jobs[job]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE,
                        help="Completed output directory from run_resnet_variants_five_fold.py")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with FileLock(str(OUT / "run.lock"), timeout=0):
        main(args.reference)
