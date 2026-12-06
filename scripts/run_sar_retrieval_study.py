"""SAR-only fine-tuning, mixed-gallery retrieval and frozen DINOv3 on HOSS training folds."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from filelock import FileLock

import run_resnet_stem_combinations as stems
from run_resnet_geometry import base, comparison, geometry_values, h
import run_resnet_geometry as geometry


OUT = base.LOCAL / "sar_retrieval_study"
REFERENCE = stems.OUT / "1f9220c94bfdaa23"
GROUPS = ("optical only", "SAR only", "both")
MIXED = "SAR → mixed"


def plans_for(fit, val):
    protocols, total, eligible = geometry.retrieval_plans(fit, val)["validation"]
    gallery = val.name.tolist()
    sar = val[val.sar]
    protocols[MIXED] = (sar.name.tolist(), gallery)
    groups = {key: [] for key in GROUPS}
    for _, ship in val.groupby("ship"):
        names = ship[ship.sar].name.tolist()
        optical = bool((~ship.sar).any())
        radar = len(names) >= 2
        if optical or radar:
            category = "both" if optical and radar else ("optical only" if optical else "SAR only")
            groups[category].extend(names)
    for category, names in groups.items():
        if names:
            protocols[f"{MIXED} ({category})"] = (names, gallery)
    return {"validation": (protocols, total, eligible)}


def initialize():
    global rows, pixels, folds
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    rows, arms, folds, _ = comparison.development_data(base.LOCAL / "HOSS.zip")
    pixels = arms["raw"]
    cache = {id(image): h.PREPROCESS(image) for image in pixels.values()}
    h.PREPROCESS = lambda image: cache[id(image)]


def run_fold(folder, reference, fold, encoder):
    job = folder / f"fold-{fold}"
    job.mkdir(exist_ok=True)
    with (job / "training.log").open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
        held = rows.ship.isin(folds[fold - 1])
        fit, val = rows[~held], rows[held]
        radar = fit[fit.sar]
        counts = radar.groupby("ship").size()
        stats = dict(train_ships=len(counts), distinct_pair_ships=int((counts >= 2).sum()),
                     single_image_ships=int((counts == 1).sum()), training_images=len(radar),
                     updates_per_epoch=math.ceil(len(counts) / base.SHIPS),
                     reference_train_ships=fit.ship.nunique(),
                     reference_updates_per_epoch=math.ceil(fit.ship.nunique() / base.SHIPS))
        h.save_json(job / "sampling.json", stats)
        print(f"{datetime.now().isoformat()} Fold {fold}: {stats}", flush=True)
        plans = plans_for(fit, val)
        evaluation = job / "baselines.json"
        if evaluation.exists():
            results = json.loads(evaluation.read_text(encoding="utf-8"))
        else:
            weights = torch.load(encoder, map_location="cpu", weights_only=True)
            mixed = stems.GeometryStem(fit.ship.nunique(), weights, geometry_values(pixels, fit.name))
            mixed.load_state_dict(torch.load(reference / f"fold-{fold}/geometry_stem/epoch-120.pt",
                                             map_location="cpu", weights_only=True))
            results = [dict(condition="joint_geometry", **row) for row in
                       geometry.evaluate_splits(mixed, plans, pixels, 120)]
            reference_scores = pd.read_csv(reference / f"fold-{fold}/geometry_stem/retrieval.csv")
            expected = reference_scores[reference_scores.epoch == 120].set_index("protocol")
            for row in results:
                if row["protocol"] in expected.index:
                    old = expected.loc[row["protocol"]]
                    if any(abs(old[k] - row[k]) > 1e-4 for k in ("mAP", "Rank-1", "gallery", "queries")):
                        raise ValueError(f"Reference score mismatch: {row}")
            frozen = h.ReIDModel(base.LOCAL, "dinov3_small", 1)
            frozen.projection = torch.nn.Identity()
            frozen.requires_grad_(False)
            results.extend(dict(condition="frozen_dinov3", **row) for row in
                           geometry.evaluate_splits(frozen, plans, pixels, 0))
            h.save_json(evaluation, results)
            h.save_scores(job / "baseline_retrieval.csv", results)
        build = partial(stems.GeometryStem, training_geometry=geometry_values(pixels, radar.name))
        results.extend(geometry.fit_model(job, "sar_only", radar, pixels, encoder, plans,
                                          120, (60, 120), build_model=build, save_milestone_weights=True))
        result = [dict(fold=fold, **row) for row in results]
        h.save_scores(job / "retrieval.csv", result)
        print(f"{datetime.now().isoformat()} Finished fold {fold}", flush=True)
        return result


def main(reference):
    encoder, checksum = stems.encoder_artifact()
    _, _, _, manifest = comparison.development_data(base.LOCAL / "HOSS.zip")
    previous = json.loads((reference / "config.json").read_text(encoding="utf-8"))
    config = dict(manifest=manifest, archive=h.file_sha256(base.LOCAL / "HOSS.zip"), encoder=checksum,
                  seed=base.SEED, ships=base.SHIPS, learning_rate=base.LR, momentum=.9, weight_decay=.0001)
    if config["archive"] != stems.HOSS_SHA256 or any(previous[k] != v for k, v in config.items()):
        raise ValueError("Reference recipe or split mismatch")
    config.update(dino=h.file_sha256(base.LOCAL / "dinov3-small/model.safetensors"),
                  reference_weights=[h.file_sha256(reference / f"fold-{i}/geometry_stem/epoch-120.pt")
                                     for i in range(1, 6)], milestones=[60, 120], workers=4, threads=4,
                  sources=[h.file_sha256(Path(p)) for p in (__file__, stems.__file__, geometry.__file__,
                           stems.sensors.__file__, comparison.__file__, h.__file__, h.retrieval.__file__)])
    folder = OUT / h.fingerprint(config)[:16]
    folder.mkdir(exist_ok=True)
    h.save_json(folder / "config.json", config)
    print(f"{datetime.now().isoformat()} Results: {folder}", flush=True)
    scores = []
    with ProcessPoolExecutor(4, initializer=initialize) as pool:
        jobs = {pool.submit(run_fold, folder, reference, fold, encoder): fold for fold in range(1, 6)}
        for job in as_completed(jobs):
            scores.extend(job.result())
            h.save_scores(folder / "retrieval.csv", scores)
            frame = pd.DataFrame(scores)
            summary = frame.groupby(["condition", "epoch", "protocol"]).agg(
                folds=("fold", "count"), mAP=("mAP", "mean"), rank1=("Rank-1", "mean"),
                eligible=("queries", "sum"), total=("candidates", "sum")).reset_index()
            h.save_scores(folder / "fold_means.csv", summary.to_dict("records"))
            print(f"{datetime.now().isoformat()} Completed fold {jobs[job]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with FileLock(str(OUT / "run.lock"), timeout=0):
        main(args.reference)
