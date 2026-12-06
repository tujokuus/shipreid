"""Official HOSS refits and evaluation for the five-fold SAR retrieval study."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pandas as pd
import torch
from filelock import FileLock

import run_sar_retrieval_study as study
from run_resnet_geometry import base, geometry_values, h


OUT = base.LOCAL / "official_sar_retrieval"
EPOCHS = {"joint_geometry": (120,), "sar_only": (60, 120), "frozen_dinov3": (0,)}


def load_split():
    rows, pixels, _, protocols = h.read_hoss(base.LOCAL / "HOSS.zip")
    fit = rows[rows.official_train]
    queries, gallery = protocols["All-to-all"]
    ships = {int(i) for i in h.ship_ids(queries + gallery) if i >= 0}
    if len(ships) != 176 or fit.ship.nunique() != 361 or len(fit) != 1062 or set(fit.ship) & ships:
        raise ValueError("Unexpected official identity split")
    radar = [q for q in queries if q.endswith("_SAR.tif")]
    radar_gallery = [g for g in gallery if g.endswith("_SAR.tif")]
    positives = defaultdict(list)
    for name, ship in zip(gallery, h.ship_ids(gallery), strict=True):
        if ship >= 0:
            positives[ship].append(name)
    groups = {key: [] for key in study.GROUPS}
    for q, ship in zip(radar, h.ship_ids(radar), strict=True):
        sensors = {p.endswith("_SAR.tif") for p in positives[ship] if p != q}
        if sensors:
            key = "both" if len(sensors) == 2 else ("SAR only" if True in sensors else "optical only")
            groups[key].append(q)
    eligible = len(groups["SAR only"]) + len(groups["both"])
    if (eligible, len(radar), len(radar_gallery)) != (33, 88, 190):
        raise ValueError("Unexpected official SAR protocol counts")
    protocols["SAR → SAR"] = (radar, radar_gallery)
    protocols[study.MIXED] = (radar, gallery)
    for key, names in groups.items():
        if names:
            protocols[f"{study.MIXED} ({key})"] = (names, gallery)
    if any(n not in pixels for sides in protocols.values() for side in sides for n in side):
        raise ValueError("Missing test image")
    return fit, pixels, {"official_test": (protocols, len(radar), eligible)}


def evaluate_condition(folder, encoder, condition):
    torch.set_num_threads(4)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    fit, pixels, plans = load_split()
    transform = h.PREPROCESS
    cache = {id(im): transform(im) for im in pixels.values()}
    h.PREPROCESS = lambda im: cache[id(im)]
    try:
        if condition == "frozen_dinov3":
            model = h.ReIDModel(base.LOCAL, "dinov3_small", 1)
            model.projection = torch.nn.Identity()
            model.requires_grad_(False)
            rows = study.geometry.evaluate_splits(model, plans, pixels, 0)
            output = folder / condition
            output.mkdir(exist_ok=True)
            h.save_scores(output / "retrieval.csv", rows)
            return [dict(condition=condition, **r) for r in rows]
        if condition == "sar_only":
            fit = fit[fit.sar]
        build = partial(study.stems.GeometryStem, training_geometry=geometry_values(pixels, fit.name))
        return study.geometry.fit_model(folder, condition, fit, pixels, encoder, plans,
                                        120, EPOCHS[condition], build_model=build,
                                        save_milestone_weights=True)
    finally:
        h.PREPROCESS = transform


def main(check_only):
    encoder, sha = study.stems.encoder_artifact()
    archive = h.file_sha256(base.LOCAL / "HOSS.zip")
    if archive != study.stems.HOSS_SHA256:
        raise ValueError("Unexpected HOSS archive")
    config = dict(encoder=sha, archive=archive, epochs=EPOCHS, seed=base.SEED, ships=base.SHIPS,
                  lr=base.LR, momentum=.9, weight_decay=.0001,
                  dino=h.file_sha256(base.LOCAL / "dinov3-small/model.safetensors"),
                  sources=[h.file_sha256(Path(p)) for p in (__file__, study.__file__, study.stems.__file__,
                           study.stems.sensors.__file__, study.geometry.__file__, h.__file__, h.retrieval.__file__)])
    fit, _, plans = load_split()
    protocols, total, eligible = plans["official_test"]
    print(f"Verified {fit.ship.nunique()} training ships, 176 test ships, "
          f"{eligible}/{total} eligible SAR queries, gallery {len(protocols['SAR → SAR'][1])}.", flush=True)
    if check_only:
        return
    folder = OUT / h.fingerprint(config)[:16]
    folder.mkdir(exist_ok=True)
    h.save_json(folder / "config.json", config)
    print(f"Official results: {folder}", flush=True)
    with ProcessPoolExecutor(3) as pool:
        rows = [r for result in pool.map(partial(evaluate_condition, folder, encoder), EPOCHS) for r in result]
    h.save_scores(folder / "official_retrieval.csv", rows)
    frame = pd.DataFrame(rows)
    cross = frame[frame.protocol.isin(study.stems.CROSS)]
    means = cross.groupby(["condition", "epoch"]).mAP.mean().rename("mean_cross_sensor_map")
    h.save_scores(folder / "official_summary.csv", means.reset_index().to_dict("records"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.check_only:
        main(True)
    else:
        OUT.mkdir(exist_ok=True)
        with FileLock(str(OUT / "run.lock"), timeout=0):
            main(False)
