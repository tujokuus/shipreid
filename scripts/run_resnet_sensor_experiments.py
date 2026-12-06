"""Compare separate sensor stems and two optical/SAR alignment loss weights."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from copy import deepcopy
from functools import partial
from pathlib import Path
from shutil import copyfile

import pandas as pd
import torch
from filelock import FileLock
from torch.nn import functional as F

import run_resnet_geometry as geometry
from prepare_resnet_encoder import HOSS_SHA256, encoder_artifact
from run_resnet_geometry import base, comparison, h


OUT = base.LOCAL / "resnet_sensor_experiments"
CONDITIONS = ("mos_denoise_alignment", "sensor_stem", "alignment_0.1", "alignment_0.5", "pixels")
ALIGNMENT_WEIGHTS = {"alignment_0.1": .1, "alignment_0.5": .5}
MOS_WEIGHT = 2.0
MOS_CROPS_PER_SENSOR = 2
THREADS = 4


class SensorStemResNet(h.ReIDModel):
    def __init__(self, classes, weights):
        super().__init__(base.LOCAL, "resnet18", classes)
        self.encoder.load_state_dict(weights)
        self.sar_conv = deepcopy(self.encoder.conv1)

    def stem_features(self, x, sar):
        optical_idx = torch.where(~sar)[0]
        sar_idx = torch.where(sar)[0]
        parts, positions = [], []
        for indices, convolution in ((optical_idx, self.encoder.conv1), (sar_idx, self.sar_conv)):
            if indices.numel():
                parts.append(convolution(x[indices]))
                positions.append(indices)
        x = torch.cat(parts)[torch.cat(positions).argsort()]
        encoder = self.encoder
        x = encoder.maxpool(encoder.relu(encoder.bn1(x)))
        x = encoder.layer4(encoder.layer3(encoder.layer2(encoder.layer1(x))))
        return encoder.avgpool(x).flatten(1)

    def vectors(self, x, sar, size=None):
        return F.normalize(self.projection(self.stem_features(x, sar)))


def alignment_loss(features, sar, labels):
    paired = (labels[:, None] == labels[None, :]) & (~sar[:, None] & sar[None, :])
    distances = torch.cdist(features, features).square()
    return (distances * paired).sum() / paired.sum().clamp_min(1)


class AlignmentResNet(h.ReIDModel):
    def __init__(self, classes, weights, weight):
        super().__init__(base.LOCAL, "resnet18", classes)
        self.encoder.load_state_dict(weights)
        self.alignment_weight = weight

    def alignment(self, features, sar, labels):
        return alignment_loss(features, sar, labels)

    def loss(self, x, sar, labels, size=None):
        features = self.vectors(x, sar, size)
        return (F.cross_entropy(self.classifier(features), labels) + h.triplet(features, labels)
                + self.alignment_weight * self.alignment(features, sar, labels))


def classwise_alignment_loss(features, sar, labels):
    """MOS Eq. 12 using per-identity means and population variances."""
    penalties = []
    for label in labels.unique():
        same = labels == label
        optical = features[same & ~sar]
        radar = features[same & sar]
        if optical.numel() and radar.numel():
            optical_var, optical_mean = torch.var_mean(optical, dim=0, unbiased=False)
            radar_var, radar_mean = torch.var_mean(radar, dim=0, unbiased=False)
            penalties.append((optical_mean - radar_mean).square().sum()
                             + (optical_var - radar_var).square().sum())
    return torch.stack(penalties).mean() if penalties else features.sum() * 0


class MOSAlignmentResNet(AlignmentResNet):
    def alignment(self, features, sar, labels):
        return classwise_alignment_loss(features, sar, labels)


def load_split():
    rows, arms, folds, manifest = comparison.development_data(base.LOCAL / "HOSS.zip")
    in_validation = rows.ship.isin(folds[0])
    fit, validation = rows[~in_validation], rows[in_validation]
    if (fit.ship.nunique(), validation.ship.nunique()) != (287, 74):
        raise ValueError("Unexpected fixed development split")
    return fit, validation, arms, manifest


def run_condition(folder, condition, encoder, epochs, milestones):
    torch.set_num_threads(THREADS)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    fit, validation, arms, _ = load_split()
    mos = condition == "mos_denoise_alignment"
    pixels = arms["mos" if mos else "raw"]
    plans = geometry.retrieval_plans(fit, validation)
    transform = h.PREPROCESS
    cache = {id(image): transform(image) for image in pixels.values()}
    h.PREPROCESS = lambda image: cache[id(image)]
    factories = {"sensor_stem": SensorStemResNet,
                 "mos_denoise_alignment": partial(MOSAlignmentResNet, weight=MOS_WEIGHT),
                 **{name: partial(AlignmentResNet, weight=weight) for name, weight in ALIGNMENT_WEIGHTS.items()}}
    try:
        with (folder / f"{condition}.log").open(
            "a", encoding="utf-8", buffering=1
        ) as stream, redirect_stdout(stream):
            return geometry.fit_model(folder, condition, fit, pixels, encoder, plans, epochs,
                                      milestones, build_model=factories.get(condition),
                                      crops_per_sensor=MOS_CROPS_PER_SENSOR if mos else 1)
    finally:
        h.PREPROCESS = transform


def saved_control(config):
    matching = ("archive", "encoder", "validation_ids", "seed", "ships", "learning_rate",
                "momentum", "weight_decay")
    for path in sorted(geometry.OUT.glob("*/config.json")):
        source = json.loads(path.read_text(encoding="utf-8"))
        if any(source.get(key) != config[key] for key in matching):
            continue
        if source["epochs"] != 90 or config["epochs"] < 90:
            continue
        output = path.parent / "pixels"
        scores, checkpoint = output / "retrieval.csv", output / "progress.pt"
        if not (scores.is_file() and checkpoint.is_file() and (output / "final.pt").is_file()):
            continue
        rows = pd.read_csv(scores)
        required = {epoch for epoch in config["milestones"] if epoch <= 90}
        if not required.issubset(rows.epoch):
            continue
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["epoch"] == 90:
            print(f"Pixels-only control is ready to resume from: {checkpoint}", flush=True)
            return checkpoint
    print("No matching control checkpoint found. The pixels-only fit will start from epoch 1.", flush=True)
    return None


def main(epochs, workers, check_only):
    encoder, checksum = encoder_artifact()
    if h.file_sha256(base.LOCAL / "HOSS.zip") != HOSS_SHA256:
        raise ValueError("Unexpected HOSS archive")
    _, _, _, manifest = load_split()
    milestones = sorted({1, epochs, *(i for i in (10, 20, 36, 60, 90) if i <= epochs)})
    config = dict(encoder=checksum, archive=HOSS_SHA256, epochs=epochs, milestones=milestones,
                  validation_ids=manifest["held_out_training_ids"][0],
                  reserved_test_ids=manifest["reserved_test_ids"], seed=base.SEED,
                  ships=base.SHIPS, learning_rate=base.LR, momentum=.9, weight_decay=.0001,
                  threads=THREADS, alignment_weights=ALIGNMENT_WEIGHTS,
                  mos_weight=MOS_WEIGHT, mos_crops_per_sensor=MOS_CROPS_PER_SENSOR,
                  sources=[h.file_sha256(Path(p)) for p in
                           (__file__, geometry.__file__, comparison.__file__, h.__file__, h.retrieval.__file__)])
    print(f"Verified split: 287 training, 74 validation, 176 official test ships reserved.")
    control = saved_control(config)
    if check_only:
        return
    folder = OUT / h.fingerprint(config)[:16]
    folder.mkdir(parents=True, exist_ok=True)
    h.save_json(folder / "config.json", config)
    if control:
        progress = folder / "pixels" / "progress.pt"
        progress.parent.mkdir(exist_ok=True)
        if not progress.exists():
            h.atomic_write(progress, lambda path: copyfile(control, path))
    scores = []
    print(f"{len(CONDITIONS)} fits, {workers} workers, {THREADS} threads per worker. Results: {folder}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(run_condition, folder, condition, encoder, epochs, milestones): condition
                for condition in CONDITIONS}
        for job in as_completed(jobs):
            scores.extend(job.result())
            h.save_scores(folder / "comparison.csv", scores)
            print(f"Completed {jobs[job]}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.check_only:
        main(args.epochs, args.workers, True)
    else:
        OUT.mkdir(exist_ok=True)
        with FileLock(str(OUT / "run.lock"), timeout=0):
            main(args.epochs, args.workers, False)
