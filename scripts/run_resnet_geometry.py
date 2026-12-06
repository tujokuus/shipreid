"""Compare pixels alone with pixels plus native crop geometry on one fixed HOSS split."""
import argparse
from pathlib import Path

import torch
from filelock import FileLock
from torch import nn
from torch.nn import functional as F

import compare_training_sar as comparison
import run_official_resnet_baseline as base
from prepare_resnet_encoder import HOSS_SHA256, encoder_artifact
from shipreid import hoss_training as h


OUT = base.LOCAL / "resnet_geometry"


def geometry_values(pixels, names):
    values = []
    for name in names:
        width, height = pixels[name].size
        scale = 1.0 if name.endswith("_SAR.tif") else 0.75
        values.append((width * scale, height * scale, height / width))
    return torch.tensor(values, dtype=torch.float32)


class GeometryResNet(h.ReIDModel):
    def __init__(self, classes, training_geometry):
        super().__init__(base.LOCAL, "resnet18", classes)
        self.register_buffer("geometry_mean", training_geometry.mean(0))
        self.register_buffer("geometry_scale", training_geometry.std(0, unbiased=False).clamp_min(1e-6))
        self.geometry = nn.Sequential(nn.Linear(3, 16), nn.ReLU())
        original = self.projection
        self.projection = nn.Linear(original.in_features + 16, original.out_features, bias=False)
        # Start from identical pixel embeddings so the comparison uses the same initialization.
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.weight[:, :original.in_features].copy_(original.weight)

    def size_features(self, pixels, names, device):
        values = geometry_values(pixels, names).to(device)
        return (values - self.geometry_mean) / self.geometry_scale

    def vectors(self, x, sar, size=None):
        return F.normalize(self.projection(torch.cat((self.encoder(x), self.geometry(size)), dim=1)))

    def loss(self, x, sar, labels, size=None):
        features = self.vectors(x, sar, size)
        return F.cross_entropy(self.classifier(features), labels) + h.triplet(features, labels)


def retrieval_plans(fit, validation):
    plans = {}
    for split, rows in (("train", fit), ("validation", validation)):
        protocols = h.held_out_protocols(rows)
        sar = rows[rows.sar]
        names = sar.name.tolist()
        eligible = int(sar.ship.duplicated(keep=False).sum())
        if eligible:
            protocols["SAR → SAR"] = (names, names)
        plans[split] = protocols, len(names), eligible
    return plans


def evaluate_splits(model, plans, pixels, epoch):
    scores = []
    for split, (protocols, sar_count, eligible) in plans.items():
        metrics = h.evaluate(model, protocols, pixels, "cpu", 8)
        if not eligible:
            metrics.append({"protocol": "SAR → SAR", "candidates": sar_count, "queries": 0,
                            "mAP": None, "Rank-1": None, "Rank-5": None})
        directions = [row for row in metrics if row["protocol"] in ("Optical → SAR", "SAR → Optical")]
        cross_map = sum(row["mAP"] for row in directions) / len(directions)
        print(f"  {split} mean cross-sensor mAP: {cross_map:.2f}%", flush=True)
        for row in metrics:
            gallery = len(protocols[row["protocol"]][1]) if row["protocol"] in protocols else sar_count
            scores.append(dict(epoch=epoch, split=split, gallery=gallery, **row))
    return scores


def fit_model(folder, condition, fit, pixels, encoder, plans, epochs, milestones, *,
              build_model=None, crops_per_sensor=1, save_milestone_weights=False):
    output = folder / condition
    output.mkdir(exist_ok=True)
    torch.manual_seed(base.SEED)
    weights = torch.load(encoder, map_location="cpu", weights_only=True)
    if build_model is not None:
        model = build_model(fit.ship.nunique(), weights)
    elif condition == "geometry":
        model = GeometryResNet(fit.ship.nunique(), geometry_values(pixels, fit.name))
    else:
        model = h.ReIDModel(base.LOCAL, "resnet18", fit.ship.nunique())
    if build_model is None:
        model.encoder.load_state_dict(weights)
    optimizer = torch.optim.SGD(model.parameters(), lr=base.LR, momentum=.9, weight_decay=.0001)
    checkpoint = output / "progress.pt"
    done, losses, scores = 0, [], []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        done, losses, scores = state["epoch"], state["losses"], state["scores"]
    for epoch in range(done + 1, epochs + 1):
        seed = base.SEED + epoch
        torch.manual_seed(seed)
        loss = h.train_epoch(model, fit, pixels, optimizer, "cpu", seed, base.SHIPS,
                             crops_per_sensor=crops_per_sensor)
        losses.append(dict(epoch=epoch, training_loss=loss))
        print(f"{condition} epoch {epoch}/{epochs}, training loss {loss:.4f}", flush=True)
        if epoch in milestones:
            scores.extend(evaluate_splits(model, plans, pixels, epoch))
            if save_milestone_weights:
                h.atomic_write(output / f"epoch-{epoch}.pt", lambda path: torch.save(model.state_dict(), path))
        h.atomic_write(checkpoint, lambda path: torch.save(
            dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scores=scores, losses=losses), path))
        if epoch in milestones:
            h.save_scores(output / "retrieval.csv", scores)
            h.save_scores(output / "training_loss.csv", losses)
    h.save_scores(output / "retrieval.csv", scores)
    h.save_scores(output / "training_loss.csv", losses)
    h.atomic_write(output / "final.pt", lambda path: torch.save(model.state_dict(), path))
    return [dict(condition=condition, **row) for row in scores]


def main(epochs, check_only):
    torch.set_num_threads(4)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    encoder, checksum = encoder_artifact()
    archive = base.LOCAL / "HOSS.zip"
    if h.file_sha256(archive) != HOSS_SHA256:
        raise ValueError("Unexpected HOSS archive")
    rows, arms, folds, manifest = comparison.development_data(archive)
    mask = rows.ship.isin(folds[0])
    fit, validation = rows[~mask], rows[mask]
    if (fit.ship.nunique(), validation.ship.nunique()) != (287, 74):
        raise ValueError("Unexpected fixed development split")
    plans = retrieval_plans(fit, validation)
    for split, (_, total, eligible) in plans.items():
        print(f"{split}: {eligible}/{total} eligible SAR-to-SAR queries; gallery {total}.")
    if check_only:
        return
    milestones = sorted({1, epochs, *(i for i in (10, 20, 36, 60) if i <= epochs)})
    config = dict(encoder=checksum, archive=HOSS_SHA256, epochs=epochs, milestones=milestones,
                  validation_ids=sorted(folds[0]), reserved_test_ids=manifest["reserved_test_ids"],
                  seed=base.SEED, ships=base.SHIPS, learning_rate=base.LR, momentum=.9, weight_decay=.0001,
                  sources=[h.file_sha256(Path(p)) for p in
                           (__file__, h.__file__, h.retrieval.__file__, comparison.__file__)])
    folder = OUT / h.fingerprint(config)[:16]
    # Keep the existing geometry checkpoints addressable after adding the model factory.
    historical = {**config, "sources": [
        "a4ba68bba9598daa30336a74319cb7da33f585808d2cfe1754c8a3f9d9e5ff44",
        "b8c083819700764af7dba33f7a3bf04213a2f4521a987326db6fe4117bfdff51",
        *config["sources"][2:],
    ]}
    previous_folder = OUT / h.fingerprint(historical)[:16]
    if (previous_folder / "config.json").is_file() and not folder.exists():
        config, folder = historical, previous_folder
    folder.mkdir(parents=True, exist_ok=True)
    h.save_json(folder / "config.json", config)
    print(f"Results: {folder}", flush=True)
    pixels = arms["raw"]
    transform = h.PREPROCESS
    cache = {id(image): transform(image) for image in pixels.values()}
    h.PREPROCESS = lambda image: cache[id(image)]
    scores = []
    try:
        for condition in ("pixels", "geometry"):
            scores.extend(fit_model(folder, condition, fit, pixels, encoder, plans, epochs, milestones))
            h.save_scores(folder / "comparison.csv", scores)
    finally:
        h.PREPROCESS = transform


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.check_only:
        main(args.epochs, True)
    else:
        OUT.mkdir(exist_ok=True)
        with FileLock(str(OUT / "run.lock"), timeout=0):
            main(args.epochs, False)
