"""Refit a frozen ResNet-18 recipe and evaluate the official HOSS test."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

import run_official_resnet_baseline as base
from prepare_resnet_encoder import HOSS_SHA256, encoder_artifact
from shipreid import hoss_training as h


OUT = base.LOCAL / "official_trial33"
RECIPE = dict(trial=33, epochs=60, ships=8, learning_rate=.006897871323580401,
              momentum=.8930283530015323, weight_decay=.0001879587437514402,
              encoder_ratio=1.0, schedule="constant", seed=42)


def main(check_only, recipe=RECIPE, out=OUT):
    torch.set_num_threads(4)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    archive = base.LOCAL / "HOSS.zip"
    encoder, encoder_sha = encoder_artifact()
    model_source = None
    if recipe.get("model") == "sensor_stem":
        from run_resnet_sensor_experiments import SensorStemResNet

        model_source = h.file_sha256(Path(__file__).with_name("run_resnet_sensor_experiments.py"))
    if h.file_sha256(archive) != HOSS_SHA256:
        raise ValueError("Unexpected HOSS archive")
    rows, pixels, _, protocols = h.read_hoss(archive)
    train = rows[rows.official_train]
    queries, gallery = protocols["All-to-all"]
    test_ids = {int(ship) for ship in h.ship_ids(queries + gallery) if ship >= 0}
    if len(train) != 1062 or train.ship.nunique() != 361 or len(test_ids) != 176 or set(train.ship) & test_ids:
        raise ValueError("Unexpected official split")
    sar_queries, sar_gallery = ([n for n in side if n.endswith("_SAR.tif")] for side in (queries, gallery))
    gallery_ids = h.ship_ids(sar_gallery)
    gallery_names = np.asarray(sar_gallery)
    eligible = sum(bool(np.any((gallery_ids == ship) & (gallery_names != name)))
                   for name, ship in zip(sar_queries, h.ship_ids(sar_queries), strict=True))
    if eligible:
        protocols["SAR → SAR"] = (sar_queries, sar_gallery)
    print(f"Verified 361 training ships and 176 official test ships. "
          f"SAR-to-SAR: {eligible}/{len(sar_queries)} eligible queries, gallery {len(sar_gallery)}.",
          flush=True)
    if check_only:
        return
    config = dict(recipe=recipe, weights=encoder_sha, archive=HOSS_SHA256,
                  sources=[h.file_sha256(Path(p)) for p in (__file__, h.__file__, h.retrieval.__file__)])
    if model_source is not None:
        config["sources"].append(model_source)
    folder = out / h.fingerprint(config)[:16]
    historical = out / "b14b5e14271929e2"
    historical_manifest = historical / "config.json"
    if historical_manifest.exists():
        saved = json.loads(historical_manifest.read_text(encoding="utf-8"))
        legacy_source = "03563b1264f62253a18cbf85405a89e9059e566c3f6f6307be330eb2eb556265"
        if saved == {**config, "sources": [legacy_source, *config["sources"][1:]]}:
            config, folder = saved, historical
    folder.mkdir(exist_ok=True)
    h.save_json(folder / "config.json", config)
    print(f"Frozen recipe: {recipe}. Results: {folder}", flush=True)
    if (folder / "result.json").exists():
        return
    torch.manual_seed(recipe["seed"])
    if model_source is not None:
        model = SensorStemResNet(361, torch.load(encoder, map_location="cpu", weights_only=True))
    else:
        model = h.ReIDModel(base.LOCAL, "resnet18", 361)
    optimizer = torch.optim.SGD(model.parameters(), lr=recipe["learning_rate"],
                                momentum=recipe["momentum"], weight_decay=recipe["weight_decay"])
    progress = folder / "progress.pt"
    completed = 0
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed = state["epoch"]
        del state
    elif model_source is None:
        model.encoder.load_state_dict(torch.load(encoder, map_location="cpu", weights_only=True))
    raw_transform = h.PREPROCESS
    cache = {id(image): raw_transform(image) for image in pixels.values()}
    h.PREPROCESS = lambda image: cache[id(image)]
    for epoch in range(completed + 1, recipe["epochs"] + 1):
        seed = recipe["seed"] + epoch
        torch.manual_seed(seed)
        loss = h.train_epoch(model, train, pixels, optimizer, "cpu", seed, recipe["ships"])
        h.atomic_write(progress, lambda path: torch.save(
            dict(epoch=epoch, model=model.state_dict(), optimizer=optimizer.state_dict()), path))
        print(f"Saved epoch {epoch}/{recipe['epochs']}, loss {loss:.4f}", flush=True)
    metrics = h.evaluate(model, protocols, pixels, "cpu", 8)
    if eligible:
        row = next(r for r in metrics if r["protocol"] == "SAR → SAR")
        if row["queries"] != eligible:
            raise ValueError("Unexpected number of eligible SAR queries")
        row["gallery"] = len(sar_gallery)
    else:
        metrics.append({"protocol": "SAR → SAR", "candidates": len(sar_queries), "queries": 0,
                        "gallery": len(sar_gallery), "mAP": None, "Rank-1": None, "Rank-5": None})
    directions = [r["mAP"] for r in metrics if r["protocol"] in ("Optical → SAR", "SAR → Optical")]
    h.atomic_write(folder / "final.pt", lambda path: torch.save(model.state_dict(), path))
    h.save_scores(folder / "metrics.csv", metrics)
    h.save_json(folder / "result.json", dict(config=config, mean_cross_sensor_map=float(np.mean(directions)),
                                              metrics=metrics))
    print("Official evaluation complete.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--recipe", choices=("trial33-60", "original-90", "trial33-120", "sensor-stem-60"),
                        default="trial33-60")
    args = parser.parse_args()
    recipes = {
        "trial33-60": RECIPE,
        "original-90": {**RECIPE, "trial": 0, "epochs": 90, "learning_rate": .01,
                        "momentum": .9, "weight_decay": .0001},
        "trial33-120": {**RECIPE, "epochs": 120},
        "sensor-stem-60": dict(model="sensor_stem", epochs=60, ships=8, learning_rate=.01,
                               momentum=.9, weight_decay=.0001, schedule="constant", seed=42),
    }
    out = OUT if args.recipe == "trial33-60" else base.LOCAL / f"official_{args.recipe}"
    if args.check_only:
        main(True, recipes[args.recipe], out)
    else:
        out.mkdir(exist_ok=True)
        with FileLock(str(out / "refit.lock"), timeout=0):
            main(False, recipes[args.recipe], out)
