"""Fit the fixed 8-pair ResNet baseline and score the official HOSS benchmark."""
import argparse
import json
import sys
from pathlib import Path

import torch
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shipreid import hoss_training as h


LOCAL = ROOT / ".local"
OUT = LOCAL / "official_resnet_baseline"
WEIGHTS = LOCAL / "four_model_runs/pair_pretraining/resnet18-b57ebf124266-133d54d900ee-42-8.pt"
EXPECTED_SHA = "afe08b99f7e827d2b658f2dae262a4f18d704ee87ce8fcd395f114f3d5ea2d96"
SEED, SHIPS, LR = 42, 8, .01


def refit(folder, train, pixels, epochs):
    torch.manual_seed(SEED)
    model = h.ReIDModel(LOCAL, "resnet18", train.ship.nunique())
    model.encoder.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    optimizer = torch.optim.SGD(model.parameters(), lr=LR, momentum=.9, weight_decay=.0001)
    progress = folder / "progress.pt"
    done = 0
    if progress.is_file():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        done = state["epoch"]
        del state
    for epoch in range(done + 1, epochs + 1):
        torch.manual_seed(SEED + epoch)
        loss = h.train_epoch(model, train, pixels, optimizer, "cpu", SEED + epoch, SHIPS)
        h.atomic_write(progress, lambda p: torch.save(dict(epoch=epoch, model=model.state_dict(),
                                                           optimizer=optimizer.state_dict()), p))
        print(f"Full refit: saved epoch {epoch}/{epochs}, loss {loss:.4f}", flush=True)
    return model


def main(check_only):
    torch.set_num_threads(4)
    torch.hub.set_dir(str(LOCAL / "torch/hub"))
    archive = LOCAL / "HOSS.zip"
    if h.file_sha256(WEIGHTS) != EXPECTED_SHA:
        raise ValueError("Expected the original 8-pair, one-epoch pretraining checkpoint")
    rows, pixels, excluded, official = h.read_hoss(archive)
    train = rows[rows.official_train]
    val = h.id_folds(train, SEED)[0]
    if len(train) != 1062 or train.ship.nunique() != 361 or (train.ship < 0).any():
        raise ValueError("Unexpected official training pool")
    for queries, gallery in official.values():
        names = set(queries + gallery)
        if names - pixels.keys() or set(train.ship).intersection(h.ship_ids(names)):
            raise ValueError("Invalid or overlapping official evaluation split")
    print(f"Official split: {len(train)} usable training images; {361-len(val)} fitting and "
          f"{len(val)} validation identities; final refit on 361. Excluded crops: {len(excluded)}.")
    for protocol, (queries, gallery) in official.items():
        print(f"{protocol}: {len(queries)} queries, {len(gallery)} gallery images")
    if check_only:
        return
    archive_hash = h.file_sha256(archive)
    # Empty evaluation protocols keep official test retrieval out of epoch selection.
    selection = h.run_split(OUT, "resnet18", "official-selection", train, {}, pixels,
                            epochs=60, seed=SEED, device="cpu", ships_per_batch=SHIPS,
                            learning_rate=LR, data_hash=archive_hash, pretrained_encoder=WEIGHTS, patience=10)
    epochs = selection["best_epoch"]
    config = dict(selection=selection["run_dir"], refit_epochs=epochs, seed=SEED, learning_rate=LR,
                  ships_per_batch=SHIPS, training_ids=sorted(map(int, train.ship.unique())),
                  pair_weights=EXPECTED_SHA, archive=archive_hash, protocols=h.fingerprint(official),
                  runner=h.file_sha256(Path(__file__)), evaluator=h.EVALUATOR_SOURCE)
    folder = OUT / f"refit-{h.fingerprint(config)[:16]}"
    folder.mkdir(exist_ok=True)
    print(f"Selected epoch {epochs} by training-side validation. Results directory: {folder}", flush=True)
    weights = folder / "final.pt"
    result = folder / "result.json"
    saved = json.loads(result.read_text(encoding="utf-8")) if result.exists() else {}
    if saved.get("config") == config and weights.exists() and h.file_sha256(weights) == saved["weights_sha256"]:
        metrics = saved["metrics"]
    else:
        model = refit(folder, train, pixels, epochs)
        h.atomic_write(weights, lambda p: torch.save(model.state_dict(), p))
        metrics = h.evaluate(model, official, pixels, "cpu", 8)
        h.save_json(result, dict(config=config, metrics=metrics, weights_sha256=h.file_sha256(weights)))
    h.save_scores(folder / "metrics.csv", metrics)
    (folder / "progress.pt").unlink(missing_ok=True)
    for row in metrics:
        print(f"{row['protocol']}: mAP {row['mAP']:.2f}%, Rank-1 {row['Rank-1']:.2f}% "
              f"({row['queries']} scored queries)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify data and weights without training")
    args = parser.parse_args()
    if args.check_only:
        main(True)
    else:
        OUT.mkdir(exist_ok=True)
        with FileLock(str(OUT / "baseline.lock"), timeout=0):
            main(False)
