"""Verify the historical ResNet-18 encoder or regenerate it from the HOSS pair archives."""
import json

from filelock import FileLock
import torch

import run_official_resnet_baseline as base
from run_resnet_pair_comparison import prepare_pairs
from shipreid import hoss_training as h


GENERATED = base.LOCAL / "resnet18-pair-encoder.pt"
RECORD = GENERATED.with_suffix(".json")
RECIPE = dict(epochs=1, batch_size=8, seed=42, threads=4)
HOSS_SHA256 = "49c9c81d017c7d5a937a8237f4ae92ad4a314ad7bb19eaeb9c4a4c52216d8955"


def encoder_artifact():
    if base.WEIGHTS.is_file():
        path, expected = base.WEIGHTS, base.EXPECTED_SHA
    elif GENERATED.is_file() and RECORD.is_file():
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        if record["recipe"] != RECIPE:
            raise ValueError("Unexpected regenerated encoder recipe")
        path, expected = GENERATED, record["sha256"]
    else:
        raise FileNotFoundError("Run scripts/prepare_resnet_encoder.py after downloading both pretraining volumes.")
    if h.file_sha256(path) != expected:
        raise ValueError(f"Pretrained encoder checksum mismatch: {path}")
    return path, expected


def main():
    base.LOCAL.mkdir(exist_ok=True)
    with FileLock(str(base.LOCAL / "prepare_resnet_encoder.lock"), timeout=0):
        try:
            path, checksum = encoder_artifact()
        except FileNotFoundError:
            torch.set_num_threads(RECIPE["threads"])
            torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
            pairs = prepare_pairs(base.LOCAL)
            path = h.pretrain_resnet(base.LOCAL, pairs, "cpu", RECIPE["seed"], RECIPE["batch_size"])
            weights = torch.load(path, map_location="cpu", weights_only=True)
            h.atomic_write(GENERATED, lambda destination: torch.save(weights, destination))
            checksum = h.file_sha256(GENERATED)
            h.save_json(RECORD, dict(recipe=RECIPE, sha256=checksum, torch=str(torch.__version__)))
            path = GENERATED
        print(f"Verified pretrained encoder: {path}\nSHA-256: {checksum}")


if __name__ == "__main__":
    main()
