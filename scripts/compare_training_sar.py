"""Compare raw and MOS-style SAR on five folds of the official HOSS training set."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from PIL import Image

import run_official_resnet_baseline as baseline
from shipreid import hoss_training as h


OUT = baseline.LOCAL / "training_sar_comparison"
EPOCHS = 36


def denoise(image):
    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("Expected a single-channel SAR intensity image")
    k = values.size // 20
    low = np.partition(values.ravel(), k)[k]
    span = values.max() - low
    gray = np.zeros(values.shape, dtype=np.uint8)
    if span > 0:
        gray = (np.clip((values - low) / span, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(gray).convert("RGB")


def development_data(path):
    raw, mos, excluded = {}, {}, []
    with ZipFile(path) as archive:
        test_names = [n for side in h.evaluation_protocols(archive)["All-to-all"] for n in side]
        reserved = {int(i) for i in h.ship_ids(test_names) if i >= 0}
        members = h.image_members(archive, "HOSS/bounding_box_train")
        ids = set(h.ship_ids(members))
        if len(reserved) != 176 or len(ids) != 361 or min(ids) < 0 or ids & reserved:
            raise ValueError("Official ship identity split failed verification")
        for name in members:
            try:
                raw[name], sar, _, _ = h.decode_crop(archive, name)
            except h.InvalidSARCropError:
                excluded.append(name)
                continue
            if sar:
                with archive.open(name) as handle, Image.open(handle) as image:
                    mos[name] = denoise(image)
            else:
                mos[name] = raw[name]
    rows = pd.DataFrame({"name": list(raw), "ship": h.ship_ids(list(raw))})
    rows["sar"] = rows.name.str.endswith("_SAR.tif")
    folds = h.id_folds(rows, baseline.SEED)
    if len(rows) != 1062 or set.union(*folds) != ids or sum(map(len, folds)) != len(ids):
        raise ValueError("Development folds must cover all usable training ships exactly once")
    manifest = dict(reserved_test_ids=sorted(reserved), excluded=excluded,
                    held_out_training_ids=[sorted(f) for f in folds])
    return rows, {"raw": raw, "mos": mos}, folds, manifest


def main(check_only):
    archive = baseline.LOCAL / "HOSS.zip"
    if h.file_sha256(baseline.WEIGHTS) != baseline.EXPECTED_SHA:
        raise ValueError("Unexpected pretrained weights")
    rows, conditions, folds, manifest = development_data(archive)
    config = dict(manifest=manifest, epochs=EPOCHS, seed=baseline.SEED,
                  ships_per_batch=baseline.SHIPS, learning_rate=baseline.LR,
                  weights=baseline.EXPECTED_SHA, archive=h.file_sha256(archive),
                  sources=[h.file_sha256(Path(p)) for p in (__file__, baseline.__file__,
                                                            h.__file__, h.retrieval.__file__)])
    root = OUT / h.fingerprint(config)[:16]
    root.mkdir(parents=True, exist_ok=True)
    h.save_json(root / "manifest.json", config)
    print(f"Verified 361 development ships and 176 reserved test ships. Results: {root}", flush=True)
    torch.set_num_threads(4)
    torch.hub.set_dir(str(baseline.LOCAL / "torch/hub"))
    paired = []
    for number, held_out in enumerate(folds, 1):
        fit = rows[~rows.ship.isin(held_out)]
        val = rows[rows.ship.isin(held_out)]
        protocols = h.held_out_protocols(val)
        print(f"Fold {number}: {fit.ship.nunique()} fitting ships, {len(held_out)} validation ships",
              flush=True)
        if check_only:
            continue
        scores = {}
        for condition, pixels in conditions.items():
            folder = root / f"fold-{number}-{condition}"
            folder.mkdir(exist_ok=True)
            result = folder / "result.json"
            print(f"Fold {number}, {condition}", flush=True)
            if not result.exists():
                model = baseline.refit(folder, fit, pixels, EPOCHS)
                metrics = h.evaluate(model, protocols, pixels, "cpu", 8)
                h.atomic_write(folder / "final.pt", lambda p: torch.save(model.state_dict(), p))
                h.save_json(result, metrics)
            (folder / "progress.pt").unlink(missing_ok=True)
            scores[condition] = json.loads(result.read_text(encoding="utf-8"))
        for raw, mos in zip(scores["raw"], scores["mos"], strict=True):
            if (raw["protocol"], raw["queries"]) != (mos["protocol"], mos["queries"]):
                raise ValueError("Mismatched paired evaluations")
            for metric in ("mAP", "Rank-1"):
                paired.append(dict(fold=number, protocol=raw["protocol"], queries=raw["queries"],
                                   metric=metric, raw=raw[metric], mos=mos[metric],
                                   difference_pp=mos[metric] - raw[metric]))
        directions = [r for r in paired if r["fold"] == number and r["metric"] == "mAP"
                      and r["protocol"] in ("Optical → SAR", "SAR → Optical")]
        if len(directions) != 2:
            raise ValueError("Expected both cross-sensor directions")
        paired.append(dict(fold=number, protocol="Cross-sensor mean", metric="mAP",
                           queries=sum(r["queries"] for r in directions),
                           **{k: sum(r[k] for r in directions) / 2
                              for k in ("raw", "mos", "difference_pp")}))
        h.save_scores(root / "paired_folds.csv", paired)
    if paired:
        means = pd.DataFrame(paired).groupby(["protocol", "metric"], as_index=False)[
            ["raw", "mos", "difference_pp"]].mean()
        h.save_scores(root / "fold_means.csv", means.to_dict("records"))
        print(means.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Build and verify the split manifest")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "comparison.lock"), timeout=0):
        main(args.check_only)
