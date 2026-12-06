"""Compare one epoch of optical/SAR pair pretraining against the completed HOSS folds."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shipreid import hoss_training as h


def prepare_pairs(local):
    parts = {"pretrain_data.zip": "931b19d0b65383d83ba7a1f0f422b6be",
             "pretrain_data.z01": "db01136693b2b2fa6bc6a49d8e104b19"}
    output = local / "pair_comparison_data"
    marker = output / "extracted.json"
    if marker.exists():
        record = json.loads(marker.read_text(encoding="utf-8"))
        count = sum(1 for path in output.glob("*/*") if path.is_file())
        if record.get("source_md5") == parts and count > 0 and count == record.get("images"):
            return output
        print("Extracted image count or source record changed. Restoring from the archives.", flush=True)
    for filename, expected in parts.items():
        with (local / filename).open("rb") as handle:
            if hashlib.file_digest(handle, "md5").hexdigest() != expected:
                raise ValueError(f"Archive checksum mismatch: {filename}")
    output.mkdir(exist_ok=True)
    seven_zip = os.environ.get("SEVEN_ZIP") or shutil.which("7z")
    if not seven_zip:
        program_files = Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        seven_zip = next((str(p) for p in (program_files / "7-Zip/7z.exe",
                         program_files / "Lenovo/Lenovo AI Now/7Zip/7z.exe") if p.is_file()), None)
    if not seven_zip:
        raise RuntimeError("Set SEVEN_ZIP to the path of the 7-Zip executable.")
    print("Verified both Zenodo volumes. Extracting the paired images.", flush=True)
    staging = local / "pair_comparison_extract"
    subprocess.run([seven_zip, "x", "-y", "-bso0", "-bsp0", f"-o{staging}",
                    str(local / "pretrain_data.zip"), "-ir!*_RGB.tif", "-ir!*_RGB.png",
                    "-ir!*_SAR.tif", "-ir!*_SAR.png", "-xr!._*"], check=True)
    images = [p for p in staging.rglob("*") if p.is_file()]
    if not images:
        raise ValueError("No optical/SAR images in the split archive")
    for path in images:
        directory = path.parent.relative_to(staging).as_posix()
        parent = output / hashlib.sha256(directory.encode()).hexdigest()[:16]
        parent.mkdir(exist_ok=True)
        path.replace(parent / path.name)
    h.save_json(marker, {"source_md5": parts, "images": len(images)})
    return output


def main():
    local = ROOT / ".local"
    result_root = local / "four_model_runs"
    references = {}
    for model, run_id in [("resnet18", "all-images-d2614765f075d5a4"),
                          ("transoss", "all-images-0dd5daef5b48ad35")]:
        model_root = result_root / model
        summary = json.loads((model_root / run_id / "result.json").read_text(encoding="utf-8"))
        references[model] = {}
        for folder, checksum in summary["inputs"].items():
            r = json.loads((model_root / folder / "result.json").read_text(encoding="utf-8"))
            if h.file_sha256(model_root / folder / "metrics.csv") != checksum:
                raise ValueError(f"Changed reference metrics: {folder}")
            references[model][r["config"]["split"]] = r
    torch.set_num_threads(4)
    torch.hub.set_dir(str(local / "torch/hub"))
    archive = local / "HOSS.zip"
    rows, pixels, _, _ = h.read_hoss(archive)
    targets = rows[rows.ship >= 0]
    archive_hash = h.file_sha256(archive)
    plans = []
    for i, held_out in enumerate(h.id_folds(targets, 42), 1):
        tag = f"fold-{i}"
        train = targets[~targets.ship.isin(held_out)]
        val = h.id_folds(train, 42)[0]
        protocols = h.held_out_protocols(rows[rows.ship.isin(held_out) | (rows.ship < 0)])
        expected = dict(seed=42, ships_per_batch=4, protocols=h.fingerprint(protocols),
                        evaluator=h.EVALUATOR_SOURCE, data_hash=archive_hash, val_ids=sorted(val),
                        fit_ids=sorted(set(train.ship)-val), training_images=h.fingerprint(train.name.tolist()))
        for model in references:
            config = references[model][tag]["config"]
            if any(config[k] != v for k, v in expected.items()):
                raise ValueError(f"Incompatible reference: {model} {tag}")
        plans.append((tag, train, protocols))
    pair_dir = prepare_pairs(local)
    weights = h.pretrain_resnet(local, pair_dir, "cpu", 42)
    runs = []
    for tag, train, protocols in plans:
        config = references["resnet18"][tag]["config"]
        runs.append(h.run_split(local, "resnet18", tag, train, protocols, pixels, epochs=config["epochs"],
                                seed=42, device="cpu", ships_per_batch=4, learning_rate=config["learning_rate"],
                                data_hash=archive_hash, pretrained_encoder=weights))
    summary = h.save_fold_summary(local, "ResNet-18 + optical/SAR pretraining", runs, len(targets),
                                  int(targets.groupby("ship").sar.transform("nunique").eq(2).sum()))
    comparison = pd.DataFrame(summary)
    for model, records in references.items():
        for protocol in comparison.protocol:
            scores = [next(x for x in r["metrics"] if x["protocol"] == protocol) for r in records.values()]
            for metric in ("mAP", "Rank-1", "Rank-5"):
                baseline = sum(x[metric]*x["queries"] for x in scores)/sum(x["queries"] for x in scores)
                mask = comparison.protocol == protocol
                comparison.loc[mask, f"{metric} delta vs {model} (pp)"] = comparison.loc[mask, metric] - baseline
    key = h.fingerprint({r["run_dir"]: r["metrics_sha256"] for r in runs})[:16]
    path = result_root / "resnet18" / f"all-images-{key}" / "pair_comparison.csv"
    h.save_scores(path, comparison)
    print(comparison.round(2).to_string(index=False), flush=True)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
