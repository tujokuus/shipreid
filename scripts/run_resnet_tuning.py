"""Run validation-selected ResNet learning-rate and batch-size experiments."""
import json
from pathlib import Path

import pandas as pd
import torch
from filelock import FileLock

from run_resnet_pair_comparison import ROOT, h, prepare_pairs


LOCAL = ROOT / ".local"
MODELS = LOCAL / "four_model_runs/resnet18"
OUTPUT = LOCAL / "resnet_tuning"
REFERENCES = {"ImageNet": "all-images-d2614765f075d5a4",
              "Pairs": "all-images-c875b6e1521cad44"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validation_score(run):
    history = run["history"]
    scores = [entry["val_map"] for entry in history]
    cfg = run["config"]
    complete = len(history) == cfg["epochs"] or (
        0 < len(history) < cfg["epochs"] and cfg.get("patience") is not None
        and len(history) - run["best_epoch"] == cfg["patience"])
    if (not complete or not all(torch.isfinite(torch.tensor(scores)))
            or scores.index(max(scores)) + 1 != run["best_epoch"]):
        raise ValueError(f"Invalid validation history in {run['run_dir']}")
    return max(scores)


def export_reports(directory):
    reports = [read(path) for path in sorted(directory.glob("*.json"))]
    h.save_scores(OUTPUT / "validation_choices.csv", [r for report in reports for r in report["choices"]])
    test_rows = []
    for report in reports:
        selected = next(choice for choice in report["choices"] if choice["selected"])
        test_rows.extend(dict(row, best_epoch=selected["best_epoch"],
                              completed_epochs=selected["completed_epochs"])
                         for row in report["tests"])
    tests = pd.DataFrame(test_rows)
    h.save_scores(OUTPUT / "held_out_folds.csv", tests)
    summary = []
    for keys, group in tests.groupby(["stage", "initialization", "protocol"]):
        if len(group) == group.fold.nunique() == 5:
            row = dict(zip(["stage", "initialization", "protocol"], keys))
            row["queries"] = group.queries.sum()
            row["best_epochs_by_fold"] = ", ".join(
                f"{r.fold}={r.best_epoch}" for r in group.sort_values("fold").itertuples())
            for metric in ("mAP", "Rank-1", "Rank-5"):
                row[metric] = (group[metric] * group.queries).sum() / row["queries"]
            summary.append(row)
    if summary:
        h.save_scores(OUTPUT / "five_fold_summary.csv", summary)


def main():
    torch.set_num_threads(4)
    torch.hub.set_dir(str(LOCAL / "torch/hub"))
    archive = LOCAL / "HOSS.zip"
    archive_hash = h.file_sha256(archive)
    rows, pixels, _, _ = h.read_hoss(archive)
    targets = rows[rows.ship >= 0]
    folds = {}
    for number, held in enumerate(h.id_folds(targets, 42), 1):
        train = targets[~targets.ship.isin(held)]
        protocols = h.held_out_protocols(rows[rows.ship.isin(held) | (rows.ship < 0)])
        folds[f"fold-{number}"] = (train, protocols)

    weights = {"ImageNet": None}
    original = {}
    for label, folder in REFERENCES.items():
        for name, digest in read(MODELS / folder / "result.json")["inputs"].items():
            path = MODELS / name
            run = read(path / "result.json")
            cfg = run["config"]
            tag = cfg["split"]
            train, protocols = folds[tag]
            val = h.id_folds(train, 42)[0]
            expected = dict(training_images=h.fingerprint(train.name.tolist()), val_ids=sorted(val),
                            fit_ids=sorted(set(train.ship) - val), protocols=h.fingerprint(protocols),
                            data_hash=archive_hash, evaluator=h.EVALUATOR_SOURCE, seed=42,
                            ships_per_batch=4, epochs=30, learning_rate=.01)
            if (any(cfg[k] != v for k, v in expected.items())
                    or h.file_sha256(path / "metrics.csv") != digest
                    or h.file_sha256(path / "best.pt") != run["weights_sha256"]):
                raise ValueError(f"Incompatible reference {path}")
            if label == "Pairs" and label not in weights:
                weights[label] = next(p for p in (MODELS.parent / "pair_pretraining").glob("*.pt")
                                      if h.file_sha256(p) == cfg["pair_weights"])
            if cfg["pair_weights"] != (h.file_sha256(weights[label]) if weights[label] else None):
                raise ValueError(f"Unexpected initialization in {path}")
            original[label, tag] = run

    reports = OUTPUT / "reports"
    reports.mkdir(exist_ok=True)

    def fit(label, tag, lr, ships=4, epochs=30, patience=None):
        print(f"Training {label}, {tag}, lr={lr}, ships/batch={ships}, epochs={epochs}", flush=True)
        # Empty retrieval protocols keep the outer test images out of candidate evaluation.
        return h.run_split(LOCAL, "resnet18", tag, folds[tag][0], {}, pixels, epochs=epochs,
                           seed=42, device="cpu", ships_per_batch=ships, learning_rate=lr,
                           data_hash=archive_hash, pretrained_encoder=weights[label], patience=patience)

    def report(stage, label, tag, candidates):
        winner = max(candidates, key=validation_score)
        choices = []
        for run in candidates:
            cfg = run["config"]
            choices.append(dict(stage=stage, initialization=label, fold=tag, lr=cfg["learning_rate"],
                                ships_per_batch=cfg["ships_per_batch"], epochs=cfg["epochs"],
                                completed_epochs=len(run["history"]), patience=cfg.get("patience"),
                                best_epoch=run["best_epoch"], validation_mAP=validation_score(run),
                                selected=run is winner, run_dir=run["run_dir"]))
            choice = choices[-1]
            print(f"{stage} | {label} | {tag} | lr={choice['lr']} | "
                  f"{choice['ships_per_batch']} ships/batch | "
                  f"best validation epoch {choice['best_epoch']} of {choice['completed_epochs']} completed | "
                  f"mean cross-sensor validation mAP {choice['validation_mAP']:.2f}%"
                  + (" | selected for held-out evaluation" if choice["selected"] else ""), flush=True)
        signature = h.fingerprint([choices, winner["weights_sha256"], h.EVALUATOR_SOURCE,
                                   archive_hash, folds[tag][1]])
        path = reports / f"{stage}-{label}-{tag}.json"
        if path.is_file() and read(path).get("signature") == signature:
            export_reports(reports)
            return winner
        model = h.ReIDModel(LOCAL, "resnet18", len(winner["config"]["fit_ids"]))
        model.load_state_dict(torch.load(MODELS / winner["run_dir"] / "best.pt",
                                         map_location="cpu", weights_only=True))
        tests = [dict(stage=stage, initialization=label, fold=tag, run_dir=winner["run_dir"], **row)
                 for row in h.evaluate(model, folds[tag][1], pixels, "cpu", 8)]
        h.save_json(path, dict(signature=signature, choices=choices, tests=tests))
        export_reports(reports)
        return winner

    selected = {}
    for label in REFERENCES:
        for tag in folds:
            baseline = original[label, tag]
            candidates = [fit(label, tag, lr) for lr in (.001, .003)]
            if baseline["config"]["source"] != h.TRAINING_SOURCE:
                baseline = fit(label, tag, .01)
            candidates.insert(0, baseline)
            selected[label, tag] = report("Learning rate", label, tag, candidates)

    for label in REFERENCES:
        for tag in folds:
            baseline = selected[label, tag]
            lr = baseline["config"]["learning_rate"]
            candidates = [fit(label, tag, lr, ships=ships, epochs=60, patience=10)
                          for ships in (4, 8)]
            report("Fine-tuning batch", label, tag, candidates)

    weights["Pairs (16)"] = h.pretrain_resnet(LOCAL, prepare_pairs(LOCAL), "cpu", 42, batch_size=16)
    for tag in folds:
        lr = selected["Pairs", tag]["config"]["learning_rate"]
        report("Pretraining batch", "Pairs (16)", tag, [fit("Pairs (16)", tag, lr)])
    print("Completed all stages.", flush=True)


if __name__ == "__main__":
    OUTPUT.mkdir(exist_ok=True)
    with FileLock(str(OUTPUT / "experiment.lock"), timeout=0):
        main()
