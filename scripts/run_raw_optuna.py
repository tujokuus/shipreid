"""Parallel ResNet-18 fine-tuning study on the five official-training folds."""
import json
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from statistics import mean

import optuna
import torch
from filelock import FileLock
from optuna.distributions import FloatDistribution
from optuna.trial import TrialState

import compare_training_sar as comparison
import run_official_resnet_baseline as base
from shipreid import hoss_training as h


REFERENCE = comparison.OUT / "5026a3731f7609b0"
OUT = base.LOCAL / "raw_finetuning_optuna"
SEARCH = {"learning_rate": FloatDistribution(.002, .025, log=True),
          "weight_decay": FloatDistribution(.00001, .001, log=True),
          "momentum": FloatDistribution(.80, .95)}
BASELINE = dict(learning_rate=.01, weight_decay=.0001, momentum=.9)
TOTAL, WORKERS = 10, 3


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fold_score(metrics):
    by_name = {r["protocol"]: r for r in metrics}
    directions = [by_name[name] for name in ("Optical → SAR", "SAR → Optical")]
    if any(r["queries"] < 1 or not 0 <= r["mAP"] <= 100 for r in directions):
        raise ValueError("Invalid cross-sensor retrieval score")
    return mean(r["mAP"] for r in directions)


def initialize():
    global rows, folds, pixels
    torch.set_num_threads(4)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    rows, arms, folds, split = comparison.development_data(base.LOCAL / "HOSS.zip")
    if split != read(REFERENCE / "manifest.json")["manifest"]:
        raise ValueError("Development identities differ from the baseline")
    pixels = arms["raw"]
    transform = h.PREPROCESS
    cache = {id(image): transform(image) for image in pixels.values()}
    sample = next(iter(pixels.values()))
    if not torch.equal(cache[id(sample)], transform(sample)):
        raise ValueError("Input cache failed verification")
    h.PREPROCESS = lambda image: cache[id(image)]


def fit_fold(folder, fit, validation, params):
    torch.manual_seed(base.SEED)
    model = h.ReIDModel(base.LOCAL, "resnet18", fit.ship.nunique())
    model.encoder.load_state_dict(torch.load(base.WEIGHTS, map_location="cpu", weights_only=True))
    optimizer = torch.optim.SGD(model.parameters(), lr=params["learning_rate"],
                                momentum=params["momentum"], weight_decay=params["weight_decay"])
    checkpoint = folder / "progress.pt"
    completed = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        completed = state["epoch"]
        del state
    for epoch in range(completed + 1, comparison.EPOCHS + 1):
        seed = base.SEED + epoch
        torch.manual_seed(seed)
        loss = h.train_epoch(model, fit, pixels, optimizer, "cpu", seed, base.SHIPS)
        h.atomic_write(checkpoint, lambda p: torch.save(dict(epoch=epoch, model=model.state_dict(),
                                                             optimizer=optimizer.state_dict()), p))
        print(f"{datetime.now():%H:%M:%S} {folder.name} saved epoch {epoch}/36, loss {loss:.4f}", flush=True)
    metrics = h.evaluate(model, h.held_out_protocols(validation), pixels, "cpu", 8)
    h.atomic_write(folder / "final.pt", lambda p: torch.save(model.state_dict(), p))
    h.save_json(folder / "result.json", metrics)
    checkpoint.unlink()
    return metrics


def run_trial(number, params):
    folder = OUT / f"trial-{number:02d}"
    folder.mkdir(exist_ok=True)
    with FileLock(str(folder / "worker.lock")), (folder / "training.log").open(
            "a", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream):
        print(f"{datetime.now().isoformat()} worker {os.getpid()}, recipe {params}", flush=True)
        saved_params = folder / "recipe.json"
        if saved_params.exists() and read(saved_params) != params:
            raise ValueError("Trial parameters do not match checkpoints")
        h.save_json(saved_params, params)
        scores = []
        for i, held_out in enumerate(folds, 1):
            fold = folder / f"fold-{i}"
            fold.mkdir(exist_ok=True)
            result = fold / "result.json"
            if result.exists():
                metrics = read(result)
            else:
                mask = rows.ship.isin(held_out)
                metrics = fit_fold(fold, rows[~mask], rows[mask], params)
            scores.append(fold_score(metrics))
    return scores


def main():
    reference = read(REFERENCE / "manifest.json")
    sources = [h.file_sha256(Path(m.__file__)) for m in (comparison, base, h, h.retrieval)]
    if (h.fingerprint(reference)[:16] != REFERENCE.name or reference["sources"] != sources
            or h.file_sha256(base.WEIGHTS) != reference["weights"]
            or h.file_sha256(base.LOCAL / "HOSS.zip") != reference["archive"]):
        raise ValueError("Saved baseline provenance differs from the active experiment")
    config = dict(reference=REFERENCE.name, runner=h.file_sha256(Path(__file__)),
                  optuna=optuna.__version__, trials=TOTAL, workers=WORKERS, threads=4)
    if (OUT / "config.json").exists() and read(OUT / "config.json") != config:
        raise ValueError("Study configuration changed; use a separate study directory")
    h.save_json(OUT / "config.json", config)
    study = optuna.create_study(storage=f"sqlite:///{(OUT / 'study.db').as_posix()}",
                                study_name="raw-resnet18", direction="maximize", load_if_exists=True,
                                sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=4,
                                                                  constant_liar=True))
    if not study.trials:
        scores = [fold_score(read(REFERENCE / f"fold-{i}-raw/result.json")) for i in range(1, 6)]
        study.add_trial(optuna.trial.create_trial(params=BASELINE, distributions=SEARCH,
                        value=mean(scores), user_attrs=dict(fold_scores=scores, reused=True)))
    print(f"Baseline {study.trials[0].value:.4f}% from five saved folds", flush=True)
    running = [t for t in study.trials if t.state == TrialState.RUNNING]
    # Parameter suggestions are separate database writes. Replace an interrupted
    # allocation before scheduling any training for that trial.
    for trial in running.copy():
        if set(trial.params) != set(SEARCH):
            study.tell(trial.number, state=TrialState.FAIL)
            running.remove(trial)
    allocated = len(study.get_trials(states=(TrialState.RUNNING, TrialState.COMPLETE)))
    with ProcessPoolExecutor(WORKERS, initializer=initialize) as pool:
        active = {}
        while running or active or allocated < TOTAL:
            while len(active) < WORKERS and (running or allocated < TOTAL):
                if running:
                    trial = running.pop(0)
                else:
                    trial = study.ask(fixed_distributions=SEARCH)
                    allocated += 1
                print(f"Scheduling trial {trial.number}: {trial.params}", flush=True)
                active[pool.submit(run_trial, trial.number, trial.params)] = trial.number
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                number = active.pop(future)
                scores = future.result()
                study.tell(number, mean(scores))
                print(f"Trial {number} complete: {mean(scores):.4f}% across {scores}", flush=True)
                h.save_scores(OUT / "leaderboard.csv",
                              [dict(trial=t.number, mean_map=t.value, **t.params)
                               for t in sorted(study.get_trials(states=(TrialState.COMPLETE,)),
                                               key=lambda t: -t.value)])
    best = study.best_trial
    h.save_json(OUT / "selected_recipe.json", dict(trial=best.number, mean_map=best.value, **best.params))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(OUT / "coordinator.lock"), timeout=0):
        main()
