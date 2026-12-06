"""Screen ResNet-18 recipes on one development split, then confirm on five folds."""
import argparse
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from statistics import mean

import optuna
import torch
from filelock import FileLock
from optuna.distributions import CategoricalDistribution, FloatDistribution
from optuna.trial import TrialState

from prepare_resnet_encoder import HOSS_SHA256, encoder_artifact
from run_raw_optuna import base, comparison, fold_score, h, read


OUT = base.LOCAL / "raw_optuna_screening"
BASELINE = dict(ships=8, head_lr=.01, encoder_ratio=1.0,
                momentum=.9, weight_decay=.0001, schedule="constant")
SEARCH = dict(ships=CategoricalDistribution([4, 8, 16]),
              head_lr=FloatDistribution(.002, .025, log=True),
              encoder_ratio=CategoricalDistribution([.1, .3, 1.0]),
              momentum=FloatDistribution(.80, .95),
              weight_decay=FloatDistribution(.00001, .001, log=True),
              schedule=CategoricalDistribution(["constant", "cosine"]))
MILESTONES = (20, 40, 60)
WORKERS, THREADS, TRIALS = 3, 4, 40


def initialize(encoder_path):
    global rows, folds, pixels, encoder
    torch.set_num_threads(THREADS)
    torch.hub.set_dir(str(base.LOCAL / "torch/hub"))
    rows, arms, folds, _ = comparison.development_data(base.LOCAL / "HOSS.zip")
    pixels = arms["raw"]
    encoder = torch.load(encoder_path, map_location="cpu", weights_only=True)
    transform = h.PREPROCESS
    cache = {id(image): transform(image) for image in pixels.values()}
    h.PREPROCESS = lambda image: cache[id(image)]


def protocols_for(validation):
    protocols = h.held_out_protocols(validation)
    sar = validation[validation.sar]
    names = sar.name.tolist()
    eligible = int(sar.ship.duplicated(keep=False).sum())
    if eligible:
        protocols["SAR → SAR"] = (names, names)
    return protocols, len(names), eligible


def run_segment(root, trial, params, fold, target, epoch_budget=MILESTONES[-1]):
    folder = Path(root) / f"trial-{trial:02d}" / f"fold-{fold + 1}"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "worker.lock"), timeout=0), (
        folder / "training.log"
    ).open("a", encoding="utf-8", buffering=1) as stream, redirect_stdout(stream):
        return train_segment(folder, params, fold, target, epoch_budget)


def train_segment(folder, params, fold, target, epoch_budget=MILESTONES[-1]):
    result = folder / f"epoch-{target:02d}.json"
    if result.exists():
        return read(result)
    validation_mask = rows.ship.isin(folds[fold])
    fit, validation = rows[~validation_mask], rows[validation_mask]
    torch.manual_seed(base.SEED)
    model = h.ReIDModel(base.LOCAL, "resnet18", fit.ship.nunique())
    optimizer = torch.optim.SGD([
        dict(params=model.encoder.parameters(), lr=params["head_lr"] * params["encoder_ratio"]),
        dict(params=[*model.projection.parameters(), *model.classifier.parameters()]),
    ], lr=params["head_lr"], momentum=params["momentum"], weight_decay=params["weight_decay"])
    scheduler = None
    if params["schedule"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epoch_budget)
    checkpoint = folder / "progress.pt"
    completed = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["recipe"] != params or state["epoch"] > target:
            raise ValueError(f"Checkpoint does not match requested recipe or epoch in {folder}")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if scheduler is not None:
            scheduler.load_state_dict(state["scheduler"])
        completed = state["epoch"]
        del state
    else:
        model.encoder.load_state_dict(encoder)
    for epoch in range(completed + 1, target + 1):
        seed = base.SEED + epoch
        torch.manual_seed(seed)
        loss = h.train_epoch(model, fit, pixels, optimizer, "cpu", seed, params["ships"])
        if scheduler is not None:
            scheduler.step()
        h.atomic_write(checkpoint, lambda path: torch.save(
            dict(epoch=epoch, recipe=params, model=model.state_dict(), optimizer=optimizer.state_dict(),
                 scheduler=scheduler.state_dict() if scheduler is not None else None), path))
        print(f"{datetime.now():%H:%M:%S} Saved epoch {epoch}/{epoch_budget}, loss {loss:.4f}")
    protocols, sar_count, eligible = protocols_for(validation)
    metrics = h.evaluate(model, protocols, pixels, "cpu", 8)
    if eligible:
        same_sensor = next(row for row in metrics if row["protocol"] == "SAR → SAR")
        if same_sensor["queries"] != eligible:
            raise ValueError("Unexpected number of eligible SAR queries")
        same_sensor["gallery"] = sar_count
    else:
        metrics.append({"protocol": "SAR → SAR", "candidates": sar_count, "queries": 0,
                        "gallery": sar_count, "mAP": None, "Rank-1": None, "Rank-5": None})
    h.save_json(result, metrics)
    return metrics


def create_study():
    storage = f"sqlite:///{(OUT / 'study.db').as_posix()}"
    existing = optuna.create_study(storage=storage, study_name="screen",
                                   direction="maximize", load_if_exists=True)
    return optuna.load_study(storage=storage, study_name="screen",
                            sampler=optuna.samplers.TPESampler(seed=42 + len(existing.trials),
                                                               constant_liar=True),
                            pruner=optuna.pruners.MedianPruner(
                                n_startup_trials=3, n_warmup_steps=MILESTONES[0], n_min_trials=3))


def submit_stage(pool, active, trial, target):
    print(f"Trial {trial.number} scheduled through epoch {target}: {trial.params}", flush=True)
    job = pool.submit(run_segment, OUT, trial.number, trial.params, 0, target)
    active[job] = trial, target


def screen(study, pool):
    if not study.trials:
        study.enqueue_trial(BASELINE, user_attrs={"baseline": True})
    running = []
    for frozen in study.get_trials(states=(TrialState.RUNNING,)):
        if set(frozen.params) == set(SEARCH):
            running.append(optuna.trial.Trial(study, frozen._trial_id))
        else:
            study.tell(frozen.number, state=TrialState.FAIL)
            if frozen.user_attrs.get("baseline"):
                study.enqueue_trial(BASELINE, user_attrs={"baseline": True})
    allocated = len(study.get_trials(states=(TrialState.RUNNING, TrialState.COMPLETE, TrialState.PRUNED)))
    active = {}
    while running or active or allocated < TRIALS:
        while len(active) < WORKERS and (running or allocated < TRIALS):
            if running:
                trial = running.pop(0)
            else:
                trial = study.ask(fixed_distributions=SEARCH)
                allocated += 1
            submit_stage(pool, active, trial, trial.user_attrs.get("next_epoch", MILESTONES[0]))
        done, _ = wait(active, return_when=FIRST_COMPLETED)
        for job in done:
            trial, target = active.pop(job)
            score = fold_score(job.result())
            trial.report(score, target)
            if target == MILESTONES[-1]:
                study.tell(trial, score)
                state = "complete"
            elif not trial.user_attrs.get("baseline") and trial.should_prune():
                study.tell(trial, state=TrialState.PRUNED)
                state = "pruned"
            else:
                next_epoch = MILESTONES[MILESTONES.index(target) + 1]
                trial.set_user_attr("next_epoch", next_epoch)
                submit_stage(pool, active, trial, next_epoch)
                state = "promoted"
            print(f"Trial {trial.number}, epoch {target}: mAP {score:.2f}%, {state}", flush=True)
            if state == "complete":
                save_screening_leaderboard(study)
    save_screening_leaderboard(study)


def save_screening_leaderboard(study):
    completed = study.get_trials(states=(TrialState.COMPLETE,))
    ranked = sorted(completed, key=lambda trial: (-trial.value, trial.number))
    h.save_scores(OUT / "screening_leaderboard.csv", [
        dict(trial=t.number, mean_map=t.value, baseline=t.user_attrs.get("baseline", False), **t.params)
        for t in ranked])


def confirm(study, pool):
    terminal = study.get_trials(states=(TrialState.COMPLETE, TrialState.PRUNED))
    if len(terminal) != TRIALS:
        raise ValueError("Finish screening before confirming recipes")
    completed = sorted((t for t in terminal if t.state == TrialState.COMPLETE),
                       key=lambda t: (-t.value, t.number))
    baseline = next(t for t in completed if t.user_attrs.get("baseline"))
    finalists = [t for t in completed if t.params != BASELINE][:2] + [baseline]
    jobs = {t.number: [pool.submit(run_segment, OUT, t.number, t.params, fold, MILESTONES[-1])
                       for fold in range(5)] for t in finalists}
    scores = []
    for trial in finalists:
        metrics = [job.result() for job in jobs[trial.number]]
        for fold, rows in enumerate(metrics, 1):
            scores.extend(dict(trial=trial.number, fold=fold, **row) for row in rows)
        h.save_scores(OUT / "confirmation_folds.csv", scores)
    ranking = sorted([
        dict(trial=t.number, mean_map=mean(fold_score(job.result()) for job in jobs[t.number]), **t.params)
        for t in finalists], key=lambda row: (-row["mean_map"], row["trial"]))
    h.save_scores(OUT / "confirmation_leaderboard.csv", ranking)
    h.save_json(OUT / "selected_recipe.json", {
        **ranking[0], "epochs": MILESTONES[-1], "seed": base.SEED})


def main(mode):
    encoder_path, encoder_sha = encoder_artifact()
    if h.file_sha256(base.LOCAL / "HOSS.zip") != HOSS_SHA256:
        raise ValueError("Expected the published HOSS archive used for the development splits")
    config = dict(archive=HOSS_SHA256, encoder=encoder_sha, optuna=optuna.__version__, trials=TRIALS,
                  milestones=list(MILESTONES), workers=WORKERS, threads=THREADS,
                  baseline=BASELINE, sources=[
                      h.file_sha256(Path(path)) for path in
                      (__file__, comparison.__file__, base.__file__, h.__file__,
                       h.retrieval.__file__)])
    if mode == "check":
        rows, _, folds, _ = comparison.development_data(base.LOCAL / "HOSS.zip")
        for i, ids in enumerate(folds, 1):
            _, total, eligible = protocols_for(rows[rows.ship.isin(ids)])
            print(f"Fold {i}: {len(ids)} ships, {eligible}/{total} eligible SAR-to-SAR queries")
        return
    config_path = OUT / "config.json"
    if config_path.exists():
        saved = read(config_path)
        if saved != config:
            # The first published study predates the standalone artifact setup.
            historical = dict(config)
            del historical["archive"], historical["encoder"]
            historical["reference"] = "5026a3731f7609b0"
            historical["sources"] = [
                "30bf7a61e36de17bf6f2ecb50028c3558c2ab487c5edd30d9dec5e526a0fa414",
                "2b7f6f07262a417fef87d198f6ef4fbe07bef6da9c9077b407e2e87d51c69e02",
                *config["sources"][1:],
            ]
            if saved != historical or encoder_sha != base.EXPECTED_SHA:
                raise ValueError("Study configuration changed; use a separate results directory")
    else:
        h.save_json(config_path, config)
    study = create_study()
    with ProcessPoolExecutor(WORKERS, initializer=initialize, initargs=(encoder_path,)) as pool:
        (screen if mode == "screen" else confirm)(study, pool)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "screen", "confirm"))
    args = parser.parse_args()
    if args.mode == "check":
        main(args.mode)
    else:
        OUT.mkdir(parents=True, exist_ok=True)
        with FileLock(str(OUT / "coordinator.lock"), timeout=0):
            main(args.mode)
