"""Compare two fixed ResNet-18 recipes at four epochs on development folds 2 and 3."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

from filelock import FileLock

import run_optuna_screening as screening
from prepare_resnet_encoder import HOSS_SHA256, encoder_artifact
from run_official_trial33 import RECIPE as TRIAL33
from run_optuna_screening import base, fold_score, h


OUT = base.LOCAL / "epoch_length_check"
EPOCHS = (36, 60, 90, 120)
FOLDS = (1, 2)  # Zero-based; development fold 1 was used by Optuna.
RECIPES = {
    0: screening.BASELINE,
    33: dict(ships=TRIAL33["ships"], head_lr=TRIAL33["learning_rate"],
             **{k: TRIAL33[k] for k in ("encoder_ratio", "momentum", "weight_decay", "schedule")}),
}


def run_trajectory(folder, trial, fold):
    results = {}
    for epoch in EPOCHS:
        results[epoch] = screening.run_segment(folder, trial, RECIPES[trial], fold, epoch,
                                               epoch_budget=EPOCHS[-1])
        print(f"Trial {trial}, fold {fold + 1}, epoch {epoch}: "
              f"cross-sensor mAP {fold_score(results[epoch]):.2f}%", flush=True)
    return results


def main():
    encoder, checksum = encoder_artifact()
    if h.file_sha256(base.LOCAL / "HOSS.zip") != HOSS_SHA256:
        raise ValueError("Unexpected HOSS archive")
    config = dict(encoder=checksum, archive=HOSS_SHA256, folds=FOLDS, epochs=EPOCHS, recipes=RECIPES,
                  seed=base.SEED, workers=screening.WORKERS, threads=screening.THREADS,
                  sources=[h.file_sha256(Path(p)) for p in
                           (__file__, screening.__file__, screening.comparison.__file__,
                            base.__file__, h.__file__, h.retrieval.__file__)])
    folder = OUT / h.fingerprint(config)[:16]
    folder.mkdir(exist_ok=True)
    h.save_json(folder / "config.json", config)
    print(f"Four fits on development folds 2 and 3; results: {folder}", flush=True)
    scores = []
    protocol_scores = []
    with ProcessPoolExecutor(screening.WORKERS, initializer=screening.initialize, initargs=(encoder,)) as pool:
        jobs = {pool.submit(run_trajectory, folder, trial, fold): (trial, fold)
                for fold in FOLDS for trial in RECIPES}
        for job in as_completed(jobs):
            trial, fold = jobs[job]
            for epoch, metrics in job.result().items():
                scores.append(dict(trial=trial, fold=fold + 1, epoch=epoch, mean_map=fold_score(metrics)))
                protocol_scores.extend(dict(trial=trial, fold=fold + 1, epoch=epoch, **row)
                                       for row in metrics)
            h.save_scores(folder / "cross_sensor_by_fold.csv", scores)
            h.save_scores(folder / "retrieval_by_fold.csv", protocol_scores)
    summary = [dict(trial=trial, epoch=epoch,
                    mean_map=mean(r["mean_map"] for r in scores if r["trial"] == trial and r["epoch"] == epoch))
               for trial in RECIPES for epoch in EPOCHS]
    h.save_scores(folder / "fold_means.csv", summary)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with FileLock(str(OUT / "run.lock"), timeout=0):
        main()
