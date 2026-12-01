"""Benchmark CPU execution, then compare 16-pair and 8-pair pretrained ResNet-18."""
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
import torch
from filelock import FileLock

from run_resnet_tuning import LOCAL, MODELS, OUTPUT, h, read, validation_score


DEST = LOCAL / "pairs16_finetuning"
WEIGHTS = LOCAL / "four_model_runs/pair_pretraining/resnet18-b57ebf124266-133d54d900ee-42-16.pt"


def initialize(threads, cache):
    global rows, pixels, folds, archive_hash, weights_hash
    torch.set_num_threads(threads)
    torch.hub.set_dir(str(LOCAL / "torch/hub"))
    archive = LOCAL / "HOSS.zip"
    rows, pixels, _, _ = h.read_hoss(archive)
    folds = h.id_folds(rows[rows.ship >= 0], 42)
    archive_hash = h.file_sha256(archive)
    weights_hash = h.file_sha256(WEIGHTS)
    if cache:
        transform = h.PREPROCESS
        tensors = {id(image): transform(image) for image in pixels.values()}
        # train_epoch stacks into a fresh tensor before applying random flips.
        h.PREPROCESS = lambda image: tensors[id(image)]
        assert torch.equal(h.PREPROCESS(next(iter(pixels.values()))), transform(next(iter(pixels.values()))))


def run_fold(number, directory, pilot):
    started = perf_counter()
    tag = f"fold-{number}"
    held = folds[number - 1]
    train = rows[(rows.ship >= 0) & ~rows.ship.isin(held)]
    protocols = h.held_out_protocols(rows[rows.ship.isin(held) | (rows.ship < 0)])
    ref = read(OUTPUT / "reports" / f"Fine-tuning batch-Pairs-{tag}.json")
    prior = read(OUTPUT / "reports" / f"Pretraining batch-Pairs (16)-{tag}.json")
    cfg = read(MODELS / prior["choices"][0]["run_dir"] / "result.json")["config"]
    val = h.id_folds(train, 42)[0]
    if (cfg["pair_weights"] != weights_hash or cfg["data_hash"] != archive_hash
            or cfg["training_images"] != h.fingerprint(train.name.tolist())
            or cfg["val_ids"] != sorted(val) or cfg["fit_ids"] != sorted(set(train.ship) - val)
            or cfg["evaluator"] != h.EVALUATOR_SOURCE):
        raise ValueError(f"Incompatible 16-pair reference in {tag}")
    lr = cfg["learning_rate"]
    if not all(choice["lr"] == lr for choice in ref["choices"]):
        raise ValueError(f"Incompatible learning rates in {tag}")
    runs = []
    for ships in ([4] if pilot else [4, 8]):
        print(f"{tag}: {ships} ships/batch, lr={lr}, pilot={pilot}", flush=True)
        runs.append(h.run_split(directory, "resnet18", tag, train, {}, pixels,
                                epochs=1 if pilot else 60, seed=42, device="cpu",
                                ships_per_batch=ships, learning_rate=lr, data_hash=archive_hash,
                                pretrained_encoder=WEIGHTS, patience=None if pilot else 10))
    if pilot:
        return started, perf_counter()
    winner = max(runs, key=validation_score)
    path = directory / "four_model_runs/resnet18" / winner["run_dir"] / "best.pt"
    model = h.ReIDModel(LOCAL, "resnet18", len(cfg["fit_ids"]))
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    scores = h.evaluate(model, protocols, pixels, "cpu", 8)
    results = []
    for row in scores:
        baseline = next(r for r in ref["tests"] if r["protocol"] == row["protocol"])
        if baseline["queries"] != row["queries"]:
            raise ValueError(f"Different query coverage in {tag}")
        results.append(dict(fold=tag, **row, best_epoch=winner["best_epoch"],
                            ships=winner["config"]["ships_per_batch"], lr=lr,
                            **{f"{m} delta vs 8 pairs (pp)": row[m]-baseline[m]
                               for m in ("mAP", "Rank-1", "Rank-5")}))
    h.save_scores(directory / f"{tag}.csv", results)
    print(f"{tag} saved. Best validation epoch {winner['best_epoch']}; weights: {path}", flush=True)
    return results


def benchmark():
    timings = []
    for workers, threads, cache in [(1, 4, False), (1, 4, True), (1, 8, True), (2, 4, True)]:
        with TemporaryDirectory(dir=DEST) as tmp, ProcessPoolExecutor(
                workers, initializer=initialize, initargs=(threads, cache)) as pool:
            futures = [pool.submit(run_fold, n, Path(tmp), True) for n in (1, 2)]
            intervals = [f.result() for f in futures]
        seconds = max(end for _, end in intervals) - min(start for start, _ in intervals)
        timings.append(dict(workers=workers, threads=threads, cache=cache, seconds=seconds))
        h.save_json(DEST / "benchmark.json", timings)
        print(f"Two fold-epochs: {workers} x {threads}, cache={cache}: {seconds:.1f}s", flush=True)
    return min(timings, key=lambda item: item["seconds"])


def main():
    settings = DEST / "execution.json"
    if not settings.exists():
        h.save_json(settings, benchmark())
    selected = read(settings)
    print(f"Production execution: {selected}", flush=True)
    table = []
    with ProcessPoolExecutor(selected["workers"], initializer=initialize,
                             initargs=(selected["threads"], selected["cache"])) as pool:
        for done in as_completed([pool.submit(run_fold, n, DEST, False) for n in range(1, 6)]):
            table.extend(done.result())
    summary = []
    for protocol, group in pd.DataFrame(table).groupby("protocol"):
        row = dict(protocol=protocol, queries=int(group.queries.sum()))
        for metric in ("mAP", "Rank-1", "Rank-5"):
            for col in (metric, f"{metric} delta vs 8 pairs (pp)"):
                row[col] = (group[col] * group.queries).sum() / row["queries"]
        summary.append(row)
    h.save_scores(DEST / "five_fold_comparison.csv", summary)
    print(pd.DataFrame(summary).round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True)
    with FileLock(str(DEST / "run.lock"), timeout=0):
        main()
