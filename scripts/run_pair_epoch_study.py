"""Benchmark fold parallelism and compare ResNet-18 pair-pretraining durations."""
import argparse
import hashlib
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from PIL import Image
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

import run_pairs16_finetuning as previous
from run_resnet_pair_comparison import prepare_pairs
from run_resnet_tuning import LOCAL, MODELS, OUTPUT, h, read, validation_score


DEST = LOCAL / "pair_epoch_study"
SEED = 42


def benchmark():
    settings = DEST / "benchmark.json"
    if settings.exists():
        return read(settings)["workers"]
    timings = {}
    for workers in (2, 3):
        with TemporaryDirectory(dir=DEST) as tmp, ProcessPoolExecutor(
                workers, initializer=previous.initialize, initargs=(4, True)) as pool:
            # Six independent, equally weighted jobs fill both pool sizes.
            futures = [pool.submit(previous.run_fold, fold, Path(tmp) / str(job), True)
                       for job, fold in enumerate((1, 2, 3, 1, 2, 3))]
            spans = [f.result() for f in futures]
        timings[str(workers)] = max(b for _, b in spans) - min(a for a, _ in spans)
        print(f"{workers} workers x 4 threads: {timings[str(workers)]:.1f}s for six fold-epochs", flush=True)
    workers = int(min(timings, key=timings.get))
    h.save_json(settings, dict(workers=workers, threads=4, seconds=timings))
    return workers


def paired_images(directory):
    groups = defaultdict(lambda: [[], []])
    manifest = hashlib.sha256()
    for path in sorted(directory.glob("*/*")):
        sensor = path.stem.rsplit("_", 1)[-1]
        if path.suffix.lower() in {".png", ".tif"} and sensor in {"RGB", "SAR"}:
            groups[int(path.name.split("_")[1])][int(sensor == "SAR")].append(path)
            stat = path.stat()
            manifest.update(f"{path.relative_to(directory)} {stat.st_size} {stat.st_mtime_ns}\n".encode())
    return [(key, a, b) for key, (rgb, sar) in groups.items() for a, b in product(rgb, sar)], manifest.hexdigest()


def pair_tensor(path, sar):
    with Image.open(path) as image:
        if sar and path.suffix.lower() == ".tif":
            values = np.asarray(image, dtype=np.float32)
            if not np.isfinite(values).all() or values.max() <= 0:
                raise ValueError(f"Invalid SAR image: {path}")
            image = Image.fromarray((values / values.max() * 255).clip(0, 255).astype("uint8"))
        return h.PREPROCESS(image.convert("RGB"))


def pretrain(pairs, manifest, batch_size, epochs, directory):
    config = dict(manifest=manifest, seed=SEED, batch=batch_size, lr=.003, momentum=.9,
                  temperature=.07, torch=str(torch.__version__), source=h.file_sha256(Path(__file__)),
                  evaluator=h.EVALUATOR_SOURCE)
    folder = directory / f"batch-{batch_size}-{h.fingerprint(config)[:16]}"
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    optimizer = torch.optim.SGD(model.parameters(), lr=.003, momentum=.9)
    outputs = []
    for epoch in range(1, epochs + 1):
        state_path = folder / f"epoch-{epoch}.pt"
        weight_path = folder / f"encoder-{epoch}.pt"
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=True)
            if state["config"] != config or state["epoch"] != epoch:
                raise ValueError(f"Incompatible checkpoint: {state_path}")
            model.load_state_dict(state["encoder"])
            optimizer.load_state_dict(state["optimizer"])
            del state
        else:
            order = np.random.default_rng(SEED + epoch - 1).permutation(len(pairs))
            batches = np.array_split(order, int(np.ceil(len(order) / batch_size)))
            for step, indices in enumerate(batches, 1):
                batch = [pairs[i] for i in indices]
                images = [pair_tensor(item[col], col == 2) for col in (1, 2) for item in batch]
                rgb, sar = F.normalize(model(torch.stack(images))).chunk(2)
                logits = rgb @ sar.T / .07
                ids = torch.tensor([item[0] for item in batch])
                matches = (ids[:, None] == ids).float()
                target = matches / matches.sum(1, keepdim=True)
                loss = (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite pretraining loss")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step == 1 or step % 100 == 0 or step == len(batches):
                    print(f"{batch_size} pairs | epoch {epoch}/{epochs} | batch {step}/{len(batches)} | "
                          f"loss {loss.item():.4f}", flush=True)
            h.atomic_write(state_path, lambda p: torch.save(dict(config=config, epoch=epoch,
                           encoder=model.state_dict(), optimizer=optimizer.state_dict()), p))
        # Export from the authoritative full checkpoint, also after an interrupted export.
        def write_encoder(path):
            # A stream keeps the archive's internal name independent of the temporary filename.
            with path.open("wb") as stream:
                torch.save(model.state_dict(), stream)

        h.atomic_write(weight_path, write_encoder)
        print(f"Checkpoint ready: {batch_size} pairs | epoch {epoch}/{epochs} | {state_path}", flush=True)
        outputs.append(weight_path)
    return outputs


def train_candidate(number, candidate, folder):
    tag = f"fold-{number}"
    original = read(OUTPUT / "reports" / f"Fine-tuning batch-Pairs-{tag}.json")
    choice, = [c for c in original["choices"] if c["selected"]]
    cfg = read(MODELS / choice["run_dir"] / "result.json")["config"]
    held = previous.folds[number - 1]
    rows = previous.rows
    train = rows[(rows.ship >= 0) & ~rows.ship.isin(held)]
    val = h.id_folds(train, SEED)[0]
    if (cfg["data_hash"] != previous.archive_hash or cfg["val_ids"] != sorted(val)
            or cfg["fit_ids"] != sorted(set(train.ship) - val)
            or cfg["training_images"] != h.fingerprint(train.name.tolist())
            or cfg["evaluator"] != h.EVALUATOR_SOURCE):
        raise ValueError(f"Incompatible HOSS reference: {tag}")
    batch, epoch, weights = candidate
    run = h.run_split(folder, "resnet18", tag, train, {}, previous.pixels, epochs=60,
                      patience=10, seed=SEED, device="cpu", ships_per_batch=choice["ships_per_batch"],
                      learning_rate=choice["lr"], data_hash=previous.archive_hash, pretrained_encoder=weights)
    result = dict(fold=tag, pretrain_batch=batch, pretrain_epoch=epoch, lr=choice["lr"],
                  ships=choice["ships_per_batch"], best_epoch=run["best_epoch"],
                  validation_mAP=validation_score(run), run_dir=run["run_dir"])
    h.save_json(folder / f"{tag}-batch-{batch}-epoch-{epoch}-validation.json", result)
    return result


def evaluate_fold(number, results, folder):
    tag = f"fold-{number}"
    held = previous.folds[number - 1]
    rows = previous.rows
    protocols = h.held_out_protocols(rows[rows.ship.isin(held) | (rows.ship < 0)])
    # Preserve the original tie-break regardless of worker completion order.
    results = sorted(results, key=lambda r: (r["pretrain_batch"], r["pretrain_epoch"]))
    h.save_scores(folder / f"{tag}-validation.csv", results)
    winner = max(results, key=lambda row: row["validation_mAP"])
    # Each predeclared recipe gets a descriptive test score. The winner was fixed using validation above.
    scores = []
    for row in results:
        model_dir = folder / "four_model_runs/resnet18" / row["run_dir"]
        cfg = read(model_dir / "result.json")["config"]
        model = h.ReIDModel(LOCAL, "resnet18", len(cfg["fit_ids"]))
        model.load_state_dict(torch.load(model_dir / "best.pt",
                                         weights_only=True, map_location="cpu"))
        for metrics in h.evaluate(model, protocols, previous.pixels, "cpu", 8):
            scores.append(dict(**row, selected=row is winner, **metrics))
    h.save_scores(folder / f"{tag}-held-out.csv", scores)
    return scores


def run_queue(pool, candidates, folder):
    jobs = {pool.submit(train_candidate, number, candidate, folder): number
            for number in range(1, 6) for candidate in candidates}
    completed = defaultdict(list)
    evaluations = []
    scores = []
    try:
        for job in as_completed(jobs):
            number = jobs[job]
            completed[number].append(job.result())
            if len(completed[number]) == len(candidates):
                evaluations.append(pool.submit(evaluate_fold, number, completed[number], folder))
        for job in as_completed(evaluations):
            scores.extend(job.result())
    except BaseException:
        for job in (*jobs, *evaluations):
            job.cancel()
        raise
    return scores


def run_study(workers):
    torch.set_num_threads(4)
    torch.hub.set_dir(str(LOCAL / "torch/hub"))
    pairs, manifest = paired_images(prepare_pairs(LOCAL))
    if len(pairs) != 55654:
        raise ValueError(f"Expected 55,654 pairs; found {len(pairs)}")
    candidates = []
    for batch, epochs in [(8, 3), (16, 2)]:
        for epoch, path in enumerate(pretrain(pairs, manifest, batch, epochs, DEST / "pretraining"), 1):
            candidates.append((batch, epoch, path))
    folder = DEST / h.fingerprint([(b, e, h.file_sha256(p)) for b, e, p in candidates])[:16]
    folder.mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers, initializer=previous.initialize, initargs=(4, True)) as pool:
        scores = run_queue(pool, candidates, folder)
    table = pd.DataFrame(scores)
    table["recipe"] = table.pretrain_batch.astype(str) + " pairs, epoch " + table.pretrain_epoch.astype(str)
    selected = table[table.selected].assign(recipe="Validation-selected recipe")
    summary = []
    for (recipe, protocol), group in pd.concat([table, selected]).groupby(["recipe", "protocol"]):
        if len(group) != 5 or group.fold.nunique() != 5:
            raise ValueError("Incomplete five-fold comparison")
        summary.append(dict(recipe=recipe, protocol=protocol, queries=int(group.queries.sum()),
                            **{m: np.average(group[m], weights=group.queries)
                               for m in ("mAP", "Rank-1", "Rank-5")}))
    h.save_scores(folder / "five_fold_summary.csv", summary)
    print(f"Results saved in {folder}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["benchmark", "run"])
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    with FileLock(str(DEST / "study.lock"), timeout=0):
        workers = benchmark()
        if args.stage == "run":
            run_study(workers)


if __name__ == "__main__":
    main()
