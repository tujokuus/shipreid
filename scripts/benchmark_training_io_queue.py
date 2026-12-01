"""Short CPU benchmark of fold scheduling and one-batch-ahead pair loading."""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from run_pair_epoch_study import LOCAL, h, pair_tensor


def worker_init(barrier):
    global batches, encoder
    torch.set_num_threads(4)
    torch.hub.set_dir(str(LOCAL / "torch/hub"))
    rows, pixels, _, _ = h.read_hoss(LOCAL / "HOSS.zip")
    targets = rows[rows.ship >= 0]
    batches = []
    for held in h.id_folds(targets, 42):
        train = targets[~targets.ship.isin(held)]
        train = train[~train.ship.isin(h.id_folds(train, 42)[0])]
        groups = [part for _, part in train.groupby("ship")]
        part_batches = []
        for start in range(0, 16, 4):
            names = []
            for part in groups[start:start + 4]:
                sides = [side.name.iloc[0] for _, side in part.groupby("sar")]
                names.extend([sides[0], sides[-1] if len(sides) > 1 else part.name.iloc[-1]])
            part_batches.append(torch.stack([h.PREPROCESS(pixels[n]) for n in names]))
        batches.append(part_batches)
    encoder = h.ReIDModel(LOCAL, "resnet18", 16)
    barrier.wait(timeout=180)


def small_jobs(jobs):
    values = []
    for fold, version in jobs:
        torch.manual_seed(42 + version)
        model = h.ReIDModel(LOCAL, "resnet18", 16)
        model.encoder.load_state_dict(encoder.encoder.state_dict())
        opt = torch.optim.SGD(model.parameters(), lr=.003, momentum=.9)
        for step, x in enumerate(batches[fold]):
            labels = torch.arange(4).repeat_interleave(2) + 4 * step
            loss = model.loss(x, torch.zeros(8, dtype=torch.bool), labels)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        values.append((fold, version, loss.item()))
    return values


def queue_trial():
    context = mp.get_context("spawn")
    grouped = [[(f, v) for v in range(5)] for f in range(5)]
    flat = [[job] for group in grouped for job in group]
    times = {"folds": [], "queue": []}
    expected = None
    with ProcessPoolExecutor(3, mp_context=context, initializer=worker_init,
                             initargs=(context.Barrier(3),)) as pool:
        list(pool.map(small_jobs, [[(0, 0)]] * 3))
        for mode in ("folds", "queue", "queue", "folds"):
            start = perf_counter()
            results = sorted(v for part in pool.map(small_jobs, grouped if mode == "folds" else flat)
                             for v in part)
            times[mode].append(perf_counter() - start)
            if expected is not None:
                assert np.allclose(results, expected, atol=1e-6, rtol=1e-6)
            expected = results
            print(mode, times[mode][-1], flush=True)
    return times


def sample_pairs():
    directory = LOCAL / "pair_comparison_data"
    rng = np.random.default_rng(42)
    pairs = []
    for folder in sorted(p for p in directory.iterdir() if p.is_dir()):
        paths = {}
        for path in folder.iterdir():
            stem, _, sensor = path.stem.rpartition("_")
            if sensor in ("RGB", "SAR"):
                paths.setdefault(stem, {})[sensor] = path
        complete = [(v["RGB"], v["SAR"]) for v in paths.values() if len(v) == 2]
        if complete:
            pairs.extend(complete[i] for i in rng.choice(len(complete), min(20, len(complete)), replace=False))
    rng.shuffle(pairs)
    return pairs


def load_batch(pairs):
    return torch.stack([pair_tensor(p[column], column == 1) for column in (0, 1) for p in pairs])


def io_trial(pairs, size):
    batches = [pairs[i:i+size] for i in range(0, size * 32, size)]
    assert all(len(batch) == size for batch in batches)
    times = {"sync": [], "prefetch": []}
    expected = None
    for mode in ("sync", "prefetch", "prefetch", "sync"):
        torch.manual_seed(42)
        model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = torch.nn.Identity()
        opt = torch.optim.SGD(model.parameters(), lr=.003, momentum=.9)
        labels = torch.arange(size)
        losses = []
        start = perf_counter()
        with ThreadPoolExecutor(1) as loader:
            pending = loader.submit(load_batch, batches[0]) if mode == "prefetch" else None
            for i, batch in enumerate(batches):
                x = pending.result() if pending is not None else load_batch(batch)
                if mode == "prefetch" and i + 1 < len(batches):
                    pending = loader.submit(load_batch, batches[i+1])
                rgb, sar = F.normalize(model(x)).chunk(2)
                logits = rgb @ sar.T / .07
                loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                losses.append(loss.item())
        times[mode].append(perf_counter() - start)
        if expected is not None:
            assert np.allclose(losses, expected, atol=1e-5, rtol=1e-5)
        expected = losses
        print(size, mode, times[mode][-1], flush=True)
    return times


if __name__ == "__main__":
    dest = LOCAL / "training_speed_pilot"
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.hub.set_dir(str(LOCAL / "torch/hub"))
    results = {"scheduling": queue_trial()}
    h.save_json(dest / "timings.json", results)
    pairs = sample_pairs()
    for size in (8, 16):
        results[f"pairs_{size}"] = io_trial(pairs, size)
        h.save_json(dest / "timings.json", results)
    for name, times in results.items():
        a, b = map(mean, times.values())
        print(f"{name}: {a:.2f}s -> {b:.2f}s ({100*(1-b/a):.1f}% reduction)", flush=True)
