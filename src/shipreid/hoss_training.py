"""Training and held-out retrieval for the four-model HOSS notebook."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import sys
from collections import defaultdict
from datetime import timedelta
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from . import retrieval
from .retrieval import (
    INPUT_SIZE, PREPROCESS, InvalidSARCropError, decode_crop, evaluation_protocols,
    file_sha256, image_members, retrieval_metrics, ship_ids, squared_euclidean,
)

# A running notebook keeps using the imported code even if its files change on disk.
from .training_compat import FIXED_EPOCH_SOURCES

MODULE_SOURCE = file_sha256(Path(__file__))
TRAINING_SOURCE = FIXED_EPOCH_SOURCES.get(MODULE_SOURCE, MODULE_SOURCE)
EVALUATOR_SOURCE = file_sha256(Path(retrieval.__file__))
TRANSOSS_PRETRAIN_SHA256 = "bd8f1dd35cfb6bc6c2a111fa3f8e4a415bfe6e04231aab7cf0f076a97bc2b5f9"


def read_hoss(path):
    pixels, excluded = {}, []
    with ZipFile(path) as archive:
        protocols = evaluation_protocols(archive)
        train = image_members(archive, "HOSS/bounding_box_train")
        for name in train + sum(protocols["All-to-all"], []):
            try:
                image, _, size_features, _ = decode_crop(archive, name)
                image.info["transoss_size"] = size_features
                pixels[name] = image
            except InvalidSARCropError:
                excluded.append(name)
    rows = pd.DataFrame({"name": list(pixels), "ship": ship_ids(list(pixels))})
    rows["sar"] = rows.name.str.endswith("_SAR.tif")
    rows["official_train"] = rows.name.isin(train)
    if set(rows.ship[rows.official_train]) & set(rows.ship[~rows.official_train]):
        raise ValueError("Official train and test share an ID")
    return rows, pixels, excluded, protocols


def id_folds(rows, seed, count=5):
    # Balance paired, optical-only and SAR-only ships across folds.
    groups = defaultdict(list)
    for ship, group in rows[rows.ship >= 0].groupby("ship"):
        groups[tuple(sorted(group.sar.unique()))].append(ship)
    rng = np.random.default_rng(seed)
    folds = [set() for _ in range(count)]
    for ids in groups.values():
        for fold, chunk in zip(folds, np.array_split(rng.permutation(ids), count)):
            fold.update(map(int, chunk))
    return folds


def held_out_protocols(rows):
    targets = rows[rows.ship >= 0]
    return {
        "All-to-all": (targets.name.tolist(), rows.name.tolist()),
        "Optical → SAR": (targets.name[~targets.sar].tolist(), rows.name[rows.sar].tolist()),
        "SAR → Optical": (targets.name[targets.sar].tolist(), rows.name[~rows.sar].tolist()),
    }


def load_source(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ReIDModel(nn.Module):
    def __init__(self, local, name, classes):
        super().__init__()
        self.name = name
        if name == "transoss":
            path = local / "vit_b512_pre.pth"
            if file_sha256(path) != TRANSOSS_PRETRAIN_SHA256:
                raise ValueError("Expected the published pre-HOSS optical/SAR checkpoint.")
            source = load_source(local / retrieval.BACKBONE_FILE)
            self.encoder = source.vit_base_patch16_224_TransOSS(
                img_size=INPUT_SIZE, stride_size=(16, 16), camera=2, mie_coe=3.0, sse=True)
            weights = torch.load(path, map_location="cpu", weights_only=True)
            missing, extra = self.encoder.load_state_dict(weights, strict=False)
            if set(missing) != {"wh_embed.linear_layer.weight", "wh_embed.linear_layer.bias"} or extra:
                raise ValueError(f"Unexpected TransOSS checkpoint keys: {missing}, {extra}")
            self.neck = nn.BatchNorm1d(768)
            self.neck.bias.requires_grad_(False)
            self.classifier = nn.Linear(768, classes, bias=False)
            nn.init.normal_(self.classifier.weight, std=0.001)
            return
        if name == "deen":
            folder = local / "deen-upstream/DEEN"
            # The authors' model imports its sibling resnet as a top-level module.
            previous = sys.modules.get("resnet")
            try:
                sys.modules["resnet"] = load_source(folder / "resnet.py")
                self.encoder = load_source(folder / "model.py").embed_net(classes, dataset="sysu")
            finally:
                if previous is None:
                    sys.modules.pop("resnet", None)
                else:
                    sys.modules["resnet"] = previous
            self.cpm = load_source(folder / "loss.py").CPMLoss()
            return
        if name == "resnet18":
            self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            width = self.encoder.fc.in_features
            self.encoder.fc = nn.Identity()
        elif name == "dinov3_small":
            import timm
            from safetensors.torch import load_file

            self.encoder = timm.create_model(
                "vit_small_patch16_dinov3.lvd1689m", num_classes=0, img_size=INPUT_SIZE)
            self.encoder.load_state_dict(load_file(str(local / "dinov3-small/model.safetensors")))
            self.encoder.requires_grad_(False)
            self.encoder.blocks[-1].requires_grad_(True)
            width = self.encoder.num_features
        elif name == "vit_base":
            source = load_source(local / "hoss-reid-upstream/model/backbones/vit_pytorch.py")
            self.encoder = source.vit_base_patch16_224_TransReID(img_size=INPUT_SIZE, stride_size=(16, 16))
            url = source.default_cfgs["vit_base_patch16_224"]["url"]
            state = torch.hub.load_state_dict_from_url(url, map_location="cpu", check_hash=True)
            state = {k: v for k, v in state.items() if not k.startswith("head.")}
            state["pos_embed"] = source.resize_pos_embed(state["pos_embed"], self.encoder.pos_embed, 16, 8)
            missing, extra = self.encoder.load_state_dict(state, strict=False)
            if extra or any(not k.startswith("fc.") and not k.startswith("head.") for k in missing):
                raise ValueError((missing, extra))
            width = 768
        else:
            raise ValueError(name)
        self.projection = nn.Linear(width, 256, bias=False)
        self.classifier = nn.Linear(256, classes)

    def vectors(self, x, sar, size=None):
        if self.name == "transoss":
            return F.normalize(self.encoder(x, cam_label=sar.long(), img_wh=size))
        if self.name != "deen":
            return F.normalize(self.projection(self.encoder(x)))
        chunks, positions = [], []
        for modality in (0, 1):
            idx = torch.where(sar == modality)[0]
            if len(idx):
                images = x[idx]
                pool, neck = self.encoder(images, images, modal=modality + 1)
                chunks.append(F.normalize(torch.cat((*pool.chunk(3), *neck.chunk(3)), dim=1)))
                positions.append(idx)
        return torch.cat(chunks)[torch.cat(positions).argsort()]

    def loss(self, x, sar, labels, size=None):
        if self.name == "transoss":
            features = self.encoder(x, cam_label=sar.long(), img_wh=size)
            return F.cross_entropy(self.classifier(self.neck(features)), labels) + triplet(features, labels)
        if self.name == "deen":
            features, logits, orthogonal = self.encoder(x[~sar], x[sar])
            labels = torch.cat((labels[~sar], labels[sar]))
            first, second, third = features.chunk(3)
            cpm = sum(self.cpm(torch.cat((first, other)), labels.repeat(2)) for other in (second, third))
            labels = labels.repeat(3)
            return F.cross_entropy(logits, labels) + triplet(features, labels) + 0.8*cpm + 0.01*orthogonal
        features = self.vectors(x, sar)
        return F.cross_entropy(self.classifier(features), labels) + triplet(features, labels)


def triplet(features, labels):
    distance = torch.cdist(features, features)
    same = labels[:, None] == labels[None, :]
    hardest_positive = distance.masked_fill(~same, -torch.inf).amax(1)
    hardest_negative = distance.masked_fill(same, torch.inf).amin(1)
    return F.relu(hardest_positive - hardest_negative + 0.3).mean()


def crop_sizes(model, pixels, names, device):
    if hasattr(model, "size_features"):
        return model.size_features(pixels, names, device)
    if model.name == "transoss":
        return torch.tensor([pixels[n].info["transoss_size"] for n in names], dtype=torch.float32, device=device)
    return None


def train_epoch(model, fit, pixels, optimizer, device, seed, ships_per_batch, *, crops_per_sensor=1):
    model.train()
    if model.name == "dinov3_small":
        model.encoder.eval()
        model.encoder.blocks[-1].train()
    rng = np.random.default_rng(seed)
    groups = {}
    for ship, group in fit.groupby("ship"):
        groups[ship] = [part.name.tolist() for _, part in group.groupby("sar")]
    if model.name == "deen":
        groups = {ship: parts for ship, parts in groups.items() if len(parts) == 2}
    # Take one pair per ship. CPM requires matched identities in the same order.
    ids = rng.permutation(list(groups))
    labels = {ship: i for i, ship in enumerate(sorted(fit.ship.unique()))}
    if len(ids) < 2:
        raise ValueError("Training requires at least two eligible ships")
    batches = np.array_split(ids, max(1, int(np.ceil(len(ids) / ships_per_batch))))
    total = []
    interval = max(1, int(np.ceil(len(batches) / 4)))
    for step, batch in enumerate(batches, 1):
        if len(batch) == 1:
            batch = np.append(batch, ids[0] if batch[0] != ids[0] else ids[-1])
        names, targets = [], []
        for ship in batch:
            parts = groups[ship]
            if len(parts) == 2:
                if crops_per_sensor == 1:
                    pair = [rng.choice(part) for part in parts]
                else:
                    pair = [name for part in parts for name in
                            rng.choice(part, min(len(part), crops_per_sensor), replace=False)]
            else:
                pair = rng.choice(parts[0], 2, replace=len(parts[0]) < 2)
            names.extend(pair)
            targets.extend([labels[ship]] * len(pair))
        x = torch.stack([PREPROCESS(pixels[n]) for n in names]).to(device)
        flip = torch.tensor(rng.random(len(names)) < .5, device=device)
        x[flip] = x[flip].flip(-1)
        sar = torch.tensor([n.endswith("_SAR.tif") for n in names], device=device)
        loss = model.loss(x, sar, torch.tensor(targets, device=device), crop_sizes(model, pixels, names, device))
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total.append(loss.item())
        if step == 1 or step % interval == 0 or step == len(batches):
            print(f"  Batch {step}/{len(batches)} · mean training loss {np.mean(total):.4f}",
                  flush=True)
    return float(np.mean(total))


def score_vectors(protocols, vectors):
    scores = []
    for protocol, (queries, gallery) in protocols.items():
        # Remove the query before computing ranks and AP denominators.
        shared = bool(set(queries) & set(gallery))
        distances = squared_euclidean(torch.stack([vectors[n] for n in queries]),
                                      torch.stack([vectors[n] for n in gallery]))
        qids, gids = ship_ids(queries), ship_ids(gallery)
        valid = 0
        if shared:
            parts = []
            for i, query in enumerate(queries):
                keep = np.asarray(gallery) != query
                if np.any(gids[keep] == qids[i]):
                    parts.append(retrieval_metrics(distances[i:i+1, keep], qids[i:i+1], gids[keep]))
            valid = len(parts)
            metrics = {k: np.mean([p[k] for p in parts]) for k in ("Rank-1", "Rank-5", "mAP")}
        else:
            metrics = retrieval_metrics(distances, qids, gids)
            valid = metrics["Valid queries"]
        scores.append({"protocol": protocol, "candidates": len(queries), "queries": valid,
                       **{k: float(100 * metrics[k]) for k in ("Rank-1", "Rank-5", "mAP")}})
    return scores


@torch.inference_mode()
def evaluate(model, protocols, pixels, device, batch_size):
    model.eval()
    names = sorted({n for sides in protocols.values() for side in sides for n in side})
    vectors = {}
    for i in range(0, len(names), batch_size):
        batch = names[i:i + batch_size]
        x = torch.stack([PREPROCESS(pixels[n]) for n in batch]).to(device)
        sar = torch.tensor([n.endswith("_SAR.tif") for n in batch], device=device)
        output = model.vectors(x, sar, crop_sizes(model, pixels, batch, device)).cpu()
        if not torch.isfinite(output).all() or (output.norm(dim=1) == 0).any():
            raise FloatingPointError("Invalid evaluation embedding")
        vectors.update(zip(batch, output, strict=True))
    return score_vectors(protocols, vectors)


def atomic_write(path, writer):
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, value):
    contents = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    atomic_write(path, lambda p: p.write_text(contents + "\n", encoding="utf-8"))


def save_scores(path, rows):
    atomic_write(path, lambda p: pd.DataFrame(rows).to_csv(p, index=False, encoding="utf-8-sig"))


def clear_training_checkpoints(folder):
    (folder / "progress.pt").unlink(missing_ok=True)
    for checkpoint in folder.glob("epoch-*.pt"):
        checkpoint.unlink(missing_ok=True)


def save_fold_summary(local, model, runs, target_count, cross_count):
    if len(runs) != 5 or {r["config"]["split"] for r in runs} != {f"fold-{i}" for i in range(1, 6)}:
        raise ValueError("A complete summary requires five distinct folds")
    inputs = {r["run_dir"]: r["metrics_sha256"] for r in runs}
    table = pd.DataFrame([m for run in runs for m in run["metrics"]])
    summary = []
    for protocol, group in table.groupby("protocol"):
        n = int(group.queries.sum())
        summary.append(dict(model=model, protocol=protocol, queries=n,
                            without_match=int(group.candidates.sum()) - n,
                            **{k: float(np.average(group[k], weights=group.queries))
                               for k in ("Rank-1", "Rank-5", "mAP")}))
    counts = {r["protocol"]: r["queries"] for r in summary}
    if counts["All-to-all"] != target_count or counts["SAR → Optical"] + counts["Optical → SAR"] != cross_count:
        raise ValueError(f"Unexpected cross-validation coverage: {counts}")
    folder = local / "four_model_runs" / runs[0]["config"]["model"] / f"all-images-{fingerprint(inputs)[:16]}"
    folder.mkdir(parents=True, exist_ok=True)
    save_scores(folder / "metrics.csv", summary)
    save_json(folder / "result.json", dict(inputs=inputs, metrics=summary))
    print(f"{model} · five-fold results saved to: {folder}", flush=True)
    return summary


def pretrain_resnet(local, pair_dir, device, seed, batch_size=8):
    """One contrastive epoch over the extracted authors' OptiSar_Pair dataset."""
    by_id = defaultdict(lambda: [[], []])
    manifest = hashlib.sha256()
    for path in sorted(pair_dir.glob("*/*")):
        suffix = path.stem.rsplit("_", 1)[-1]
        if path.suffix.lower() in {".tif", ".png"} and suffix in {"RGB", "SAR"}:
            pair_id = int(path.name.split("_")[1])
            by_id[pair_id][int(suffix == "SAR")].append(path)
            manifest.update(f"{path.relative_to(pair_dir)} {path.stat().st_size} {path.stat().st_mtime_ns}\n".encode())
    pairs = [(i, rgb, sar) for i, (rgbs, sars) in by_id.items() for rgb, sar in product(rgbs, sars)]
    if len(pairs) < batch_size:
        raise ValueError(f"Too few RGB–SAR pairs under {pair_dir}. Extract both archive volumes first.")
    folder = local / "four_model_runs" / "pair_pretraining"
    folder.mkdir(parents=True, exist_ok=True)
    key = f"{manifest.hexdigest()[:12]}-{TRAINING_SOURCE[:12]}-{seed}-{batch_size}"
    path = folder / f"resnet18-{key}.pt"
    print(f"{len(pairs):,} optical/SAR pairs · one pretraining epoch")
    if path.is_file():
        return path
    torch.manual_seed(seed)
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Identity()
    net.to(device).train()
    optimizer = torch.optim.SGD(net.parameters(), lr=.003, momentum=.9)
    order = np.random.default_rng(seed).permutation(len(pairs))
    batches = np.array_split(order, int(np.ceil(len(order)/batch_size)))
    start = perf_counter()
    for step, indices in enumerate(batches, 1):
        batch = [pairs[i] for i in indices]
        images = []
        for column in (1, 2):
            for pair in batch:
                image_path = pair[column]
                with Image.open(image_path) as image:
                    if column == 2 and image_path.suffix.lower() == ".tif":
                        values = np.asarray(image, dtype=np.float32)
                        if not np.isfinite(values).all() or values.max() <= 0:
                            raise ValueError(f"Invalid pretraining SAR pixels: {image_path}")
                        image = Image.fromarray((values / values.max() * 255).clip(0, 255).astype("uint8"))
                    images.append(PREPROCESS(image.convert("RGB")))
        rgb, sar = F.normalize(net(torch.stack(images).to(device))).chunk(2)
        logits = rgb @ sar.T / .07
        ids = torch.tensor([p[0] for p in batch], device=device)
        positive = (ids[:, None] == ids).float()
        targets = positive / positive.sum(1, keepdim=True)
        loss = (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite pretraining loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == len(batches):
            remaining = (perf_counter() - start) / step * (len(batches) - step)
            print(f"ResNet-18 pretraining · epoch 1/1 · batch {step}/{len(batches)} · "
                  f"loss {loss.item():.4f} · estimated batch time remaining "
                  f"{timedelta(seconds=round(remaining))}", flush=True)
    atomic_write(path, lambda p: torch.save(net.state_dict(), p))
    return path


def run_split(local, name, tag, train, protocols, pixels, *, epochs, seed, device,
              ships_per_batch, learning_rate, data_hash, pretrained_encoder=None, patience=None):
    val_ids = id_folds(train, seed)[0]
    val = train[train.ship.isin(val_ids)]
    fit = train[~train.ship.isin(val_ids)]
    evaluated = set(ship_ids([n for sides in protocols.values() for side in sides for n in side]))
    if evaluated & set(train.ship) or (train.ship < 0).any():
        raise ValueError("Training and evaluation IDs must be disjoint")
    config = dict(model=name, split=tag, epochs=epochs, seed=seed, device=str(device),
                  pair_weights=file_sha256(pretrained_encoder) if pretrained_encoder else None,
                  ships_per_batch=ships_per_batch, learning_rate=learning_rate, data_hash=data_hash,
                  fit_ids=sorted(map(int, fit.ship.unique())), val_ids=sorted(val_ids),
                  training_images=fingerprint(train.name.tolist()), protocols=fingerprint(protocols),
                  torch=str(torch.__version__),
                  source=TRAINING_SOURCE, evaluator=EVALUATOR_SOURCE)
    if patience is not None:
        if patience < 1:
            raise ValueError("Patience must be positive")
        config.update(patience=patience, source=MODULE_SOURCE)
    if name == "dinov3_small":
        import timm
        config.update(timm=timm.__version__, encoder=file_sha256(local / "dinov3-small/model.safetensors"))
    if name == "deen":
        config["deen_sources"] = {f: file_sha256(local / "deen-upstream/DEEN" / f)
                                  for f in ("model.py", "resnet.py", "loss.py")}
    if name == "vit_base":
        config["vit_source"] = file_sha256(local / "hoss-reid-upstream/model/backbones/vit_pytorch.py")
    if name == "transoss":
        if pretrained_encoder is not None:
            raise ValueError("TransOSS CV requires the fixed pre-HOSS initialization.")
        config.update(initial_weights_sha256=TRANSOSS_PRETRAIN_SHA256,
                      backbone_source=file_sha256(local / retrieval.BACKBONE_FILE))
    digest = fingerprint(config)[:16]
    folder = local / "four_model_runs" / name / f"{tag}-{digest}"
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(str(folder / "run.lock")):
        return _fit_split(folder, config, local, fit, val, protocols, pixels, pretrained_encoder)


def _fit_split(folder, config, local, fit, val, protocols, pixels, pretrained_encoder):
    name, tag, seed = config["model"], config["split"], config["seed"]
    epochs, device = config["epochs"], torch.device(config["device"])
    ships_per_batch = config["ships_per_batch"]
    result_file = folder / "result.json"
    best_path = folder / "best.pt"
    csv_path = folder / "metrics.csv"
    if result_file.exists():
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if result["config"] != config:
            raise ValueError(f"Saved configuration differs: {result_file}")
        if best_path.is_file() and file_sha256(best_path) == result["weights_sha256"]:
            if not csv_path.exists() or file_sha256(csv_path) != result["metrics_sha256"]:
                save_scores(csv_path, result["metrics"])
            clear_training_checkpoints(folder)
            print(f"{name} {tag} · loaded completed results from: {result_file}")
            return result
        print(f"{name} {tag} · restoring missing or changed model weights", flush=True)
    torch.manual_seed(seed)
    model = ReIDModel(local, name, fit.ship.nunique()).to(device)
    if pretrained_encoder is not None:
        model.encoder.load_state_dict(torch.load(pretrained_encoder, map_location="cpu", weights_only=True))
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad),
                                lr=config["learning_rate"], momentum=.9, weight_decay=.0001)
    progress = folder / "progress.pt"
    history, best, best_epoch = [], -1, 0
    if progress.is_file():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
        del state
        print(f"{name} {tag} · resuming from checkpoint · {len(history)}/{epochs} epochs complete", flush=True)
    epoch_times = []
    for epoch in range(len(history) + 1, epochs + 1):
        # Check saved history before the next update, including after a restart.
        if config.get("patience") and len(history) - best_epoch >= config["patience"]:
            print(f"Early stopping after {len(history)} epochs. Best epoch: {best_epoch}", flush=True)
            break
        start = perf_counter()
        print(f"{name} {tag} · starting epoch {epoch}/{epochs}", flush=True)
        torch.manual_seed(seed + epoch)
        loss = train_epoch(model, fit, pixels, optimizer, device, seed + epoch, ships_per_batch)
        print(f"  Validation · {len(val)} images", flush=True)
        validation = evaluate(model, held_out_protocols(val), pixels, device, 2*ships_per_batch)
        score = float(np.mean([r["mAP"] for r in validation if r["protocol"] != "All-to-all"]))
        history.append(dict(epoch=epoch, loss=loss, val_map=score, validation=validation,
                            seconds=perf_counter()-start))
        previous_best = best_epoch
        if score > best:
            best, best_epoch = score, epoch
            atomic_write(folder / f"epoch-{best_epoch}.pt", lambda p: torch.save(model.state_dict(), p))
        atomic_write(progress, lambda p: torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(),
                     history=history, best=best, best_epoch=best_epoch), p))
        # Keep the previous best until the new progress file points to its replacement.
        if previous_best and previous_best != best_epoch:
            (folder / f"epoch-{previous_best}.pt").unlink(missing_ok=True)
        elapsed = perf_counter() - start
        epoch_times.append(elapsed)
        remaining = np.median(epoch_times[-3:]) * (epochs - epoch)
        for row in validation:
            direction = row["protocol"].replace("→", "->")
            print(f"  {direction} · val mAP {row['mAP']:.2f} % · Rank-1 {row['Rank-1']:.2f} %", flush=True)
        print(f"{name} {tag} · saved epoch {epoch}/{epochs} · loss {loss:.4f} · "
              f"mean cross-sensor validation mAP {score:.2f}% · best {best:.2f}% (epoch {best_epoch}) · "
              f"elapsed {timedelta(seconds=round(elapsed))} · estimated training time remaining for this split "
              f"{timedelta(seconds=round(remaining))}", flush=True)
    selected = folder / f"epoch-{best_epoch}.pt"
    print(f"{name} {tag} · evaluating the weights from the best epoch ({best_epoch})", flush=True)
    model.load_state_dict(torch.load(selected, map_location="cpu", weights_only=True))
    metrics = evaluate(model, protocols, pixels, device, 2*ships_per_batch)
    atomic_write(best_path, lambda p: shutil.copyfile(selected, p))
    save_scores(csv_path, metrics)
    result = dict(config=config, best_epoch=best_epoch, history=history, metrics=metrics,
                  weights_sha256=file_sha256(best_path), metrics_sha256=file_sha256(csv_path),
                  run_dir=folder.name)
    save_json(result_file, result)
    clear_training_checkpoints(folder)
    print(f"{name} {tag} · weights and results saved to: {folder}", flush=True)
    return result
