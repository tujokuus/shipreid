from __future__ import annotations

from copy import deepcopy
import hashlib
import importlib.util
import os
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms


CHECKPOINT_SHA256 = "d4dd71de601b893ab1765211c23119f011ebb2a956571afa5d32095e7a583b06"
BACKBONE_FILE = Path("hoss-reid-upstream/model/backbones/vit_transoss.py")
INPUT_SIZE = (256, 128)  # height, width
EMBEDDING_SIZE = 768
# Keep the cache keys from the original pipelines. Update the relevant version
# if its input tensors or embeddings change.
NATIVE_CACHE_VERSION = "68a772d489cd78cba72cfc9b7bbdfb4ef6e6edcc0a3c3adbcabd8ee8668e2f2d"
RESIZED_CACHE_VERSION = "97c49f336bed3d953aaa0e19a44aed1e53c51cfb9ad630ab3aa208de1b79cf0e"


class InvalidSARCropError(ValueError):
    """The SAR pixels cannot be scaled by a finite, positive crop maximum."""


def transoss_preprocess(input_size: tuple[int, int]) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(input_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


PREPROCESS = transoss_preprocess(INPUT_SIZE)


def file_sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def load_transoss(local_dir: Path) -> torch.nn.Module:
    """Load the published, pre-neck TransOSS backbone on CPU."""
    checkpoint_path = local_dir / "HOSS_TransOSS.pth"
    if file_sha256(checkpoint_path) != CHECKPOINT_SHA256:
        raise ValueError("The checkpoint does not match the publisher's SHA-256 digest.")

    spec = importlib.util.spec_from_file_location("hoss_transoss_backbone", local_dir / BACKBONE_FILE)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    model = upstream.vit_base_patch16_224_TransOSS(
        img_size=INPUT_SIZE, stride_size=(16, 16), camera=2, mie_coe=3.0, sse=True,
    ).cpu()

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("state_dict", checkpoint)
    backbone_weights = {}
    for name, value in weights.items():
        name = name.removeprefix("module.")
        if name.startswith("base."):
            backbone_weights[name.removeprefix("base.")] = value
    model.load_state_dict(backbone_weights, strict=True)
    return model.eval()


def transoss_at_size(model: torch.nn.Module, input_size: tuple[int, int]) -> torch.nn.Module:
    """Adapt a copy of the released backbone to a smaller grid of 16 px patches."""
    if any(size <= 0 or size % 16 for size in input_size):
        raise ValueError("TransOSS input dimensions must be positive multiples of 16.")

    resized = deepcopy(model)
    grid_height, grid_width = resized.patch_embed.num_y, resized.patch_embed.num_x
    new_height, new_width = (size // 16 for size in input_size)
    with torch.no_grad():
        class_position = resized.pos_embed[:, :1]
        patch_positions = resized.pos_embed[:, 1:].reshape(1, grid_height, grid_width, -1)
        patch_positions = F.interpolate(
            patch_positions.permute(0, 3, 1, 2),
            size=(new_height, new_width),
            mode="bicubic",
            align_corners=False,
        ).flatten(2).transpose(1, 2)
        resized.pos_embed = torch.nn.Parameter(torch.cat((class_position, patch_positions), dim=1))

    for tokenizer in (resized.patch_embed, resized.patch_embed_SAR):
        tokenizer.img_size = input_size
        tokenizer.num_y, tokenizer.num_x = new_height, new_width
        tokenizer.num_patches = new_height * new_width
    return resized.eval()


def decode_crop(
    archive: ZipFile, member: str,
) -> tuple[Image.Image, int, tuple[float, float, float], tuple[int, int]]:
    """Decode a HOSS TIFF once and retain its modality and native size features."""
    is_sar = member.endswith("_SAR.tif")
    with archive.open(member) as image_file, Image.open(image_file) as image:
        width, height = image.size
        if is_sar:
            pixels = np.asarray(image, dtype=np.float32)
            maximum = pixels.max()
            if not np.isfinite(pixels).all() or maximum <= 0:
                raise InvalidSARCropError(f"Invalid SAR pixels in {member}")
            gray = (pixels / maximum * 255).astype(np.uint8)
            rgb_image = Image.fromarray(gray).convert("RGB")
        else:
            rgb_image = image.convert("RGB")

    scale = 1.0 if is_sar else 0.75
    scaled_width, scaled_height = width * scale, height * scale
    size_features = (
        (scaled_width / 93 - 0.434) / 0.031,
        (scaled_height / 427 - 0.461) / 0.031,
        scaled_height / scaled_width,
    )
    return rgb_image, int(is_sar), size_features, (width, height)


def prepare_crop(
    archive: ZipFile, member: str, preprocess: transforms.Compose = PREPROCESS,
) -> tuple[torch.Tensor, int, tuple[float, float, float], tuple[int, int]]:
    """Return pixels, modality ID, size features, and the native width and height."""
    image, modality, size_features, original_size = decode_crop(archive, member)
    return preprocess(image), modality, size_features, original_size


def image_members(archive: ZipFile, folder: str) -> list[str]:
    members = sorted(
        name for name in archive.namelist()
        if name.endswith(".tif") and name.rsplit("/", 1)[0] == folder
    )
    if not members:
        raise ValueError(f"No TIFFs in HOSS archive folder {folder}")
    return members


def subset_members(archive: ZipFile, subset: str, split: str) -> list[str]:
    """Use the supplied subset membership and reference matching main-split TIFFs."""
    members = []
    for member in image_members(archive, f"HOSS/subset/{subset}/{split}"):
        original = f"HOSS/{split}/{PurePosixPath(member).name}"
        subset_info = archive.getinfo(member)
        original_info = archive.getinfo(original)
        if (subset_info.CRC, subset_info.file_size) != (original_info.CRC, original_info.file_size):
            raise ValueError(f"Subset image differs from the main split: {member}")
        members.append(original)
    return members


def evaluation_protocols(archive: ZipFile) -> dict[str, tuple[list[str], list[str]]]:
    return {
        "All-to-all": (image_members(archive, "HOSS/query"), image_members(archive, "HOSS/bounding_box_test")),
        "Optical → SAR": (subset_members(archive, "O2S", "query"), subset_members(archive, "O2S", "bounding_box_test")),
        "SAR → Optical": (subset_members(archive, "S2O", "query"), subset_members(archive, "S2O", "bounding_box_test")),
    }


def ship_ids(members: list[str]) -> np.ndarray:
    return np.array([int(PurePosixPath(member).name.split("_", 1)[0]) for member in members])


def embedding_cache_dir(
    local_dir: Path, archive_path: Path, input_size: tuple[int, int] = INPUT_SIZE,
) -> Path:
    pipeline_version = NATIVE_CACHE_VERSION
    if input_size != INPUT_SIZE:
        pipeline_version = f"{RESIZED_CACHE_VERSION}:{input_size}"
    fingerprint_parts = (
        file_sha256(archive_path), CHECKPOINT_SHA256, file_sha256(local_dir / BACKBONE_FILE),
        pipeline_version, torch.__version__,
    )
    fingerprint = hashlib.sha256("\n".join(fingerprint_parts).encode()).hexdigest()
    return local_dir / "cache" / "transoss_embeddings" / fingerprint


def cached_embeddings(
    model: torch.nn.Module, archive_path: Path, members: list[str], cache_dir: Path, batch_size: int,
    *, preprocess: transforms.Compose = PREPROCESS,
) -> torch.Tensor:
    """Return L2-normalized embeddings in member order, computing only cache misses."""
    if not members or batch_size < 1:
        raise ValueError("Provide at least one crop and a positive batch size.")
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        member: cache_dir / f"{hashlib.sha256(member.encode()).hexdigest()}.npy"
        for member in members
    }
    features = {}
    for member, path in paths.items():
        try:
            vector = np.load(path, allow_pickle=False)
        except (OSError, ValueError, EOFError):
            continue
        if vector.shape == (EMBEDDING_SIZE,) and vector.dtype == np.float32 and np.isfinite(vector).all():
            if np.isclose(np.linalg.norm(vector), 1.0):
                features[member] = vector

    pending = [member for member in paths if member not in features]
    print(f"Reusing {len(features)} embeddings; extracting {len(pending)} on CPU.")
    if pending:
        with ZipFile(archive_path) as archive, torch.inference_mode():
            for start in range(0, len(pending), batch_size):
                batch = pending[start:start + batch_size]
                prepared = [prepare_crop(archive, member, preprocess) for member in batch]
                images, modalities, size_features, _ = zip(*prepared)
                output = model(
                    torch.stack(images),
                    cam_label=torch.tensor(modalities, dtype=torch.long),
                    img_wh=torch.tensor(size_features, dtype=torch.float32),
                )
                if output.shape != (len(batch), EMBEDDING_SIZE):
                    raise ValueError(f"Unexpected embedding shape: {tuple(output.shape)}")
                if not torch.isfinite(output).all() or not (output.norm(dim=1) > 0).all():
                    raise ValueError(f"Invalid embedding in batch starting at {batch[0]}")
                for member, vector in zip(batch, F.normalize(output, dim=1).numpy(), strict=True):
                    with NamedTemporaryFile(dir=cache_dir, suffix=".tmp", delete=False) as file:
                        temporary_path = Path(file.name)
                    try:
                        with temporary_path.open("wb") as file:
                            np.save(file, vector, allow_pickle=False)
                        os.replace(temporary_path, paths[member])
                    finally:
                        temporary_path.unlink(missing_ok=True)
                    features[member] = vector
                completed = start + len(batch)
                if (start // batch_size + 1) % 8 == 0 or completed == len(pending):
                    print(f"Extracted {completed} of {len(pending)} embeddings.", flush=True)

    return torch.from_numpy(np.stack([features[member] for member in members]))


def squared_euclidean(query: torch.Tensor, gallery: torch.Tensor) -> np.ndarray:
    distances = query.square().sum(dim=1, keepdim=True) + gallery.square().sum(dim=1)
    return distances.addmm_(query, gallery.T, alpha=-2).numpy()


def rerank_top_k(first_distances: np.ndarray, second_distances: np.ndarray, k: int) -> np.ndarray:
    """Return gallery indices ordered by stage two inside each stage-one shortlist."""
    order = np.argsort(first_distances, axis=1)
    shortlist = order[:, :k]
    shortlist_distances = np.take_along_axis(second_distances, shortlist, axis=1)
    reranked = np.take_along_axis(shortlist, np.argsort(shortlist_distances, axis=1), axis=1)
    return np.concatenate((reranked, order[:, k:]), axis=1)


def retrieval_metrics(distances: np.ndarray, query_ids: np.ndarray, gallery_ids: np.ndarray) -> dict[str, int | float]:
    """Match the upstream evaluator, keeping distractors and skipping queries without positives."""
    rankings = np.argsort(distances, axis=1)
    matches = (query_ids[:, None] >= 0) & (query_ids[:, None] == gallery_ids[rankings])
    valid_matches = matches[matches.any(axis=1)]
    if not len(valid_matches):
        raise ValueError("No queries have a matching gallery image.")

    ranks = np.arange(1, len(gallery_ids) + 1)
    precision = valid_matches.cumsum(axis=1) / ranks
    average_precision = (precision * valid_matches).sum(axis=1) / valid_matches.sum(axis=1)
    return {
        "Valid queries": len(valid_matches),
        "Rank-1": valid_matches[:, 0].mean(),
        "Rank-5": valid_matches[:, :5].any(axis=1).mean(),
        "mAP": average_precision.mean(),
    }
