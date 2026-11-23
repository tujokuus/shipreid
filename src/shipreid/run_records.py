"""Save the inputs and results of a benchmark run independently of Jupyter."""

from datetime import datetime, timezone
import json
from pathlib import Path
import platform
from tempfile import NamedTemporaryFile
from uuid import uuid4


def metric_row(protocol, method, gallery_count, score):
    return {
        "protocol": protocol,
        "method": method,
        "query_count": int(score["Valid queries"]),
        "gallery_count": int(gallery_count),
        "rank1_pct": float(score["Rank-1"]) * 100,
        "rank5_pct": float(score["Rank-5"]) * 100,
        "map_pct": float(score["mAP"]) * 100,
    }


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        try:
            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            ) as key:
                return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


def run_context(project_root: Path, batch_size: int) -> dict:
    import numpy as np
    import torch
    import torchvision
    from PIL import __version__ as pillow_version

    from .retrieval import BACKBONE_FILE, CHECKPOINT_SHA256, file_sha256

    local_dir = project_root / ".local"
    return {
        "dataset": "HOSS ReID",
        "dataset_sha256": file_sha256(local_dir / "HOSS.zip"),
        "checkpoint": "HOSS_TransOSS.pth",
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "backbone_sha256": file_sha256(local_dir / BACKBONE_FILE),
        "retrieval_code_sha256": file_sha256(Path(__file__).with_name("retrieval.py")),
        "cpu": cpu_name(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "numpy": np.__version__,
        "pillow": pillow_version,
        "intra_op_threads": torch.get_num_threads(),
        "inter_op_threads": torch.get_num_interop_threads(),
        "batch_size": batch_size,
    }


def write_run(
    project_root: Path, experiment: str, notebook: str, *, configuration: dict,
    context: dict, metrics: list[dict], timings: list[dict] | None = None,
    coverage: list[dict] | None = None, source: str = "notebook run",
) -> Path:
    recorded_at = datetime.now(timezone.utc)
    run_id = f"{experiment}--{recorded_at:%Y%m%dT%H%M%S}Z--{uuid4().hex[:8]}"
    results_dir = project_root / ".local" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{run_id}.json"
    record = {
        "schema_version": 1,
        "run_id": run_id,
        "recorded_at_utc": recorded_at.isoformat(),
        "experiment": experiment,
        "notebook": notebook,
        "source": source,
        "configuration": configuration,
        "context": context,
        "metrics": metrics,
        "timings": timings or [],
        "coverage": coverage or [],
    }
    contents = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with NamedTemporaryFile(dir=results_dir, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        temporary_path.write_text(contents, encoding="utf-8")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    return path


def load_runs(project_root: Path) -> list[dict]:
    results_dir = project_root / ".local" / "results"
    runs = []
    for path in sorted(results_dir.glob("*.json")):
        run = json.loads(path.read_text(encoding="utf-8"))
        if run.get("schema_version") != 1:
            raise ValueError(f"Unknown run-record schema in {path}")
        runs.append(run)
    return sorted(runs, key=lambda run: run["recorded_at_utc"])
