from __future__ import annotations

import json
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from app.core.errors import AppError

_SAFE_ID_RE = re.compile(r"^[a-f0-9]{12,32}$")
_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def generate_id() -> str:
    return uuid.uuid4().hex[:16]


def validate_opaque_id(value: str, label: str = "resource") -> str:
    if not _SAFE_ID_RE.match(value):
        raise AppError("invalid_id", f"Invalid {label} identifier.", status_code=400)
    return value


def sanitize_display_filename(filename: str | None) -> str:
    raw = Path(filename or "dataset.csv").name
    cleaned = _SAFE_FILENAME_RE.sub("_", raw).strip("._")
    return cleaned[:120] if cleaned else "dataset.csv"


def neutralize_csv_cell(value: Any) -> Any:
    """Prevent spreadsheet formula injection on CSV exports."""
    if isinstance(value, str) and value and value[0] in _FORMULA_PREFIXES:
        return "'" + value
    return value


class LocalStorage:
    """Filesystem storage rooted outside public web directories."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._io_lock = threading.RLock()
        self.datasets_dir = self.root / "datasets"
        self.experiments_dir = self.root / "experiments"
        self.artifacts_dir = self.root / "artifacts"
        self.predictions_dir = self.root / "predictions"
        self.registry_dir = self.root / "registry"
        for directory in (
            self.datasets_dir,
            self.experiments_dir,
            self.artifacts_dir,
            self.predictions_dir,
            self.registry_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def _safe_child(self, base: Path, *parts: str) -> Path:
        target = (base.joinpath(*parts)).resolve()
        try:
            target.relative_to(base.resolve())
        except ValueError as exc:
            raise AppError("path_error", "Invalid storage path.", status_code=400) from exc
        return target

    # Dataset helpers
    def dataset_dir(self, dataset_id: str) -> Path:
        validate_opaque_id(dataset_id, "dataset")
        return self._safe_child(self.datasets_dir, dataset_id)

    def save_raw_dataset(self, dataset_id: str, extension: str, content: bytes) -> Path:
        d = self.dataset_dir(dataset_id)
        d.mkdir(parents=True, exist_ok=True)
        path = self._safe_child(d, f"raw{extension}")
        path.write_bytes(content)
        return path

    def save_dataset_metadata(self, dataset_id: str, metadata: dict[str, Any]) -> None:
        d = self.dataset_dir(dataset_id)
        d.mkdir(parents=True, exist_ok=True)
        self._write_json(self._safe_child(d, "metadata.json"), metadata)

    def load_dataset_metadata(self, dataset_id: str) -> dict[str, Any]:
        path = self._safe_child(self.dataset_dir(dataset_id), "metadata.json")
        if not path.exists():
            raise AppError("dataset_not_found", "Dataset not found.", status_code=404)
        return json.loads(path.read_text(encoding="utf-8"))

    def get_raw_dataset_path(self, dataset_id: str) -> Path:
        meta = self.load_dataset_metadata(dataset_id)
        ext = meta.get("extension", ".csv")
        if ext not in (".csv", ".xlsx"):
            raise AppError("dataset_corrupt", "Stored dataset format is invalid.", status_code=500)
        path = self._safe_child(self.dataset_dir(dataset_id), f"raw{ext}")
        if not path.exists():
            raise AppError("dataset_not_found", "Stored dataset file is missing.", status_code=404)
        return path

    def list_dataset_metadata(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for entry in self.datasets_dir.iterdir():
            meta_file = entry / "metadata.json"
            if entry.is_dir() and meta_file.exists():
                try:
                    items.append(json.loads(meta_file.read_text(encoding="utf-8")))
                except (OSError, json.JSONDecodeError):
                    continue
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items

    def delete_dataset(self, dataset_id: str) -> None:
        d = self.dataset_dir(dataset_id)
        if not d.exists():
            raise AppError("dataset_not_found", "Dataset not found.", status_code=404)
        shutil.rmtree(d)

    # Experiment helpers
    def experiment_dir(self, experiment_id: str) -> Path:
        validate_opaque_id(experiment_id, "experiment")
        return self._safe_child(self.experiments_dir, experiment_id)

    def save_experiment(self, experiment_id: str, payload: dict[str, Any]) -> None:
        d = self.experiment_dir(experiment_id)
        d.mkdir(parents=True, exist_ok=True)
        self._write_json(self._safe_child(d, "experiment.json"), payload)

    def load_experiment(self, experiment_id: str) -> dict[str, Any]:
        path = self._safe_child(self.experiment_dir(experiment_id), "experiment.json")
        with self._io_lock:
            if not path.exists():
                raise AppError("experiment_not_found", "Experiment not found.", status_code=404)
            return json.loads(path.read_text(encoding="utf-8"))

    def list_experiments(self, dataset_id: str | None = None) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for entry in self.experiments_dir.iterdir():
            exp_file = entry / "experiment.json"
            if entry.is_dir() and exp_file.exists():
                try:
                    data = json.loads(exp_file.read_text(encoding="utf-8"))
                    if dataset_id is None or data.get("dataset_id") == dataset_id:
                        items.append(data)
                except (OSError, json.JSONDecodeError):
                    continue
        items.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        return items

    # Artifact helpers
    def save_artifact_index(self, artifact_id: str, metadata: dict[str, Any]) -> None:
        validate_opaque_id(artifact_id, "artifact")
        self._write_json(self._safe_child(self.artifacts_dir, f"{artifact_id}.json"), metadata)

    def load_artifact_index(self, artifact_id: str) -> dict[str, Any]:
        validate_opaque_id(artifact_id, "artifact")
        path = self._safe_child(self.artifacts_dir, f"{artifact_id}.json")
        if not path.exists():
            raise AppError("artifact_not_found", "Artifact not found.", status_code=404)
        return json.loads(path.read_text(encoding="utf-8"))

    def artifact_file_path(self, experiment_id: str, filename: str) -> Path:
        safe_name = sanitize_display_filename(filename)
        return self._safe_child(self.experiment_dir(experiment_id), "artifacts", safe_name)

    def delete_experiment(self, experiment_id: str) -> None:
        exp = self.load_experiment(experiment_id)
        for art in exp.get("experiment", {}).get("artifacts", []):
            art_id = art.get("artifact_id")
            if art_id and _SAFE_ID_RE.match(art_id):
                idx = self.artifacts_dir / f"{art_id}.json"
                if idx.exists():
                    idx.unlink()
        exp_dir = self.experiment_dir(experiment_id)
        if exp_dir.exists():
            shutil.rmtree(exp_dir)

    def delete_experiments_for_dataset(self, dataset_id: str) -> int:
        removed = 0
        for exp in self.list_experiments(dataset_id=dataset_id):
            exp_id = exp.get("experiment_id")
            if not exp_id:
                continue
            self.delete_experiment(exp_id)
            removed += 1
        return removed

    # Prediction history & job helpers
    def append_prediction_history(self, entry: dict[str, Any]) -> None:
        path = self._safe_child(self.predictions_dir, "history.json")
        with self._io_lock:
            items: list[dict[str, Any]] = []
            if path.exists():
                try:
                    items = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    items = []
            items.insert(0, entry)
            self._write_json(path, items[:100])  # type: ignore[arg-type]

    def load_prediction_history(self) -> list[dict[str, Any]]:
        path = self._safe_child(self.predictions_dir, "history.json")
        with self._io_lock:
            if not path.exists():
                return []
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return []

    def save_batch_prediction_csv(self, job_id: str, filename: str, content: bytes) -> Path:
        validate_opaque_id(job_id, "prediction job")
        safe_name = sanitize_display_filename(filename)
        path = self._safe_child(self.predictions_dir, "jobs", job_id, safe_name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        self._write_json(
            self._safe_child(self.predictions_dir, "jobs", job_id, "meta.json"),
            {"job_id": job_id, "filename": safe_name, "path": str(path), "size_bytes": len(content)},
        )
        return path

    def load_batch_prediction_meta(self, job_id: str) -> dict[str, Any]:
        validate_opaque_id(job_id, "prediction job")
        path = self._safe_child(self.predictions_dir, "jobs", job_id, "meta.json")
        if not path.exists():
            raise AppError("prediction_job_not_found", "Prediction job not found.", status_code=404)
        return json.loads(path.read_text(encoding="utf-8"))

    # Model registry helpers
    def load_registry(self) -> list[dict[str, Any]]:
        path = self._safe_child(self.registry_dir, "models.json")
        with self._io_lock:
            if not path.exists():
                return []
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return []

    def save_registry(self, families: list[dict[str, Any]]) -> None:
        self._write_json(self._safe_child(self.registry_dir, "models.json"), families)  # type: ignore[arg-type]

    def _write_json(self, path: Path, data: Any) -> None:
        payload = json.dumps(data, indent=2, default=str)
        with self._io_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".{uuid.uuid4().hex[:6]}.tmp")
            tmp.write_text(payload, encoding="utf-8")
            for attempt in range(5):
                try:
                    tmp.replace(path)
                    return
                except PermissionError:
                    if attempt == 4:
                        raise
                    time.sleep(0.03 * (attempt + 1))
