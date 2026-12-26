"""Manual & batch prediction execution strictly using saved fitted pipelines."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.core.config import Settings
from app.core.errors import AppError
from app.schemas.experiment import ExperimentResponse
from app.services.upload_service import parse_dataframe, serialize_cell, validate_file_content
from app.storage.local_storage import LocalStorage, generate_id, neutralize_csv_cell


def _load_pipeline(exp: ExperimentResponse, storage: LocalStorage) -> Any:
    if exp.status != "COMPLETED":
        raise AppError("experiment_not_ready", "Experiment has not completed yet.", status_code=400)
    pipe_art = next((a for a in exp.artifacts if a.kind == "pipeline"), None)
    if not pipe_art:
        raise AppError("artifact_not_found", "Fitted pipeline artifact is missing.", status_code=404)
    idx = storage.load_artifact_index(pipe_art.artifact_id)
    pipe_path = Path(idx["path"]).resolve()
    try:
        pipe_path.relative_to(storage.root.resolve())
    except ValueError as exc:
        raise AppError("path_error", "Invalid artifact path.", status_code=400) from exc
    if not pipe_path.exists():
        raise AppError("artifact_not_found", "Pipeline file no longer exists on disk.", status_code=404)
    # Load only trusted pipeline artifacts created locally by this application.
    return joblib.load(pipe_path)


def _coerce_numeric_columns(pipeline: Any, frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    pre = pipeline.named_steps.get("preprocessor")
    if pre is not None:
        for name, _, cols in pre.transformers_:
            if name.startswith("num_"):
                for col in cols:
                    if col in out.columns:
                        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def inspect_batch_schema(
    *,
    exp: ExperimentResponse,
    filename: str,
    content: bytes,
    settings: Settings,
) -> dict[str, Any]:
    _, ext = validate_file_content(filename, content, settings)
    df = parse_dataframe(content, ext, settings)
    expected = list(exp.config.included_features or [])
    incoming = [str(c) for c in df.columns]
    incoming_set = set(incoming)
    expected_set = set(expected)
    matched = [c for c in expected if c in incoming_set]
    missing = [c for c in expected if c not in incoming_set]
    extra = [c for c in incoming if c not in expected_set]
    return {
        "row_count": int(len(df)),
        "expected_features": expected,
        "incoming_columns": incoming,
        "matched_columns": matched,
        "missing_columns": missing,
        "extra_columns": extra,
        "ready": len(missing) == 0,
    }


def run_manual_prediction(
    *,
    exp: ExperimentResponse,
    row: dict[str, Any],
    storage: LocalStorage,
) -> dict[str, Any]:
    pipeline = _load_pipeline(exp, storage)
    features = exp.config.included_features or []
    row_data = {col: (None if row.get(col) == "" else row.get(col)) for col in features}
    frame = _coerce_numeric_columns(pipeline, pd.DataFrame([row_data]))
    pred = pipeline.predict(frame)[0]
    pred_raw = pred.item() if hasattr(pred, "item") else pred
    pred_val = round(float(pred_raw), 4) if exp.config.task_type == "regression" else str(pred_raw)

    probabilities: list[dict[str, object]] = []
    if exp.config.task_type == "classification" and hasattr(pipeline, "predict_proba"):
        try:
            probs = pipeline.predict_proba(frame)[0]
            classes = list(pipeline.named_steps["model"].classes_)
            probabilities = sorted(
                [{"label": str(cls), "probability": round(float(p), 4)} for cls, p in zip(classes, probs)],
                key=lambda x: x["probability"],
                reverse=True,
            )
        except Exception:
            probabilities = []

    storage.append_prediction_history(
        {
            "id": generate_id(),
            "mode": "manual",
            "experiment_id": exp.experiment_id,
            "model_name": exp.selected_model_name,
            "target_column": exp.config.target_column,
            "task_type": exp.config.task_type,
            "row_count": 1,
            "summary": f"{exp.config.target_column} = {pred_val}",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    return {
        "experiment_id": exp.experiment_id,
        "task_type": exp.config.task_type,
        "target_column": exp.config.target_column,
        "prediction": pred_val,
        "probabilities": probabilities,
        "selected_model_name": exp.selected_model_name,
    }


def run_batch_prediction(
    *,
    exp: ExperimentResponse,
    filename: str,
    content: bytes,
    column_mapping: dict[str, str],
    id_column: str | None,
    storage: LocalStorage,
    settings: Settings,
) -> dict[str, Any]:
    _, ext = validate_file_content(filename, content, settings)
    raw_df = parse_dataframe(content, ext, settings)
    expected = list(exp.config.included_features or [])

    # Build model input DataFrame using explicit column mapping (expected_feature -> incoming_col)
    model_input: dict[str, Any] = {}
    missing: list[str] = []
    for feat in expected:
        src_col = column_mapping.get(feat, feat)
        if src_col not in raw_df.columns:
            missing.append(feat)
        else:
            model_input[feat] = raw_df[src_col]

    if missing:
        raise AppError(
            "missing_features",
            f"Batch file is missing required feature(s): {', '.join(missing)}.",
            status_code=400,
            hint="Map each missing feature to an incoming column before running predictions.",
        )

    pipeline = _load_pipeline(exp, storage)
    frame = _coerce_numeric_columns(pipeline, pd.DataFrame(model_input))
    preds = pipeline.predict(frame)

    out_df = raw_df.copy()
    pred_col_name = f"predicted_{exp.config.target_column}"
    out_df[pred_col_name] = preds
    if id_column and id_column in out_df.columns:
        cols_order = [id_column, pred_col_name] + [c for c in out_df.columns if c not in (id_column, pred_col_name)]
        out_df = out_df[cols_order]

    summary: dict[str, Any] = {}
    if exp.config.task_type == "classification":
        vc = pd.Series(preds).astype(str).value_counts()
        summary = {"class_counts": {str(k): int(v) for k, v in vc.items()}}
    else:
        num = pd.to_numeric(pd.Series(preds), errors="coerce").dropna()
        summary = {
            "min": round(float(num.min()), 4) if len(num) else None,
            "median": round(float(num.median()), 4) if len(num) else None,
            "mean": round(float(num.mean()), 4) if len(num) else None,
            "max": round(float(num.max()), 4) if len(num) else None,
        }

    job_id = generate_id()
    out_name = f"datapilot_{exp.experiment_id}_predictions_{job_id[:6]}.csv"
    csv_bytes = out_df.map(neutralize_csv_cell).to_csv(index=False).encode("utf-8")
    storage.save_batch_prediction_csv(job_id, out_name, csv_bytes)

    storage.append_prediction_history(
        {
            "id": job_id,
            "mode": "batch",
            "experiment_id": exp.experiment_id,
            "model_name": exp.selected_model_name,
            "target_column": exp.config.target_column,
            "task_type": exp.config.task_type,
            "row_count": int(len(out_df)),
            "summary": f"{len(out_df):,} rows predicted from {filename}",
            "download_url": f"/api/v1/predictions/jobs/{job_id}/download",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )

    preview_rows = [
        {str(k): serialize_cell(v) for k, v in r.items()}
        for r in out_df.head(25).to_dict(orient="records")
    ]
    return {
        "job_id": job_id,
        "experiment_id": exp.experiment_id,
        "filename": out_name,
        "row_count": int(len(out_df)),
        "prediction_column": pred_col_name,
        "summary": summary,
        "columns": [str(c) for c in out_df.columns],
        "preview_rows": preview_rows,
        "download_url": f"/api/v1/predictions/jobs/{job_id}/download",
    }
