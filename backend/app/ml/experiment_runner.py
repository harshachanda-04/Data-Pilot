from __future__ import annotations

import html
import io
import json
import threading
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from app.core.config import Settings
from app.core.errors import AppError
from app.explanations.events import make_event
from app.ml.evaluation import (
    aggregate_fold_metrics,
    build_binary_curves,
    build_confusion_matrix,
    build_regression_diagnostic,
    compute_classification_metrics,
    compute_feature_importances,
    compute_regression_metrics,
    make_cv_splitter,
)
from app.ml.model_registry import get_models_for_keys
from app.ml.preprocessing import (
    build_exported_cleaned_dataframe,
    build_preprocessor,
    resolve_feature_columns,
)
from app.ml.task_detection import LOWER_IS_BETTER_METRICS, valid_metrics_for_task
from app.schemas.experiment import (
    ArtifactInfo,
    ExperimentConfig,
    ExperimentResponse,
    ModelResult,
    OperationEvent,
)
from app.services.upload_service import read_stored_dataframe
from app.storage.local_storage import LocalStorage, generate_id, neutralize_csv_cell


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_params(estimator: Any) -> dict[str, Any]:
    raw = estimator.get_params(deep=False)
    return {k: v for k, v in raw.items() if isinstance(v, (int, float, str, bool)) or v is None}


def _collect_package_versions() -> dict[str, str]:
    versions = {
        "python_pandas": pd.__version__,
        "numpy": np.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    for mod in ("lightgbm", "xgboost"):
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "installed"))
        except Exception:
            pass
    return versions


def _sklearn_scoring(task_type: str, metric: str, classes: list[Any]) -> str:
    if task_type == "classification":
        binary = len(classes) == 2
        if metric == "f1":
            return "f1" if binary else "f1_weighted"
        if metric == "precision":
            return "precision" if binary else "precision_weighted"
        if metric == "recall":
            return "recall" if binary else "recall_weighted"
        if metric == "roc_auc":
            return "roc_auc" if binary else "roc_auc_ovr_weighted"
        return metric
    return {
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "mape": "neg_mean_absolute_percentage_error",
    }.get(metric, "r2")


def _metric_sort_key(metric: str, val: float) -> float:
    return -val if metric in LOWER_IS_BETTER_METRICS else val


def _aligned_proba(pipe: Pipeline, X: pd.DataFrame, classes: list[Any]) -> np.ndarray | None:
    if not hasattr(pipe, "predict_proba"):
        return None
    try:
        raw_proba = pipe.predict_proba(X)
        model_classes = list(pipe.named_steps["model"].classes_)
        proba = np.zeros((len(X), len(classes)), dtype=float)
        for col_i, cls in enumerate(model_classes):
            if cls in classes:
                proba[:, classes.index(cls)] = raw_proba[:, col_i]
        return proba
    except Exception:
        return None


def _evaluate_candidate_cv(
    *,
    spec: Any,
    df_sample: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    feature_columns: list[str],
    config: ExperimentConfig,
    splitter: Any,
    classes: list[Any],
    deadline: float,
    cancel_event: threading.Event,
) -> tuple[ModelResult, float]:
    t0 = time.perf_counter()
    if cancel_event.is_set():
        return (
            ModelResult(
                model_key=spec.key,
                display_name=spec.display_name,
                is_baseline=spec.is_baseline,
                status="skipped",
                failure_reason="Cancelled by user.",
            ),
            0.0,
        )
    if time.monotonic() > deadline:
        return (
            ModelResult(
                model_key=spec.key,
                display_name=spec.display_name,
                is_baseline=spec.is_baseline,
                status="skipped",
                failure_reason="Compute budget reached before training this candidate.",
            ),
            0.0,
        )

    fold_metrics = []
    try:
        for tr_idx, va_idx in splitter.split(X_train, y_train):
            if cancel_event.is_set():
                return (
                    ModelResult(
                        model_key=spec.key,
                        display_name=spec.display_name,
                        is_baseline=spec.is_baseline,
                        status="skipped",
                        failure_reason="Cancelled by user.",
                    ),
                    (time.perf_counter() - t0) * 1000.0,
                )
            X_tr = X_train.iloc[tr_idx]
            y_tr = y_train.iloc[tr_idx]
            X_va = X_train.iloc[va_idx]
            y_va = y_train.iloc[va_idx]

            # Build a fresh preprocessor inside every fold to guarantee zero leakage
            preprocessor, _ = build_preprocessor(df_sample, feature_columns, config.preprocessing_options)
            estimator = spec.factory(config.random_seed)
            pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
            pipe.fit(X_tr, y_tr)
            preds = pipe.predict(X_va)

            if config.task_type == "classification":
                fold_metrics.append(
                    compute_classification_metrics(y_va, preds, _aligned_proba(pipe, X_va, classes), classes)
                )
            else:
                fold_metrics.append(compute_regression_metrics(y_va, preds))

        duration_ms = (time.perf_counter() - t0) * 1000.0
        agg = aggregate_fold_metrics(fold_metrics)
        sample_est = spec.factory(config.random_seed)
        return (
            ModelResult(
                model_key=spec.key,
                display_name=spec.display_name,
                is_baseline=spec.is_baseline,
                status="completed",
                validation_metrics=agg,
                fit_duration_ms=round(duration_ms, 2),
                parameters=_safe_params(sample_est),
            ),
            duration_ms,
        )
    except Exception as exc:
        duration_ms = (time.perf_counter() - t0) * 1000.0
        return (
            ModelResult(
                model_key=spec.key,
                display_name=spec.display_name,
                is_baseline=spec.is_baseline,
                status="failed",
                fit_duration_ms=round(duration_ms, 2),
                failure_reason=f"{type(exc).__name__}: {str(exc)[:220]}",
            ),
            duration_ms,
        )


def _render_html_report(exp: ExperimentResponse, events: list[OperationEvent]) -> str:
    rows_html = ""
    for m in exp.models:
        val_m = m.validation_metrics.get(exp.primary_metric)
        hold_m = m.holdout_metrics.get(exp.primary_metric)
        cv_str = f"{val_m.value:.4f} (±{val_m.std:.4f})" if val_m and val_m.value is not None else "n/a"
        hold_str = f"{hold_m.value:.4f}" if hold_m and hold_m.value is not None else "—"
        tag = " ★ Selected" if m.selected else (" (Baseline)" if m.is_baseline else "")
        rows_html += (
            f"<tr><td>{html.escape(m.display_name)}{tag}</td>"
            f"<td>{html.escape(m.status)}</td>"
            f"<td>{html.escape(cv_str)}</td>"
            f"<td>{html.escape(hold_str)}</td>"
            f"<td>{m.fit_duration_ms:.0f} ms</td></tr>"
        )

    events_html = "".join(
        f"<div class='ev'><strong>{ev.sequence}. {html.escape(ev.title)}</strong> "
        f"<span class='badge'>{html.escape(ev.status)}</span>"
        f"<p>{html.escape(ev.rendered_explanation)}</p></div>"
        for ev in events
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>DataPilot AI Report — {html.escape(exp.experiment_id)}</title>
<style>
  body {{ font-family: Inter, system-ui, sans-serif; color: #111827; background: #f7f8fa; margin: 0; padding: 32px; line-height: 1.5; }}
  .wrap {{ max-width: 960px; margin: 0 auto; background: #fff; border: 1px solid #e2e5eb; border-radius: 10px; padding: 32px; }}
  h1 {{ margin: 0 0 4px; font-size: 24px; }}
  .meta {{ color: #4b5563; font-size: 13px; margin-bottom: 24px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0 24px; font-variant-numeric: tabular-nums; }}
  th, td {{ border-bottom: 1px solid #e5e7eb; text-align: left; padding: 10px 8px; font-size: 13px; }}
  th {{ background: #f9fafb; font-weight: 600; }}
  .note {{ background: #fef3c7; border: 1px solid #fde68a; padding: 12px 14px; border-radius: 6px; font-size: 13px; margin: 16px 0; }}
  .ev {{ border-left: 3px solid #0f766e; padding: 8px 14px; margin: 10px 0; background: #f9fafb; }}
  .ev p {{ margin: 4px 0 0; font-size: 13px; color: #374151; }}
  .badge {{ font-size: 11px; text-transform: uppercase; background: #e5e7eb; padding: 2px 6px; border-radius: 4px; margin-left: 6px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>DataPilot AI — Experiment Report</h1>
  <div class="meta">
    Experiment ID: <code>{html.escape(exp.experiment_id)}</code> ·
    Dataset: {html.escape(exp.dataset_filename)} ·
    Fingerprint: <code>{html.escape(exp.dataset_fingerprint[:16])}…</code><br/>
    Task: {html.escape(exp.config.task_type)} · Target: <code>{html.escape(exp.config.target_column)}</code> ·
    Primary metric: <code>{html.escape(exp.primary_metric)}</code> ·
    Validation: {html.escape(exp.validation_strategy or '')} · Seed: {exp.config.random_seed}
  </div>
  <div class="note">
    <strong>Evaluation honesty note:</strong> The selected model is the best observed candidate under the declared cross-validation procedure and primary metric. Holdout scores were not used for selection, and results do not guarantee future production accuracy.
  </div>
  <h2>Model Leaderboard</h2>
  <table>
    <thead><tr><th>Model</th><th>Status</th><th>CV {html.escape(exp.primary_metric)}</th><th>Holdout {html.escape(exp.primary_metric)}</th><th>Time</th></tr></thead>
    <tbody>{rows_html}</tbody>
  </table>
  <h2>Recorded Execution Timeline</h2>
  {events_html}
</div>
</body>
</html>"""


class ExperimentManager:
    """Manages local experiment execution, live status polling, and cancellation."""

    def __init__(self, storage: LocalStorage, settings: Settings) -> None:
        self.storage = storage
        self.settings = settings
        self._lock = threading.Lock()
        self._cancel_flags: dict[str, threading.Event] = {}

    def validate_config(self, config: ExperimentConfig) -> tuple[dict[str, Any], pd.DataFrame, list[str], list[str]]:
        meta = self.storage.load_dataset_metadata(config.dataset_id)
        df = read_stored_dataframe(self.storage, config.dataset_id, self.settings)

        if config.target_column not in df.columns:
            raise AppError(
                "target_not_found",
                f"Target column '{config.target_column}' does not exist in dataset.",
                status_code=400,
            )

        allowed_metrics = valid_metrics_for_task(config.task_type)
        if config.primary_metric not in allowed_metrics:
            raise AppError(
                "invalid_metric",
                f"Metric '{config.primary_metric}' is not valid for {config.task_type}.",
                status_code=400,
                hint=f"Choose one of: {', '.join(sorted(allowed_metrics))}.",
            )

        included, excluded = resolve_feature_columns(
            list(df.columns), config.target_column, config.included_features, config.excluded_features
        )
        if not included:
            raise AppError(
                "no_features",
                "At least one feature column must be included for training.",
                status_code=400,
            )

        non_null_target = df[config.target_column].dropna()
        if len(non_null_target) < 10:
            raise AppError(
                "insufficient_rows",
                "At least 10 rows with non-null target values are required.",
                status_code=400,
            )
        if non_null_target.nunique() < 2:
            raise AppError(
                "constant_target",
                "Target column has fewer than 2 unique values.",
                status_code=400,
            )

        # Validate optional external validation / test datasets (Workflow B)
        for role, ext_id in (
            ("validation", config.validation_dataset_id),
            ("test", config.test_dataset_id),
        ):
            if not ext_id:
                continue
            ext_df = read_stored_dataframe(self.storage, ext_id, self.settings)
            needed = set(included) | {config.target_column}
            missing = sorted(needed - set(ext_df.columns))
            if missing:
                raise AppError(
                    "role_schema_mismatch",
                    f"External {role} dataset is missing required column(s): {', '.join(missing)}.",
                    status_code=400,
                    hint=f"Ensure the {role} dataset has the same target and included feature columns as the training dataset.",
                )

        return meta, df, included, excluded

    def create_and_start(self, config: ExperimentConfig, *, synchronous: bool = False) -> ExperimentResponse:
        meta, df, included, excluded = self.validate_config(config)
        exp_id = generate_id()
        now = _now_iso()

        exp = ExperimentResponse(
            experiment_id=exp_id,
            dataset_id=config.dataset_id,
            dataset_filename=meta["filename"],
            dataset_fingerprint=meta["content_fingerprint"],
            status="CREATED",
            stage_label="Queued for validation",
            config=config.model_copy(
                update={"included_features": included, "excluded_features": excluded}
            ),
            primary_metric=config.primary_metric,
            created_at=now,
            package_versions=_collect_package_versions(),
        )
        self._persist(exp, [])

        cancel_event = threading.Event()
        with self._lock:
            self._cancel_flags[exp_id] = cancel_event

        if synchronous:
            self._run_experiment(exp_id, df, cancel_event)
            return self.get_experiment(exp_id)

        thread = threading.Thread(
            target=self._run_experiment,
            args=(exp_id, df, cancel_event),
            daemon=True,
        )
        thread.start()
        return exp

    def cancel(self, experiment_id: str) -> ExperimentResponse:
        with self._lock:
            flag = self._cancel_flags.get(experiment_id)
            if flag:
                flag.set()
        exp = self.get_experiment(experiment_id)
        if exp.status not in ("COMPLETED", "FAILED", "CANCELLED"):
            exp.stage_label = "Cancellation requested"
            self._persist(exp, self.get_events(experiment_id))
        return exp

    def get_experiment(self, experiment_id: str) -> ExperimentResponse:
        raw = self.storage.load_experiment(experiment_id)
        return ExperimentResponse.model_validate(raw["experiment"])

    def get_events(self, experiment_id: str) -> list[OperationEvent]:
        raw = self.storage.load_experiment(experiment_id)
        return [OperationEvent.model_validate(e) for e in raw.get("events", [])]

    def list_experiments(self, dataset_id: str | None = None) -> list[ExperimentResponse]:
        items: list[ExperimentResponse] = []
        for entry in self.storage.list_experiments(dataset_id=dataset_id):
            if "experiment" in entry:
                items.append(ExperimentResponse.model_validate(entry["experiment"]))
        return items

    def _persist(self, exp: ExperimentResponse, events: list[OperationEvent]) -> None:
        exp.event_count = len(events)
        self.storage.save_experiment(
            exp.experiment_id,
            {
                "experiment_id": exp.experiment_id,
                "dataset_id": exp.dataset_id,
                "created_at": exp.created_at,
                "experiment": exp.model_dump(),
                "events": [e.model_dump() for e in events],
            },
        )

    def _run_experiment(
        self,
        exp_id: str,
        df: pd.DataFrame,
        cancel_event: threading.Event,
    ) -> None:
        run_t0 = time.perf_counter()
        exp = self.get_experiment(exp_id)
        events: list[OperationEvent] = []
        seq = 0

        def add_event(**kwargs: Any) -> OperationEvent:
            nonlocal seq
            seq += 1
            ev = make_event(experiment_id=exp_id, sequence=seq, **kwargs)
            events.append(ev)
            return ev

        try:
            exp.status = "VALIDATING"
            exp.stage_label = "Validating dataset and configuration"
            exp.started_at = _now_iso()
            self._persist(exp, events)

            cfg = exp.config
            working = df.copy()

            # Drop duplicate rows only if explicitly requested
            if cfg.preprocessing_options.drop_duplicates:
                rows_before = len(working)
                working = working.drop_duplicates().reset_index(drop=True)
                removed_dups = rows_before - len(working)
                exp.dropped_duplicate_rows = removed_dups
                add_event(
                    operation_key="drop_duplicates",
                    explanation_key="drop_duplicates",
                    title="Drop exact duplicate rows",
                    status="applied",
                    input_summary={"rows_before": rows_before},
                    parameters={"drop_duplicates": True},
                    output_summary={"duplicates_removed": removed_dups, "rows_after": len(working)},
                    reason="User enabled duplicate removal prior to splitting.",
                )
            else:
                add_event(
                    operation_key="drop_duplicates",
                    explanation_key="drop_duplicates",
                    title="Drop exact duplicate rows",
                    status="skipped",
                    reason="Preserved raw rows because duplicate removal was left off.",
                )

            # Drop rows missing the target value
            missing_target_count = int(working[cfg.target_column].isna().sum())
            if missing_target_count > 0:
                working = working.dropna(subset=[cfg.target_column]).reset_index(drop=True)
                exp.dropped_target_missing_rows = missing_target_count
                add_event(
                    operation_key="drop_missing_target",
                    explanation_key="drop_missing_target",
                    title="Exclude rows missing target",
                    status="applied",
                    columns=[cfg.target_column],
                    input_summary={"missing_target_rows": missing_target_count},
                    parameters={"target_column": cfg.target_column},
                    output_summary={"rows_removed": missing_target_count, "rows_remaining": len(working)},
                    reason="Supervised training requires a known target value.",
                )

            features = cfg.included_features or []
            X = working[features].copy()
            y = working[cfg.target_column].copy()
            if cfg.task_type == "regression":
                y = pd.to_numeric(y, errors="coerce")
                valid_mask = y.notna()
                if not valid_mask.all():
                    dropped = int((~valid_mask).sum())
                    X = X.loc[valid_mask].reset_index(drop=True)
                    y = y.loc[valid_mask].reset_index(drop=True)
                    exp.dropped_target_missing_rows += dropped
                    exp.warnings.append(f"Dropped {dropped} non-numeric target row(s) for regression.")
            else:
                # Normalize classification target labels consistently to strings
                y = y.astype(str)

            if len(X) < 10:
                raise AppError("insufficient_rows", "Too few valid rows remain after target cleaning.")

            # Stratified holdout split when feasible (or explicit external test role!)
            stratified = False
            if cfg.test_dataset_id:
                ext_test_df = read_stored_dataframe(self.storage, cfg.test_dataset_id, self.settings)
                ext_test_df = ext_test_df.dropna(subset=[cfg.target_column]).reset_index(drop=True)
                X_train, y_train = X, y
                X_holdout = ext_test_df[features].copy()
                y_holdout = (
                    pd.to_numeric(ext_test_df[cfg.target_column], errors="coerce")
                    if cfg.task_type == "regression"
                    else ext_test_df[cfg.target_column].astype(str)
                )
                if cfg.task_type == "regression":
                    tm = y_holdout.notna()
                    X_holdout, y_holdout = X_holdout.loc[tm].reset_index(drop=True), y_holdout.loc[tm].reset_index(drop=True)
                split_t0 = time.perf_counter()
                exp.train_row_count = int(len(X_train))
                exp.holdout_row_count = int(len(X_holdout))
                add_event(
                    operation_key="train_holdout_split",
                    explanation_key="train_holdout_split",
                    title="External test dataset role",
                    status="applied",
                    columns=[cfg.target_column],
                    input_summary={"train_dataset_id": cfg.dataset_id, "test_dataset_id": cfg.test_dataset_id},
                    parameters={"role": "external_test", "random_seed": cfg.random_seed},
                    output_summary={"train_rows": int(len(X_train)), "holdout_rows": int(len(X_holdout))},
                    reason="Used user-assigned external test dataset strictly for final single-pass evaluation.",
                    duration_ms=(time.perf_counter() - split_t0) * 1000.0,
                )
            else:
                stratify_arg = None
                if cfg.task_type == "classification":
                    vc = y.value_counts()
                    if int(vc.min()) >= 2 and int(round(len(y) * cfg.test_size)) >= len(vc):
                        stratify_arg = y
                        stratified = True
                    else:
                        exp.warnings.append("Holdout split used random (unstratified) sampling due to rare class count.")

                split_t0 = time.perf_counter()
                X_train, X_holdout, y_train, y_holdout = train_test_split(
                    X,
                    y,
                    test_size=cfg.test_size,
                    random_state=cfg.random_seed,
                    stratify=stratify_arg,
                )
                exp.train_row_count = int(len(X_train))
                exp.holdout_row_count = int(len(X_holdout))
                add_event(
                    operation_key="train_holdout_split",
                    explanation_key="train_holdout_split",
                    title="Train / holdout split",
                    status="applied",
                    columns=[cfg.target_column],
                    input_summary={"total_rows": int(len(X))},
                    parameters={
                        "test_size": cfg.test_size,
                        "random_seed": cfg.random_seed,
                        "stratified": stratified,
                    },
                    output_summary={"train_rows": int(len(X_train)), "holdout_rows": int(len(X_holdout))},
                    reason="Reserve an untouched holdout set before fitting preprocessing or selecting models.",
                    duration_ms=(time.perf_counter() - split_t0) * 1000.0,
                )

            # Inspect preprocessing plan (fitted inside every CV fold — log exact parameters!)
            _, prep_meta = build_preprocessor(X_train, features, cfg.preprocessing_options)
            for grp in prep_meta["numeric_groups"]:
                cols = grp["columns"]
                miss_cnt = int(X_train[cols].isna().sum().sum())
                if grp["impute"] != "none":
                    add_event(
                        operation_key="numeric_imputation",
                        explanation_key="numeric_imputation",
                        title="Numeric imputation",
                        status="applied",
                        columns=cols,
                        input_summary={"missing_count": miss_cnt},
                        parameters={"strategy": grp["impute"], "fit_scope": "inside_cv_fold"},
                        output_summary={"imputer_configured": True},
                        reason="Fill missing numeric values strictly inside each training fold.",
                    )
                if cfg.preprocessing_options.outlier_strategy == "clip_iqr":
                    add_event(
                        operation_key="outlier_clipping",
                        explanation_key="outlier_clipping",
                        title="IQR outlier clipping",
                        status="applied",
                        columns=cols,
                        parameters={
                            "iqr_factor": cfg.preprocessing_options.outlier_iqr_factor,
                            "fit_scope": "inside_cv_fold",
                        },
                        reason="User opted into fold-safe IQR clipping without deleting rows.",
                    )
                if grp["scaling"] != "none":
                    add_event(
                        operation_key="numeric_scaling",
                        explanation_key="numeric_scaling",
                        title="Numeric scaling",
                        status="applied",
                        columns=cols,
                        parameters={"method": grp["scaling"], "fit_scope": "inside_cv_fold"},
                        reason="Scale numeric features inside each training fold for scale-sensitive algorithms.",
                    )

            for grp in prep_meta["categorical_groups"]:
                cols = grp["columns"]
                miss_cnt = int(X_train[cols].isna().sum().sum())
                add_event(
                    operation_key="categorical_imputation",
                    explanation_key="categorical_imputation",
                    title="Categorical imputation",
                    status="applied",
                    columns=cols,
                    input_summary={"missing_count": miss_cnt},
                    parameters={
                        "strategy": grp["impute"],
                        "fill_value": cfg.preprocessing_options.categorical_constant_fill
                        if grp["impute"] == "constant"
                        else None,
                        "fit_scope": "inside_cv_fold",
                    },
                    reason="Fill missing categorical values strictly inside each training fold.",
                )
                add_event(
                    operation_key="categorical_encoding",
                    explanation_key="categorical_encoding",
                    title="Categorical encoding",
                    status="applied",
                    columns=cols,
                    parameters={"method": grp["encoding"], "fit_scope": "inside_cv_fold"},
                    reason="Convert categorical values to numeric representations safely for unknown categories.",
                )

            if cfg.preprocessing_options.outlier_strategy == "none":
                add_event(
                    operation_key="outlier_clipping",
                    explanation_key="outlier_clipping",
                    title="Outlier handling",
                    status="skipped",
                    reason="Off by default to avoid silently modifying extreme valid measurements.",
                )

            # Configure cross-validation or external validation role
            if cfg.validation_dataset_id:
                ext_val_df = read_stored_dataframe(self.storage, cfg.validation_dataset_id, self.settings)
                ext_val_df = ext_val_df.dropna(subset=[cfg.target_column]).reset_index(drop=True)
                X_ext_val = ext_val_df[features].copy()
                y_ext_val = (
                    pd.to_numeric(ext_val_df[cfg.target_column], errors="coerce")
                    if cfg.task_type == "regression"
                    else ext_val_df[cfg.target_column].astype(str)
                )
                if cfg.task_type == "regression":
                    vm = y_ext_val.notna()
                    X_ext_val, y_ext_val = X_ext_val.loc[vm].reset_index(drop=True), y_ext_val.loc[vm].reset_index(drop=True)
                X_train_cv = pd.concat([X_train, X_ext_val], ignore_index=True)
                y_train_cv = pd.concat([y_train, y_ext_val], ignore_index=True)
                tr_idx = np.arange(len(X_train))
                va_idx = np.arange(len(X_train), len(X_train) + len(X_ext_val))

                class _SingleExternalSplit:
                    def split(self, _x: Any, _y: Any = None) -> Any:
                        yield tr_idx, va_idx

                splitter, actual_folds, strategy_label = (
                    _SingleExternalSplit(),
                    1,
                    f"External validation ({len(X_ext_val)} rows)",
                )
                X_train_for_cv, y_train_for_cv = X_train_cv, y_train_cv
                classes = (
                    sorted(pd.concat([y_train_cv, y_holdout]).unique().tolist())
                    if cfg.task_type == "classification"
                    else []
                )
            else:
                splitter, actual_folds, strategy_label, cv_warnings = make_cv_splitter(
                    cfg.task_type, y_train, cfg.cv_folds, cfg.random_seed
                )
                exp.warnings.extend(cv_warnings)
                X_train_for_cv, y_train_for_cv = X_train, y_train
                classes = (
                    sorted(pd.concat([y_train, y_holdout]).unique().tolist())
                    if cfg.task_type == "classification"
                    else []
                )
            exp.validation_strategy = strategy_label

            # Run candidate models
            exp.status = "RUNNING"
            exp.stage_label = "Training and cross-validating candidate models"
            candidates = get_models_for_keys(cfg.task_type, cfg.candidate_models)
            deadline = time.monotonic() + cfg.compute_budget_seconds
            self._persist(exp, events)

            for spec in candidates:
                if cancel_event.is_set():
                    exp.status = "CANCELLED"
                    exp.stage_label = "Experiment cancelled"
                    exp.completed_at = _now_iso()
                    exp.elapsed_ms = round((time.perf_counter() - run_t0) * 1000.0, 2)
                    self._persist(exp, events)
                    return

                # In automatic mode, avoid letting O(n^2–n^3) kernel models starve the budget on large tables.
                if (
                    cfg.mode == "guided"
                    and spec.key in ("svm_clf", "svr_reg")
                    and len(X_train_for_cv) > 5000
                ):
                    result = ModelResult(
                        model_key=spec.key,
                        display_name=spec.display_name,
                        is_baseline=spec.is_baseline,
                        status="skipped",
                        failure_reason="Skipped automatically on >5,000 rows to protect compute budget (select explicitly in Custom mode to force).",
                    )
                    dur_ms = 0.0
                else:
                    exp.current_model = spec.display_name
                    exp.stage_label = f"Evaluating {spec.display_name} ({actual_folds}-fold CV)"
                    self._persist(exp, events)

                    result, dur_ms = _evaluate_candidate_cv(
                        spec=spec,
                        df_sample=X_train,
                        X_train=X_train_for_cv,
                        y_train=y_train_for_cv,
                        feature_columns=features,
                        config=cfg,
                        splitter=splitter,
                        classes=classes,
                        deadline=deadline,
                        cancel_event=cancel_event,
                    )
                exp.models.append(result)
                primary_val = result.validation_metrics.get(cfg.primary_metric)
                add_event(
                    operation_key="model_cv",
                    explanation_key="model_cv",
                    title=f"Cross-validate {spec.display_name}",
                    status="applied" if result.status == "completed" else result.status,
                    input_summary={"train_rows": int(len(X_train))},
                    parameters={
                        "model_key": spec.key,
                        "model_name": spec.display_name,
                        "cv_folds": actual_folds,
                        "primary_metric": cfg.primary_metric,
                    },
                    output_summary={
                        "primary_cv_mean": primary_val.value if primary_val else None,
                        "primary_cv_std": primary_val.std if primary_val else None,
                        "fit_duration_ms": round(dur_ms, 2),
                        "error": result.failure_reason,
                    },
                    reason=spec.description,
                    duration_ms=dur_ms,
                )
                self._persist(exp, events)

            # Selection strictly by CV primary metric (never holdout!)
            exp.status = "SELECTING"
            exp.current_model = None
            exp.stage_label = "Selecting best observed model by CV metric"
            self._persist(exp, events)

            completed = [
                m
                for m in exp.models
                if m.status == "completed"
                and m.validation_metrics.get(cfg.primary_metric) is not None
                and m.validation_metrics[cfg.primary_metric].value is not None
            ]
            if not completed:
                raise AppError("all_models_failed", "No candidate model completed successfully.")

            # Prefer non-baseline if tied, otherwise highest sort key
            completed.sort(
                key=lambda m: (
                    _metric_sort_key(cfg.primary_metric, m.validation_metrics[cfg.primary_metric].value or 0.0),
                    0 if m.is_baseline else 1,
                ),
                reverse=True,
            )
            winner = completed[0]
            winner.selected = True
            exp.selected_model_key = winner.model_key
            exp.selected_model_name = winner.display_name

            add_event(
                operation_key="model_selection",
                explanation_key="model_selection",
                title="Select best observed candidate",
                status="applied",
                input_summary={"completed_models": len(completed)},
                parameters={"primary_metric": cfg.primary_metric, "selection_basis": "cv_only"},
                output_summary={
                    "selected_model_key": winner.model_key,
                    "selected_model_name": winner.display_name,
                    "cv_score": winner.validation_metrics[cfg.primary_metric].value,
                },
                reason="Rank completed candidates solely on cross-validation primary metric.",
            )

            # Sort leaderboard cleanly for UI display
            def _rank_order(m: ModelResult) -> tuple[int, float]:
                mv = m.validation_metrics.get(cfg.primary_metric)
                if m.status != "completed" or mv is None or mv.value is None:
                    return (0, float("-inf"))
                return (1, _metric_sort_key(cfg.primary_metric, mv.value))

            exp.models.sort(key=_rank_order, reverse=True)

            # Final evaluation once on untouched holdout
            exp.status = "FINAL_EVALUATION"
            exp.stage_label = f"Refitting {winner.display_name} and evaluating on holdout"
            self._persist(exp, events)

            spec_map = {s.key: s for s in candidates}
            winner_spec = spec_map[winner.model_key]
            final_t0 = time.perf_counter()
            final_preprocessor, _ = build_preprocessor(X_train, features, cfg.preprocessing_options)
            final_pipeline = Pipeline(
                [("preprocessor", final_preprocessor), ("model", winner_spec.factory(cfg.random_seed))]
            )

            # Optional fast hyperparameter tuning strictly inside training CV before touching holdout.
            if cfg.tune_best_model and winner_spec.tune_grid and not cancel_event.is_set():
                exp.stage_label = f"Quick-tuning {winner.display_name} hyperparameters"
                self._persist(exp, events)
                tune_t0 = time.perf_counter()
                try:
                    n_combos = 1
                    for vals in winner_spec.tune_grid.values():
                        n_combos *= len(vals)
                    n_iter = min(6, n_combos)
                    scoring = _sklearn_scoring(cfg.task_type, cfg.primary_metric, classes)
                    y_tune = y_train
                    # Binary classification string scorers in sklearn need matching pos_label when labels are strings.
                    search_cv = splitter
                    if cfg.task_type == "classification" and len(classes) == 2 and scoring in ("f1", "precision", "recall"):
                        y_tune = (y_train == classes[1]).astype(int)
                    search = RandomizedSearchCV(
                        final_pipeline,
                        param_distributions=winner_spec.tune_grid,
                        n_iter=n_iter,
                        cv=search_cv if not cfg.validation_dataset_id else 3,
                        scoring=scoring,
                        random_state=cfg.random_seed,
                        n_jobs=1,
                        error_score="raise",
                    )
                    search.fit(X_train, y_tune)
                    tuned_score = float(search.best_score_)
                    if cfg.primary_metric in LOWER_IS_BETTER_METRICS and tuned_score < 0:
                        tuned_score = -tuned_score
                    base_score = winner.validation_metrics[cfg.primary_metric].value
                    clean_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
                    improved = base_score is None or (
                        tuned_score < base_score
                        if cfg.primary_metric in LOWER_IS_BETTER_METRICS
                        else tuned_score > base_score
                    )
                    if improved:
                        tuned_model = winner_spec.factory(cfg.random_seed)
                        tuned_model.set_params(
                            **{
                                k.replace("model__", ""): v
                                for k, v in search.best_params_.items()
                            }
                        )
                        final_pipeline = Pipeline(
                            [
                                ("preprocessor", build_preprocessor(X_train, features, cfg.preprocessing_options)[0]),
                                ("model", tuned_model),
                            ]
                        )
                        winner.parameters = {**winner.parameters, **clean_params}
                    exp.tuning_summary = {
                        "model_name": winner.display_name,
                        "metric": cfg.primary_metric,
                        "before_cv": base_score,
                        "tuned_cv": round(tuned_score, 4),
                        "improved": improved,
                        "best_params": clean_params,
                        "iterations": n_iter,
                    }
                    add_event(
                        operation_key="hyperparameter_tuning",
                        explanation_key="model_cv",
                        title=f"Quick-tune {winner.display_name}",
                        status="applied" if improved else "skipped",
                        parameters={"n_iter": n_iter, "best_params": clean_params},
                        output_summary={"before_cv": base_score, "tuned_cv": round(tuned_score, 4), "improved": improved},
                        reason="Kept tuned parameters only if cross-validation score improved.",
                        duration_ms=(time.perf_counter() - tune_t0) * 1000.0,
                    )
                except Exception as tune_exc:
                    add_event(
                        operation_key="hyperparameter_tuning",
                        explanation_key="model_cv",
                        title=f"Quick-tune {winner.display_name}",
                        status="skipped",
                        output_summary={"error": type(tune_exc).__name__},
                        reason="Kept default candidate parameters after tuning skipped.",
                    )

            final_pipeline.fit(X_train, y_train)
            holdout_preds = final_pipeline.predict(X_holdout)

            if cfg.task_type == "classification":
                holdout_proba = _aligned_proba(final_pipeline, X_holdout, classes)
                winner.holdout_metrics = compute_classification_metrics(
                    y_holdout, holdout_preds, holdout_proba, classes
                )
                exp.confusion_matrix = build_confusion_matrix(y_holdout, holdout_preds, classes)
                exp.roc_curve, exp.pr_curve = build_binary_curves(y_holdout, holdout_proba, classes)
            else:
                winner.holdout_metrics = compute_regression_metrics(y_holdout, holdout_preds)
                exp.regression_diagnostic = build_regression_diagnostic(y_holdout, holdout_preds)

            exp.feature_importances = compute_feature_importances(
                final_pipeline, X_holdout, y_holdout, cfg.task_type, cfg.random_seed
            )

            hold_primary = winner.holdout_metrics.get(cfg.primary_metric)
            add_event(
                operation_key="final_evaluation",
                explanation_key="final_evaluation",
                title="Holdout test evaluation",
                status="applied",
                input_summary={"train_rows": int(len(X_train)), "holdout_rows": int(len(X_holdout))},
                parameters={"selected_model_name": winner.display_name, "primary_metric": cfg.primary_metric},
                output_summary={"holdout_primary_score": hold_primary.value if hold_primary else None},
                reason="Measure out-of-sample performance once on the untouched holdout set.",
                duration_ms=(time.perf_counter() - final_t0) * 1000.0,
            )

            # Generate reproducible export artifacts
            exp.stage_label = "Writing export artifacts"
            artifacts = self._write_artifacts(exp, events, working, final_pipeline)
            exp.artifacts = artifacts
            add_event(
                operation_key="artifact_export",
                explanation_key="artifact_export",
                title="Generate export artifacts",
                status="applied",
                output_summary={"artifact_count": len(artifacts), "kinds": [a.kind for a in artifacts]},
                reason="Persist cleaned CSV, complete fitted pipeline, manifest JSON, and HTML report.",
            )

            exp.status = "COMPLETED"
            exp.stage_label = "Completed"
            exp.completed_at = _now_iso()
            exp.elapsed_ms = round((time.perf_counter() - run_t0) * 1000.0, 2)
            self._persist(exp, events)

        except Exception as exc:
            exp.status = "FAILED"
            exp.stage_label = "Failed"
            exp.current_model = None
            exp.error_message = str(exc) if isinstance(exc, AppError) else f"Experiment failed: {type(exc).__name__}"
            exp.completed_at = _now_iso()
            exp.elapsed_ms = round((time.perf_counter() - run_t0) * 1000.0, 2)
            add_event(
                operation_key="experiment_failed",
                title="Experiment failed",
                status="failed",
                output_summary={"error": exp.error_message},
                reason=exp.error_message,
            )
            self._persist(exp, events)
        finally:
            with self._lock:
                self._cancel_flags.pop(exp_id, None)

    def _register_artifact(
        self,
        *,
        exp_id: str,
        kind: str,
        filename: str,
        media_type: str,
        content_bytes: bytes,
        description: str,
        warning: str | None = None,
    ) -> ArtifactInfo:
        art_id = generate_id()
        path = self.storage.artifact_file_path(exp_id, filename)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content_bytes)
        info = ArtifactInfo(
            artifact_id=art_id,
            experiment_id=exp_id,
            kind=kind,  # type: ignore[arg-type]
            filename=filename,
            media_type=media_type,
            size_bytes=len(content_bytes),
            description=description,
            warning=warning,
            created_at=_now_iso(),
        )
        self.storage.save_artifact_index(art_id, {**info.model_dump(), "path": str(path)})
        return info

    def _write_artifacts(
        self,
        exp: ExperimentResponse,
        events: list[OperationEvent],
        working_df: pd.DataFrame,
        final_pipeline: Pipeline,
    ) -> list[ArtifactInfo]:
        artifacts: list[ArtifactInfo] = []

        # 1. Cleaned dataset CSV (formula-injection neutralized)
        cleaned_df = build_exported_cleaned_dataframe(working_df, exp.config.preprocessing_options)
        safe_df = cleaned_df.map(neutralize_csv_cell)
        csv_bytes = safe_df.to_csv(index=False).encode("utf-8")
        artifacts.append(
            self._register_artifact(
                exp_id=exp.experiment_id,
                kind="cleaned_dataset",
                filename=f"datapilot_{exp.experiment_id}_cleaned.csv",
                media_type="text/csv",
                content_bytes=csv_bytes,
                description="Human-readable CSV with documented imputation and optional duplicate removal applied.",
                warning="Spreadsheet formula prefixes (=, +, -, @) are prefixed with a single quote for safe opening.",
            )
        )

        # 2. Complete fitted sklearn Pipeline (.joblib)
        buf = io.BytesIO()
        joblib.dump(final_pipeline, buf)
        artifacts.append(
            self._register_artifact(
                exp_id=exp.experiment_id,
                kind="pipeline",
                filename=f"datapilot_{exp.experiment_id}_pipeline.joblib",
                media_type="application/octet-stream",
                content_bytes=buf.getvalue(),
                description=(
                    f"Complete fitted preprocessing + {exp.selected_model_name} pipeline accepting raw original-schema rows."
                ),
                warning="Security notice: joblib/pickle files are executable serialization formats. Load only artifacts from trusted sources.",
            )
        )

        # 3. Reproducible experiment manifest JSON
        manifest = {
            "experiment_id": exp.experiment_id,
            "created_at": exp.created_at,
            "dataset_id": exp.dataset_id,
            "dataset_filename": exp.dataset_filename,
            "dataset_fingerprint_sha256": exp.dataset_fingerprint,
            "config": exp.config.model_dump(),
            "validation_strategy": exp.validation_strategy,
            "train_row_count": exp.train_row_count,
            "holdout_row_count": exp.holdout_row_count,
            "selected_model_key": exp.selected_model_key,
            "selected_model_name": exp.selected_model_name,
            "package_versions": exp.package_versions,
            "models": [m.model_dump() for m in exp.models],
            "warnings": exp.warnings,
            "events": [e.model_dump() for e in events],
        }
        artifacts.append(
            self._register_artifact(
                exp_id=exp.experiment_id,
                kind="manifest",
                filename=f"datapilot_{exp.experiment_id}_manifest.json",
                media_type="application/json",
                content_bytes=json.dumps(manifest, indent=2, default=str).encode("utf-8"),
                description="Full reproducibility manifest: fingerprint, config, seed, package versions, metrics, and event log.",
            )
        )

        # 4. Standalone HTML report
        report_html = _render_html_report(exp, events)
        artifacts.append(
            self._register_artifact(
                exp_id=exp.experiment_id,
                kind="report",
                filename=f"datapilot_{exp.experiment_id}_report.html",
                media_type="text/html",
                content_bytes=report_html.encode("utf-8"),
                description="Standalone experiment summary report with leaderboard and recorded timeline.",
            )
        )
        return artifacts
