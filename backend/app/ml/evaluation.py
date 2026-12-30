from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold

from app.schemas.experiment import (
    ConfusionMatrixData,
    CurvePointSeries,
    FeatureImportanceItem,
    MetricValue,
    RegressionDiagnostic,
)


def _round_or_none(val: float | None) -> float | None:
    if val is None or math.isnan(val) or math.isinf(val):
        return None
    return round(float(val), 4)


def make_cv_splitter(
    task_type: str,
    y: pd.Series,
    requested_folds: int,
    random_seed: int,
) -> tuple[Any, int, str, list[str]]:
    warnings: list[str] = []
    if task_type == "classification":
        counts = y.value_counts()
        min_class = int(counts.min())
        if min_class >= 2:
            folds = min(requested_folds, min_class)
            if folds < requested_folds:
                warnings.append(
                    f"Reduced CV folds from {requested_folds} to {folds} because the smallest class has {min_class} training sample(s)."
                )
            return (
                StratifiedKFold(n_splits=folds, shuffle=True, random_state=random_seed),
                folds,
                f"Stratified {folds}-Fold Cross-Validation",
                warnings,
            )
        folds = min(requested_folds, max(2, len(y) // 2))
        warnings.append(
            "Smallest class has fewer than 2 training samples; fell back to unstratified K-Fold CV."
        )
        return (
            KFold(n_splits=folds, shuffle=True, random_state=random_seed),
            folds,
            f"{folds}-Fold Cross-Validation (unstratified fallback)",
            warnings,
        )

    folds = min(requested_folds, max(2, len(y) // 2))
    if folds < requested_folds:
        warnings.append(f"Reduced CV folds from {requested_folds} to {folds} due to small training size.")
    return (
        KFold(n_splits=folds, shuffle=True, random_state=random_seed),
        folds,
        f"{folds}-Fold Cross-Validation",
        warnings,
    )


def compute_classification_metrics(
    y_true: Any,
    y_pred: Any,
    y_proba: np.ndarray | None,
    classes: list[Any],
) -> dict[str, MetricValue]:
    is_binary = len(classes) == 2
    avg = "binary" if is_binary else "weighted"
    pos_label = classes[1] if is_binary else None

    f1_kwargs: dict[str, Any] = {"average": avg, "zero_division": 0}
    if is_binary:
        f1_kwargs["pos_label"] = pos_label

    metrics: dict[str, MetricValue] = {
        "accuracy": MetricValue(value=_round_or_none(accuracy_score(y_true, y_pred))),
        "balanced_accuracy": MetricValue(value=_round_or_none(balanced_accuracy_score(y_true, y_pred))),
        "precision": MetricValue(value=_round_or_none(precision_score(y_true, y_pred, **f1_kwargs))),
        "recall": MetricValue(value=_round_or_none(recall_score(y_true, y_pred, **f1_kwargs))),
        "f1": MetricValue(value=_round_or_none(f1_score(y_true, y_pred, **f1_kwargs))),
    }

    if y_proba is None:
        metrics["roc_auc"] = MetricValue(unavailable_reason="Model does not expose class probabilities.")
        if is_binary:
            metrics["pr_auc"] = MetricValue(unavailable_reason="Model does not expose class probabilities.")
    else:
        present = np.unique(y_true)
        if len(present) < len(classes):
            reason = "Not all classes present in evaluation fold."
            metrics["roc_auc"] = MetricValue(unavailable_reason=reason)
            if is_binary:
                metrics["pr_auc"] = MetricValue(unavailable_reason=reason)
        else:
            try:
                if is_binary:
                    pos_score = y_proba[:, 1]
                    y_bin = np.asarray(y_true == pos_label, dtype=int)
                    metrics["roc_auc"] = MetricValue(value=_round_or_none(roc_auc_score(y_bin, pos_score)))
                    metrics["pr_auc"] = MetricValue(value=_round_or_none(average_precision_score(y_bin, pos_score)))
                else:
                    metrics["roc_auc"] = MetricValue(
                        value=_round_or_none(
                            roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted", labels=classes)
                        )
                    )
            except ValueError as exc:
                metrics["roc_auc"] = MetricValue(unavailable_reason=str(exc))

    return metrics


def compute_regression_metrics(y_true: Any, y_pred: Any) -> dict[str, MetricValue]:
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    metrics: dict[str, MetricValue] = {
        "rmse": MetricValue(value=_round_or_none(root_mean_squared_error(y_t, y_p))),
        "mae": MetricValue(value=_round_or_none(mean_absolute_error(y_t, y_p))),
        "r2": MetricValue(value=_round_or_none(r2_score(y_t, y_p))),
    }
    if np.any(y_t == 0):
        metrics["mape"] = MetricValue(unavailable_reason="Target contains zero values.")
    else:
        metrics["mape"] = MetricValue(value=_round_or_none(mean_absolute_percentage_error(y_t, y_p) * 100.0))
    return metrics


def aggregate_fold_metrics(fold_results: list[dict[str, MetricValue]]) -> dict[str, MetricValue]:
    if not fold_results:
        return {}
    keys = list(fold_results[0].keys())
    aggregated: dict[str, MetricValue] = {}
    for k in keys:
        vals = [f[k].value for f in fold_results if k in f and f[k].value is not None]
        if vals:
            aggregated[k] = MetricValue(
                value=_round_or_none(float(np.mean(vals))),
                std=_round_or_none(float(np.std(vals))),
            )
        else:
            reasons = [f[k].unavailable_reason for f in fold_results if k in f and f[k].unavailable_reason]
            aggregated[k] = MetricValue(
                unavailable_reason=reasons[0] if reasons else "Unavailable in cross-validation."
            )
    return aggregated


def build_confusion_matrix(y_true: Any, y_pred: Any, classes: list[Any]) -> ConfusionMatrixData:
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    return ConfusionMatrixData(
        labels=[str(c) for c in classes],
        matrix=[[int(v) for v in row] for row in cm.tolist()],
    )


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 120) -> tuple[list[float], list[float]]:
    if len(x) > max_points:
        idx = np.linspace(0, len(x) - 1, num=max_points, dtype=int)
        x, y = x[idx], y[idx]
    return [round(float(v), 4) for v in x.tolist()], [round(float(v), 4) for v in y.tolist()]


def build_binary_curves(
    y_true: Any,
    y_proba: np.ndarray | None,
    classes: list[Any],
) -> tuple[CurvePointSeries | None, CurvePointSeries | None]:
    if y_proba is None or len(classes) != 2:
        return None, None
    pos_label = classes[1]
    y_bin = np.asarray(np.asarray(y_true) == pos_label, dtype=int)
    if len(np.unique(y_bin)) < 2:
        return None, None
    pos_score = y_proba[:, 1]
    fpr, tpr, _ = roc_curve(y_bin, pos_score)
    roc_x, roc_y = _downsample_xy(fpr, tpr)
    roc = CurvePointSeries(
        x=roc_x,
        y=roc_y,
        score=_round_or_none(roc_auc_score(y_bin, pos_score)),
        label=f"Positive class: {pos_label}",
    )
    prec, rec, _ = precision_recall_curve(y_bin, pos_score)
    pr_x, pr_y = _downsample_xy(rec, prec)
    pr = CurvePointSeries(
        x=pr_x,
        y=pr_y,
        score=_round_or_none(average_precision_score(y_bin, pos_score)),
        label=f"Positive class: {pos_label}",
    )
    return roc, pr


def build_regression_diagnostic(
    y_true: Any, y_pred: Any, max_points: int = 250
) -> RegressionDiagnostic:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    residuals = actual - predicted
    if len(actual) > max_points:
        idx = np.linspace(0, len(actual) - 1, num=max_points, dtype=int)
        actual = actual[idx]
        predicted = predicted[idx]
        residuals = residuals[idx]
    return RegressionDiagnostic(
        actual=[round(float(v), 4) for v in actual.tolist()],
        predicted=[round(float(v), 4) for v in predicted.tolist()],
        residuals=[round(float(v), 4) for v in residuals.tolist()],
    )


def compute_feature_importances(
    pipeline: Any,
    X_holdout: pd.DataFrame,
    y_holdout: Any,
    task_type: str,
    random_seed: int,
    max_features: int = 15,
) -> list[FeatureImportanceItem]:
    """Use permutation importance on original input columns so scores remain human-readable."""
    if len(X_holdout) < 5 or len(X_holdout.columns) == 0:
        return []
    scoring = "f1_weighted" if task_type == "classification" else "neg_root_mean_squared_error"
    try:
        res = permutation_importance(
            pipeline,
            X_holdout,
            y_holdout,
            n_repeats=5,
            random_state=random_seed,
            scoring=scoring,
            n_jobs=1,
        )
        items = [
            FeatureImportanceItem(
                feature=str(col),
                importance=round(float(imp), 5),
                method="permutation_importance_holdout",
            )
            for col, imp in zip(X_holdout.columns, res.importances_mean)
        ]
        items.sort(key=lambda x: abs(x.importance), reverse=True)
        return items[:max_features]
    except Exception:
        return []
