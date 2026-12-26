from __future__ import annotations

import pandas as pd

from app.core.errors import AppError
from app.schemas.dataset import DataWarning, TargetCheckResponse, ValueCount

CLASSIFICATION_METRICS = [
    {"key": "f1", "label": "F1 Score", "description": "Balances precision and recall; strong default for imbalanced classes."},
    {"key": "accuracy", "label": "Accuracy", "description": "Fraction of correct predictions; best when classes are balanced."},
    {"key": "balanced_accuracy", "label": "Balanced Accuracy", "description": "Average recall across classes; accounts for imbalance."},
    {"key": "roc_auc", "label": "ROC-AUC", "description": "Ranking quality across thresholds (requires class probabilities)."},
    {"key": "precision", "label": "Precision", "description": "Share of predicted positives that are truly positive."},
    {"key": "recall", "label": "Recall", "description": "Share of actual positives successfully detected."},
]

REGRESSION_METRICS = [
    {"key": "rmse", "label": "RMSE", "description": "Root mean squared error; penalizes large errors (lower is better)."},
    {"key": "mae", "label": "MAE", "description": "Mean absolute error; robust average error magnitude (lower is better)."},
    {"key": "r2", "label": "R²", "description": "Proportion of target variance explained (1.0 is perfect, 0 matches mean)."},
    {"key": "mape", "label": "MAPE", "description": "Mean absolute percentage error (unavailable if target contains 0)."},
]

LOWER_IS_BETTER_METRICS = {"rmse", "mae", "mape"}


def valid_metrics_for_task(task_type: str) -> set[str]:
    source = CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS
    return {m["key"] for m in source}


def detect_task(df: pd.DataFrame, target_column: str) -> TargetCheckResponse:
    if target_column not in df.columns:
        raise AppError(
            "target_not_found",
            f"Target column '{target_column}' was not found in this dataset.",
            status_code=400,
        )

    series = df[target_column]
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    unique_count = int(non_null.nunique())
    warnings: list[DataWarning] = []
    class_distribution: list[ValueCount] = []
    leakage_candidates: list[str] = []

    if missing_count > 0:
        warnings.append(
            DataWarning(
                code="target_missing",
                severity="warning",
                column=target_column,
                message=f"{missing_count} row(s) have a missing target value and will be excluded from training.",
            )
        )

    if len(non_null) < 10:
        return TargetCheckResponse(
            target_column=target_column,
            suggested_task="classification",
            confidence="low",
            needs_confirmation=True,
            reason="Fewer than 10 non-null target rows exist.",
            recommended_metric="f1",
            available_metrics=CLASSIFICATION_METRICS,
            target_missing_count=missing_count,
            target_unique_count=unique_count,
            warnings=warnings,
            recommended_cv_folds=2,
            can_train=False,
            blocking_reason="Need at least 10 rows with a non-null target value to split and validate a model.",
        )

    if unique_count < 2:
        return TargetCheckResponse(
            target_column=target_column,
            suggested_task="classification",
            confidence="low",
            needs_confirmation=True,
            reason="Target column has only one unique value.",
            recommended_metric="f1",
            available_metrics=CLASSIFICATION_METRICS,
            target_missing_count=missing_count,
            target_unique_count=unique_count,
            warnings=warnings,
            recommended_cv_folds=2,
            can_train=False,
            blocking_reason="Target column must have at least 2 distinct values.",
        )

    is_numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    if not is_numeric:
        suggested = "classification"
        confidence = "high" if unique_count <= 20 else "low"
        needs_confirmation = unique_count > 20
        reason = f"Target is non-numeric with {unique_count} distinct class(es)."
    else:
        is_integer_like = bool((non_null.dropna().astype(float) % 1 == 0).all())
        if unique_count == 2:
            suggested = "classification"
            confidence = "high"
            needs_confirmation = False
            reason = "Numeric target has exactly 2 distinct values (binary classification)."
        elif is_integer_like and unique_count <= 15 and (unique_count / len(non_null)) < 0.2:
            suggested = "classification"
            confidence = "medium"
            needs_confirmation = True
            reason = f"Target has {unique_count} integer values; could be multiclass classification or discrete regression."
        else:
            suggested = "regression"
            confidence = "high" if unique_count > 20 else "medium"
            needs_confirmation = unique_count <= 20
            reason = f"Continuous numeric target with {unique_count} unique values."

    recommended_metric = "rmse" if suggested == "regression" else "f1"
    available = REGRESSION_METRICS if suggested == "regression" else CLASSIFICATION_METRICS
    cv_folds = 5
    can_train = True
    blocking_reason: str | None = None

    if suggested == "classification":
        vc = non_null.astype(str).value_counts()
        class_distribution = [ValueCount(value=str(k)[:60], count=int(v)) for k, v in vc.head(20).items()]
        min_class = int(vc.min())
        max_class = int(vc.max())
        if unique_count > 50:
            can_train = False
            blocking_reason = f"Classification target has {unique_count} unique classes; check if this is an ID column or switch to regression."
        elif min_class < 2:
            warnings.append(
                DataWarning(
                    code="rare_class",
                    severity="warning",
                    column=target_column,
                    message=f"Smallest class has only {min_class} sample(s); stratified CV may fall back to K-Fold.",
                )
            )
            cv_folds = 3
        else:
            cv_folds = min(5, max(2, min_class))
            if max_class / max(min_class, 1) >= 2.0:
                recommended_metric = "f1"
                warnings.append(
                    DataWarning(
                        code="class_imbalance",
                        severity="warning",
                        column=target_column,
                        message=f"Class imbalance detected (largest/smallest ratio {max_class / min_class:.1f}:1). F1 or Balanced Accuracy is recommended over Accuracy.",
                    )
                )
            else:
                recommended_metric = "f1" if unique_count == 2 else "accuracy"

        # Simple leakage check: feature with 1:1 unique match or exact duplicate
        for col in df.columns:
            if col == target_column:
                continue
            if df[col].equals(series):
                leakage_candidates.append(col)
                warnings.append(
                    DataWarning(
                        code="potential_leakage",
                        severity="error",
                        column=col,
                        message=f"'{col}' is identical to target '{target_column}'. Exclude it to prevent target leakage.",
                    )
                )
    else:
        cv_folds = min(5, max(2, len(non_null) // 10))
        num_target = pd.to_numeric(non_null, errors="coerce")
        if (num_target == 0).any():
            warnings.append(
                DataWarning(
                    code="zero_target_mape",
                    severity="info",
                    column=target_column,
                    message="Target contains zero values; MAPE will be marked unavailable.",
                )
            )
        # Pearson correlation leakage warning for numeric features
        valid_mask = num_target.notna()
        for col in df.columns:
            if col == target_column:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                feat = pd.to_numeric(df[col], errors="coerce")
                pair = pd.concat([feat[valid_mask], num_target[valid_mask]], axis=1).dropna()
                if len(pair) >= 10 and pair.iloc[:, 0].std() > 0 and pair.iloc[:, 1].std() > 0:
                    corr = abs(float(pair.iloc[:, 0].corr(pair.iloc[:, 1])))
                    if corr >= 0.985:
                        leakage_candidates.append(col)
                        warnings.append(
                            DataWarning(
                                code="potential_leakage",
                                severity="warning",
                                column=col,
                                message=f"'{col}' has very high correlation (|r|={corr:.3f}) with '{target_column}'. Check for target leakage.",
                            )
                        )

    return TargetCheckResponse(
        target_column=target_column,
        suggested_task=suggested,
        confidence=confidence,
        needs_confirmation=needs_confirmation,
        reason=reason,
        recommended_metric=recommended_metric,
        available_metrics=available,
        target_missing_count=missing_count,
        target_unique_count=unique_count,
        class_distribution=class_distribution,
        warnings=warnings,
        leakage_candidates=leakage_candidates,
        recommended_cv_folds=cv_folds,
        can_train=can_train,
        blocking_reason=blocking_reason,
    )
