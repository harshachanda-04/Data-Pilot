from __future__ import annotations

from typing import Any


def _fmt_cols(columns: list[str]) -> str:
    if not columns:
        return "no columns"
    if len(columns) <= 4:
        return ", ".join(columns)
    return f"{', '.join(columns[:4])} (+{len(columns) - 4} more)"


def render_event_explanation(
    *,
    explanation_key: str,
    title: str,
    status: str,
    columns: list[str],
    input_summary: dict[str, Any],
    parameters: dict[str, Any],
    output_summary: dict[str, Any],
    reason: str,
    warnings: list[str],
) -> str:
    """Deterministic plain-language explanation built strictly from recorded event data."""
    if status == "skipped":
        return f"{title} was skipped. {reason}".strip()
    if status == "failed":
        err = output_summary.get("error") or reason or "An unexpected error occurred."
        return f"{title} failed and was not applied. Reason: {err}"

    if explanation_key == "numeric_imputation":
        missing = input_summary.get("missing_count", 0)
        strategy = parameters.get("strategy", "median")
        if missing == 0:
            return (
                f"No missing values were found in {_fmt_cols(columns)}. "
                f"The {strategy} imputer is still fitted inside each training fold in case future input rows contain missing values."
            )
        extra = (
            "Median is less affected by extreme values than the mean."
            if strategy == "median"
            else "Mean uses the average of observed training values."
            if strategy == "mean"
            else "Most-frequent fills with the most common observed training value."
        )
        return (
            f"{missing} missing value(s) detected across {_fmt_cols(columns)}. "
            f"The {strategy} statistic is calculated from training data and used to fill missing entries. "
            f"{extra} During cross-validation, this is recalculated inside each training fold to avoid leakage."
        )

    if explanation_key == "categorical_imputation":
        missing = input_summary.get("missing_count", 0)
        strategy = parameters.get("strategy", "most_frequent")
        fill_value = parameters.get("fill_value")
        desc = (
            f"the constant token '{fill_value}'"
            if strategy == "constant" and fill_value is not None
            else "the most frequent observed category"
        )
        return (
            f"{missing} missing value(s) detected across {_fmt_cols(columns)}. "
            f"Missing entries are filled with {desc}, fitted inside each training fold to prevent leakage."
        )

    if explanation_key == "categorical_encoding":
        method = parameters.get("method", "onehot")
        if method == "onehot":
            return (
                f"Encoded {len(columns)} categorical column(s) ({_fmt_cols(columns)}) using One-Hot Encoding "
                f"with handle_unknown='ignore', so unseen categories at prediction time produce all-zero indicators instead of crashing."
            )
        return (
            f"Encoded {len(columns)} categorical column(s) ({_fmt_cols(columns)}) using Ordinal Encoding "
            f"with unknown categories mapped to {parameters.get('unknown_value', -1)}."
        )

    if explanation_key == "numeric_scaling":
        method = parameters.get("method", "standard")
        if method == "standard":
            return (
                f"Standardized {len(columns)} numeric column(s) ({_fmt_cols(columns)}) to zero mean and unit variance "
                f"using StandardScaler fitted strictly on each training fold."
            )
        if method == "minmax":
            return (
                f"Rescaled {len(columns)} numeric column(s) ({_fmt_cols(columns)}) to the [0, 1] range "
                f"using MinMaxScaler fitted strictly on each training fold."
            )
        return f"Left {len(columns)} numeric column(s) ({_fmt_cols(columns)}) unscaled."

    if explanation_key == "outlier_clipping":
        factor = parameters.get("iqr_factor", 1.5)
        return (
            f"Configured IQR clipping (factor={factor}) on {len(columns)} numeric column(s) ({_fmt_cols(columns)}). "
            f"Lower and upper bounds are learned strictly from each training fold without deleting rows."
        )

    if explanation_key == "drop_duplicates":
        removed = output_summary.get("duplicates_removed", 0)
        return (
            f"Removed {removed} exact duplicate row(s) before splitting "
            f"({input_summary.get('rows_before', '?')} -> {output_summary.get('rows_after', '?')} rows)."
        )

    if explanation_key == "drop_missing_target":
        removed = output_summary.get("rows_removed", 0)
        return (
            f"Dropped {removed} row(s) where target '{parameters.get('target_column', '')}' was missing, "
            f"because supervised learning requires a known target value."
        )

    if explanation_key == "train_holdout_split":
        train_n = output_summary.get("train_rows", "?")
        test_n = output_summary.get("holdout_rows", "?")
        test_size = parameters.get("test_size", 0.2)
        seed = parameters.get("random_seed", 42)
        stratified = parameters.get("stratified", False)
        strat_note = "stratified by class" if stratified else "unstratified"
        return (
            f"Split dataset into {train_n} training rows and {test_n} holdout test rows "
            f"(test_size={test_size}, {strat_note}, random_seed={seed}). "
            f"The holdout set is held untouched until after model selection finishes."
        )

    if explanation_key == "model_cv":
        name = parameters.get("model_name", title)
        metric = parameters.get("primary_metric", "")
        score = output_summary.get("primary_cv_mean")
        std = output_summary.get("primary_cv_std")
        folds = parameters.get("cv_folds", "?")
        score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "unavailable"
        std_str = f" ± {std:.4f}" if isinstance(std, (int, float)) else ""
        return (
            f"Evaluated {name} using {folds}-fold cross-validation. "
            f"Primary metric ({metric}): {score_str}{std_str} "
            f"(fit + CV time: {output_summary.get('fit_duration_ms', 0):.0f} ms)."
        )

    if explanation_key == "model_selection":
        winner = output_summary.get("selected_model_name", "unknown")
        metric = parameters.get("primary_metric", "")
        score = output_summary.get("cv_score")
        score_str = f"{score:.4f}" if isinstance(score, (int, float)) else "n/a"
        return (
            f"Selected {winner} because it achieved the best observed cross-validation {metric} ({score_str}) "
            f"among {input_summary.get('completed_models', 0)} completed candidate(s). "
            f"Holdout scores were not used for selection."
        )

    if explanation_key == "final_evaluation":
        winner = parameters.get("selected_model_name", "selected model")
        metric = parameters.get("primary_metric", "")
        holdout_score = output_summary.get("holdout_primary_score")
        score_str = f"{holdout_score:.4f}" if isinstance(holdout_score, (int, float)) else "unavailable"
        return (
            f"Refit the complete preprocessing + {winner} pipeline on all {input_summary.get('train_rows', '?')} training rows "
            f"and evaluated once on the untouched {input_summary.get('holdout_rows', '?')}-row holdout set. "
            f"Holdout {metric}: {score_str}."
        )

    if explanation_key == "artifact_export":
        count = output_summary.get("artifact_count", 0)
        return (
            f"Generated {count} reproducible export artifact(s): cleaned dataset CSV, fitted scikit-learn pipeline (.joblib), "
            f"experiment manifest JSON, and standalone HTML report."
        )

    if warnings:
        return f"{reason} Warnings: {'; '.join(warnings)}"
    return reason
