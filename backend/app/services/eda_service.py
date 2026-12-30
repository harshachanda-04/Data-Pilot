from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from app.services.profiling_service import infer_column_type


def _num_or_none(val: Any, digits: int = 4) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, digits)


def _skew_label(skew: float | None) -> str:
    if skew is None:
        return "n/a"
    a = abs(skew)
    if a < 0.5:
        return "symmetric"
    if a < 1.0:
        return "moderately skewed"
    return "highly skewed"


def _corr_block(df: pd.DataFrame, num_cols: list[str], method: str) -> dict[str, Any]:
    cols = num_cols[:20]
    if len(cols) < 2:
        return {"method": method, "columns": cols, "matrix": [], "strong_pairs": []}
    num_df = df[cols].apply(pd.to_numeric, errors="coerce")
    corr = num_df.corr(method=method)
    matrix: list[list[float | None]] = []
    strong: list[dict[str, Any]] = []
    for i, c1 in enumerate(cols):
        row: list[float | None] = []
        for j, c2 in enumerate(cols):
            v = _num_or_none(corr.iat[i, j], 3)
            row.append(v)
            if j > i and v is not None and abs(v) >= 0.4:
                strong.append({"col_a": c1, "col_b": c2, "r": v})
        matrix.append(row)
    strong.sort(key=lambda x: abs(x["r"]), reverse=True)
    return {"method": method, "columns": cols, "matrix": matrix, "strong_pairs": strong[:15]}


def compute_automated_eda(df: pd.DataFrame) -> dict[str, Any]:
    """Compute transparent automated EDA using Pandas, NumPy, and SciPy."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    total_cells = max(row_count * col_count, 1)

    types: dict[str, str] = {str(c): infer_column_type(df[c]) for c in df.columns}
    num_cols = [str(c) for c in df.columns if types[str(c)] == "numeric"]
    cat_cols = [str(c) for c in df.columns if types[str(c)] in ("categorical", "boolean")]

    # 1. Missing value analysis + compact missingness matrix heatmap
    missing_cols: list[dict[str, Any]] = []
    total_missing = int(df.isna().sum().sum())
    cols_with_missing: list[str] = []
    for c in df.columns:
        mc = int(df[c].isna().sum())
        mp = round((mc / max(row_count, 1)) * 100.0, 2)
        missing_cols.append({"column": str(c), "missing_count": mc, "missing_pct": mp})
        if mc > 0:
            cols_with_missing.append(str(c))
    missing_cols.sort(key=lambda x: x["missing_pct"], reverse=True)

    missing_matrix: dict[str, Any] | None = None
    if cols_with_missing and row_count > 0:
        sample_rows = min(row_count, 60)
        idx = np.linspace(0, row_count - 1, num=sample_rows, dtype=int)
        sub_cols = cols_with_missing[:16]
        z = df.iloc[idx][sub_cols].isna().astype(int).to_numpy().tolist()
        missing_matrix = {
            "columns": sub_cols,
            "row_indices": [int(i) for i in idx.tolist()],
            "matrix": z,
        }

    # 2. Statistical distribution & normality analysis + 3. Outlier detection (IQR & Z-score)
    distributions: list[dict[str, Any]] = []
    outliers: list[dict[str, Any]] = []
    highly_skewed_count = 0
    high_outlier_cols = 0

    for col in num_cols:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        if len(series) == 0:
            continue
        arr = series.to_numpy(dtype=float)
        mean_v = float(np.mean(arr))
        std_v = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        q1, med, q3 = np.percentile(arr, [25, 50, 75])
        iqr = float(q3 - q1)
        zeros = int(np.sum(arr == 0))

        skew_v = _num_or_none(stats.skew(arr, bias=False)) if len(arr) >= 3 and std_v > 0 else 0.0
        kurt_v = _num_or_none(stats.kurtosis(arr, bias=False)) if len(arr) >= 4 and std_v > 0 else 0.0
        if skew_v is not None and abs(skew_v) >= 1.0:
            highly_skewed_count += 1

        normality_test = "n/a"
        normality_p: float | None = None
        is_normal: bool | None = None
        if std_v > 0 and 8 <= len(arr) <= 5000:
            try:
                sample = arr if len(arr) <= 500 else arr[np.linspace(0, len(arr) - 1, 500, dtype=int)]
                if len(sample) <= 500:
                    _, pval = stats.shapiro(sample)
                    normality_test = "Shapiro-Wilk"
                else:
                    _, pval = stats.normaltest(sample)
                    normality_test = "D'Agostino-Pearson"
                normality_p = _num_or_none(pval, 4)
                is_normal = bool(pval >= 0.05)
            except Exception:
                pass
        elif std_v > 0 and len(arr) > 5000:
            try:
                _, pval = stats.normaltest(arr)
                normality_test = "D'Agostino-Pearson"
                normality_p = _num_or_none(pval, 4)
                is_normal = bool(pval >= 0.05)
            except Exception:
                pass

        cv = _num_or_none((std_v / abs(mean_v)) if mean_v != 0 else None, 3)
        distributions.append(
            {
                "column": col,
                "count": int(len(arr)),
                "mean": _num_or_none(mean_v),
                "median": _num_or_none(med),
                "std": _num_or_none(std_v),
                "min": _num_or_none(np.min(arr)),
                "max": _num_or_none(np.max(arr)),
                "iqr": _num_or_none(iqr),
                "cv": cv,
                "zeros_count": zeros,
                "skewness": skew_v,
                "skew_label": _skew_label(skew_v),
                "kurtosis": kurt_v,
                "normality_test": normality_test,
                "normality_p": normality_p,
                "looks_normal": is_normal,
            }
        )

        # Outliers: IQR rule & Z-score (|z| > 3)
        low_b = float(q1 - 1.5 * iqr)
        high_b = float(q3 + 1.5 * iqr)
        iqr_mask = (arr < low_b) | (arr > high_b)
        iqr_cnt = int(np.sum(iqr_mask))
        iqr_pct = round((iqr_cnt / max(len(arr), 1)) * 100.0, 2)
        if iqr_pct >= 5.0:
            high_outlier_cols += 1

        z_cnt = 0
        if std_v > 0 and len(arr) >= 3:
            z_scores = np.abs(stats.zscore(arr))
            z_cnt = int(np.sum(z_scores > 3.0))
        z_pct = round((z_cnt / max(len(arr), 1)) * 100.0, 2)

        sample_out = [_num_or_none(v, 3) for v in arr[iqr_mask][:5].tolist()] if iqr_cnt > 0 else []
        outliers.append(
            {
                "column": col,
                "iqr_count": iqr_cnt,
                "iqr_pct": iqr_pct,
                "zscore_count": z_cnt,
                "zscore_pct": z_pct,
                "lower_bound": _num_or_none(low_b),
                "upper_bound": _num_or_none(high_b),
                "sample_values": sample_out,
            }
        )

    outliers.sort(key=lambda x: x["iqr_pct"], reverse=True)

    # 4. Correlations (Pearson + Spearman)
    pearson = _corr_block(df, num_cols, "pearson")
    spearman = _corr_block(df, num_cols, "spearman")

    # 5. Transparent Dataset Quality Score (0-100)
    missing_pct = round((total_missing / total_cells) * 100.0, 2)
    dup_rows = int(df.duplicated().sum())
    dup_pct = round((dup_rows / max(row_count, 1)) * 100.0, 2)

    constant_cols = [str(c) for c in df.columns if df[c].nunique(dropna=True) <= 1 and df[c].notna().any()]
    id_cols = [
        str(c)
        for c in df.columns
        if df[c].notna().sum() >= 10
        and (df[c].nunique(dropna=True) / max(int(df[c].notna().sum()), 1)) >= 0.95
        and (str(c).lower() == "id" or str(c).lower().endswith("_id") or types[str(c)] in ("categorical", "text"))
    ]

    completeness_score = max(0.0, round(100.0 - min(missing_pct * 2.5, 100.0), 1))
    uniqueness_score = max(0.0, round(100.0 - min(dup_pct * 3.0, 100.0), 1))
    validity_penalty = min(len(constant_cols) * 12 + len(id_cols) * 6, 60)
    validity_score = max(0.0, round(100.0 - validity_penalty, 1))
    dist_penalty = min(highly_skewed_count * 6 + high_outlier_cols * 8, 50)
    distribution_score = max(0.0, round(100.0 - dist_penalty, 1))

    overall = round(
        0.35 * completeness_score
        + 0.25 * uniqueness_score
        + 0.20 * validity_score
        + 0.20 * distribution_score,
        1,
    )
    grade = "A" if overall >= 90 else "B" if overall >= 75 else "C" if overall >= 60 else "D"

    deductions: list[str] = []
    if missing_pct > 0:
        deductions.append(f"{missing_pct}% missing cells across {len(cols_with_missing)} column(s).")
    if dup_rows > 0:
        deductions.append(f"{dup_rows} duplicate row(s) ({dup_pct}%).")
    if constant_cols:
        deductions.append(f"{len(constant_cols)} constant column(s): {', '.join(constant_cols[:4])}.")
    if id_cols:
        deductions.append(f"{len(id_cols)} likely ID column(s): {', '.join(id_cols[:4])}.")
    if highly_skewed_count:
        deductions.append(f"{highly_skewed_count} highly skewed numeric feature(s) (|skew| ≥ 1.0).")
    if high_outlier_cols:
        deductions.append(f"{high_outlier_cols} column(s) with ≥ 5% IQR outliers.")

    quality_score = {
        "overall": overall,
        "grade": grade,
        "breakdown": [
            {"label": "Completeness", "weight": 0.35, "score": completeness_score},
            {"label": "Uniqueness", "weight": 0.25, "score": uniqueness_score},
            {"label": "Schema validity", "weight": 0.20, "score": validity_score},
            {"label": "Distribution health", "weight": 0.20, "score": distribution_score},
        ],
        "deductions": deductions,
    }

    # 6. Automatic chart recommendations (ready-to-render specs backed by actual data!)
    recommendations: list[dict[str, Any]] = []
    sample_idx = (
        np.linspace(0, row_count - 1, num=min(row_count, 300), dtype=int)
        if row_count > 0
        else np.array([], dtype=int)
    )

    if pearson["strong_pairs"]:
        top = pearson["strong_pairs"][0]
        c_a, c_b = top["col_a"], top["col_b"]
        sub = df.iloc[sample_idx][[c_a, c_b]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(sub) >= 3:
            recommendations.append(
                {
                    "id": f"scatter_{c_a}_{c_b}",
                    "kind": "scatter",
                    "title": f"{c_a} vs {c_b}",
                    "reason": f"Strongest linear relationship (Pearson r = {top['r']}).",
                    "x": [_num_or_none(v, 4) for v in sub[c_a].tolist()],
                    "y": [_num_or_none(v, 4) for v in sub[c_b].tolist()],
                    "x_label": c_a,
                    "y_label": c_b,
                }
            )

    if distributions:
        most_skewed = max(distributions, key=lambda d: abs(d["skewness"] or 0.0))
        scol = most_skewed["column"]
        vals = pd.to_numeric(df[scol], errors="coerce").dropna()
        if len(vals) >= 3:
            counts, edges = np.histogram(vals.to_numpy(dtype=float), bins=min(18, max(5, int(vals.nunique()))))
            recommendations.append(
                {
                    "id": f"hist_{scol}",
                    "kind": "histogram",
                    "title": f"Distribution of {scol}",
                    "reason": f"Most skewed feature (skew = {most_skewed['skewness']}, {most_skewed['skew_label']}).",
                    "x": [f"{edges[i]:.2g}–{edges[i+1]:.2g}" for i in range(len(counts))],
                    "y": [int(c) for c in counts.tolist()],
                    "x_label": scol,
                    "y_label": "Count",
                }
            )

    if num_cols and cat_cols:
        grp_col = next((c for c in cat_cols if 2 <= df[c].nunique(dropna=True) <= 8), None)
        num_col = num_cols[0]
        if grp_col:
            grouped = (
                df[[grp_col, num_col]]
                .assign(_v=pd.to_numeric(df[num_col], errors="coerce"))
                .dropna(subset=[grp_col, "_v"])
                .groupby(df[grp_col].astype(str))["_v"]
                .median()
                .sort_values(ascending=False)
                .head(8)
            )
            if len(grouped) >= 2:
                recommendations.append(
                    {
                        "id": f"group_{grp_col}_{num_col}",
                        "kind": "bar",
                        "title": f"Median {num_col} by {grp_col}",
                        "reason": f"Compare numeric target/metric across {len(grouped)} {grp_col} groups.",
                        "x": [str(k) for k in grouped.index.tolist()],
                        "y": [_num_or_none(v, 3) for v in grouped.values.tolist()],
                        "x_label": grp_col,
                        "y_label": f"Median {num_col}",
                    }
                )

    if outliers and outliers[0]["iqr_count"] > 0:
        ocol = outliers[0]["column"]
        ovals = pd.to_numeric(df[ocol], errors="coerce").dropna()
        if len(ovals) > 250:
            ovals = ovals.iloc[np.linspace(0, len(ovals) - 1, 250, dtype=int)]
        recommendations.append(
            {
                "id": f"box_{ocol}",
                "kind": "box",
                "title": f"Outlier spread: {ocol}",
                "reason": f"Highest IQR outlier count ({outliers[0]['iqr_count']} rows, {outliers[0]['iqr_pct']}%).",
                "x": [],
                "y": [_num_or_none(v, 4) for v in ovals.tolist()],
                "x_label": "",
                "y_label": ocol,
            }
        )

    if cat_cols:
        ccol = cat_cols[0]
        vc = df[ccol].dropna().astype(str).value_counts().head(10)
        if len(vc) >= 2:
            recommendations.append(
                {
                    "id": f"cat_{ccol}",
                    "kind": "bar",
                    "title": f"Top values in {ccol}",
                    "reason": f"Class/category balance check ({int(df[ccol].nunique(dropna=True))} unique values).",
                    "x": [str(k)[:28] for k in vc.index.tolist()],
                    "y": [int(v) for v in vc.values.tolist()],
                    "x_label": ccol,
                    "y_label": "Rows",
                }
            )

    return {
        "row_count": row_count,
        "column_count": col_count,
        "numeric_count": len(num_cols),
        "categorical_count": len(cat_cols),
        "quality_score": quality_score,
        "missing_analysis": {
            "total_missing": total_missing,
            "missing_pct": missing_pct,
            "columns": missing_cols,
            "matrix": missing_matrix,
        },
        "distributions": distributions,
        "outliers": outliers,
        "correlations": {"pearson": pearson, "spearman": spearman},
        "recommendations": recommendations,
    }
