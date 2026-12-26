"""DataPilot AI — Streamlit Cloud entrypoint reusing the decoupled backend ML engine."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings  # noqa: E402
from app.core.errors import AppError  # noqa: E402
from app.ml.experiment_runner import ExperimentManager  # noqa: E402
from app.ml.model_registry import list_model_catalog  # noqa: E402
from app.ml.notebook_export import build_notebook_dict  # noqa: E402
from app.ml.preprocessing import preview_preparation  # noqa: E402
from app.ml.task_detection import detect_task  # noqa: E402
from app.schemas.experiment import (  # noqa: E402
    ExperimentConfig,
    PreparationPreviewRequest,
    PreprocessingOptions,
)
from app.services.profiling_service import (  # noqa: E402
    compute_correlation_matrix,
    profile_dataframe,
)
from app.services.upload_service import ingest_upload, read_stored_dataframe  # noqa: E402
from app.storage.local_storage import LocalStorage  # noqa: E402

st.set_page_config(
    page_title="DataPilot AI — Tabular AutoML Workbench",
    page_icon=":material/query_stats:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Isolated temporary runtime storage per Streamlit Cloud container session
if "dp_data_dir" not in st.session_state:
    st.session_state.dp_data_dir = Path(tempfile.mkdtemp(prefix="datapilot_"))
    st.session_state.dp_dataset_id = None
    st.session_state.dp_experiment_id = None
    st.session_state.dp_target = ""
    st.session_state.dp_excluded = []
    st.session_state.dp_prep = PreprocessingOptions().model_dump()

SETTINGS = Settings(
    data_dir=st.session_state.dp_data_dir,
    sample_data_dir=REPO_ROOT / "sample_data",
    max_upload_mb=25,
    max_rows=50000,
    max_cols=200,
)
STORAGE = LocalStorage(SETTINGS.data_dir)
MANAGER = ExperimentManager(STORAGE, SETTINGS)


def _fmt_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.2f} MB"


def _fmt_metric(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:,.1f}" if abs(val) >= 100 else f"{val:.{digits}f}"


@st.cache_data(ttl=300)
def _load_cached_df(dataset_id: str, data_dir: str) -> pd.DataFrame:
    return read_stored_dataframe(LocalStorage(Path(data_dir)), dataset_id, SETTINGS)


def _load_sample(sample_name: str, display_name: str) -> None:
    path = SETTINGS.sample_data_dir / f"{sample_name}_sample.csv"
    meta, _ = ingest_upload(
        filename=display_name,
        content=path.read_bytes(),
        storage=STORAGE,
        settings=SETTINGS,
    )
    st.session_state.dp_dataset_id = meta["dataset_id"]
    st.session_state.dp_experiment_id = None
    st.session_state.dp_target = ""
    st.session_state.dp_excluded = []


def _reset_prep() -> None:
    st.session_state.dp_prep = PreprocessingOptions().model_dump()
    st.session_state.dp_excluded = []


def _go_to(page: str) -> None:
    st.session_state.dp_nav = page


NAV_ITEMS = [
    "Analyze",
    "Preparation",
    "AutoML Experiment",
    "Results & Predict",
    "Explanations",
    "Notebook & Exports",
    "Model Library",
]


# Sidebar navigation & dataset loader
with st.sidebar:
    st.markdown("### DataPilot AI")
    st.caption("Transparent, leakage-safe tabular AutoML")

    uploaded = st.file_uploader(
        "Upload CSV or XLSX",
        type=["csv", "xlsx"],
        key="dp_uploader",
        help="Max 25 MB, up to 50,000 rows × 200 columns. Raw files stay immutable.",
    )
    if uploaded is not None:
        token = f"{uploaded.name}:{uploaded.size}"
        if st.session_state.get("dp_last_upload") != token:
            try:
                meta, _ = ingest_upload(
                    filename=uploaded.name,
                    content=uploaded.getvalue(),
                    storage=STORAGE,
                    settings=SETTINGS,
                )
                st.session_state.dp_last_upload = token
                st.session_state.dp_dataset_id = meta["dataset_id"]
                st.session_state.dp_experiment_id = None
                st.session_state.dp_target = ""
                st.session_state.dp_excluded = []
                st.toast(f"Loaded {meta['filename']} ({meta['row_count']:,} rows).")
            except AppError as exc:
                st.error(exc.message, title="Upload rejected")

    st.caption("Or load a synthetic sample dataset:")
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        if st.button("Classification", key="load_clf", width="stretch"):
            _load_sample("classification", "churn_classification_sample.csv")
            st.rerun()
    with c_s2:
        if st.button("Regression", key="load_reg", width="stretch"):
            _load_sample("regression", "housing_regression_sample.csv")
            st.rerun()

    st.divider()
    st.caption("Limits: 25 MB · 50,000 rows · 200 cols · CPU-only runtime")


# Always-visible top workspace navigation (works even if sidebar is collapsed or scrolled)
section = (
    st.segmented_control(
        "Workspace navigation",
        NAV_ITEMS,
        default="Analyze",
        key="dp_nav",
        label_visibility="collapsed",
        width="stretch",
    )
    or "Analyze"
)


# Main workspace header
dataset_id: str | None = st.session_state.dp_dataset_id
active_exp_id: str | None = st.session_state.dp_experiment_id

if section == "Model Library":
    st.title("Model library")
    st.caption("Supervised baselines and ensembles registered in this runtime.")
    task_filter = st.segmented_control(
        "Task filter",
        ["All", "classification", "regression"],
        default="All",
        key="lib_filter",
    )
    items = list_model_catalog(None if task_filter in (None, "All") else task_filter)
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Algorithm": m["display_name"],
                    "Key": m["key"],
                    "Task": m["task_type"],
                    "Status": "installed" if m["available"] else f"optional (pip install {m['requires_package']})",
                    "Description": m["description"],
                }
                for m in items
            ]
        ),
        hide_index=True,
        width="stretch",
        alt="Table of installed and optional AutoML algorithms",
    )
    st.stop()

if not dataset_id:
    st.title("Your Data Science Workspace")
    st.caption("Turn tabular datasets into reproducible, leakage-safe machine learning experiments.")
    with st.container(border=True):
        st.subheader("Get started")
        st.markdown(
            "Upload a `.csv` or `.xlsx` file in the left sidebar, or click one of the synthetic sample datasets below to inspect profiling, preparation previews, cross-validated AutoML, live predictions, and standalone Jupyter notebook exports."
        )
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("Explore classification sample (churn)", type="primary", width="stretch", key="hero_clf"):
                _load_sample("classification", "churn_classification_sample.csv")
                st.rerun()
        with col2:
            if st.button("Explore regression sample (housing)", width="stretch", key="hero_reg"):
                _load_sample("regression", "housing_regression_sample.csv")
                st.rerun()
    st.stop()

meta = STORAGE.load_dataset_metadata(dataset_id)
df = _load_cached_df(dataset_id, str(SETTINGS.data_dir))
profile = profile_dataframe(meta, df)

st.title(profile.filename)
st.caption(
    f"SHA-256: `{profile.content_fingerprint[:16]}…` · {profile.row_count:,} rows × {profile.column_count} cols · {_fmt_bytes(profile.memory_bytes)} in memory"
)

# ---------------------------------------------------------------------------
# 1. ANALYZE
# ---------------------------------------------------------------------------
if section == "Analyze":
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Rows", f"{profile.row_count:,}")
    k2.metric("Columns", str(profile.column_count))
    k3.metric("Missing cells", f"{profile.missing_cells:,}")
    k4.metric("Duplicates", f"{profile.duplicate_row_count:,}")
    k5.metric("Memory", _fmt_bytes(profile.memory_bytes))

    tab = st.segmented_control(
        "Analysis view",
        ["Overview", "Data preview", "Data quality", "Statistics", "Correlations"],
        default="Overview",
        key="analyze_tab",
    )

    if tab == "Overview":
        schema_df = pd.DataFrame(
            [
                {
                    "Column": c.name,
                    "Type": c.inferred_type,
                    "Dtype": c.dtype,
                    "Missing %": c.missing_percent,
                    "Unique": c.unique_count,
                    "Warnings": len(c.warnings),
                }
                for c in profile.columns
            ]
        )
        left, right = st.columns([3, 2])
        with left:
            st.dataframe(
                schema_df,
                hide_index=True,
                width="stretch",
                alt="Dataset column schema with inferred types, missing percentages, and warning counts",
            )
        with right:
            col_pick = st.selectbox(
                "Inspect column distribution",
                [c.name for c in profile.columns],
                key="dist_col",
            )
            col_prof = next(c for c in profile.columns if c.name == col_pick)
            fig = go.Figure()
            if col_prof.histogram:
                fig.add_bar(
                    x=[b.label for b in col_prof.histogram],
                    y=[b.count for b in col_prof.histogram],
                )
                fig.update_layout(title=f"{col_pick} distribution", xaxis_title="Range", yaxis_title="Rows", height=320)
            elif col_prof.top_values:
                tv = list(reversed(col_prof.top_values))
                fig.add_bar(x=[v.count for v in tv], y=[v.value for v in tv], orientation="h")
                fig.update_layout(title=f"Top values: {col_pick}", xaxis_title="Rows", height=320)
            st.plotly_chart(fig, width="stretch", alt=f"Distribution chart for {col_pick}")

    elif tab == "Data preview":
        st.dataframe(
            df.head(200),
            width="stretch",
            alt="Read-only preview of the first 200 rows of the uploaded dataset",
        )

    elif tab == "Data quality":
        if not profile.warnings:
            st.success("No structural quality warnings flagged.", title="Clean schema")
        else:
            for w in profile.warnings:
                if w.severity == "error":
                    st.error(w.message)
                elif w.severity == "warning":
                    st.warning(w.message)
                else:
                    st.info(w.message)
        missing_cols = [c for c in profile.columns if c.missing_count > 0]
        if missing_cols:
            fig = go.Figure(
                go.Bar(
                    x=[c.name for c in missing_cols],
                    y=[c.missing_percent for c in missing_cols],
                    marker_color="#eab308",
                )
            )
            fig.update_layout(title="Missing values by column (%)", yaxis_title="Missing %", height=300)
            st.plotly_chart(fig, width="stretch", alt="Bar chart of missing value percentages by column")

    elif tab == "Statistics":
        num_rows = [
            {
                "Column": c.name,
                "Non-null": c.non_null_count,
                "Min": c.numeric_stats.min,
                "P25": c.numeric_stats.p25,
                "Median": c.numeric_stats.median,
                "Mean": c.numeric_stats.mean,
                "P75": c.numeric_stats.p75,
                "Max": c.numeric_stats.max,
                "Std": c.numeric_stats.std,
            }
            for c in profile.columns
            if c.numeric_stats is not None
        ]
        if num_rows:
            st.dataframe(
                pd.DataFrame(num_rows),
                hide_index=True,
                width="stretch",
                alt="Descriptive quartile statistics for numeric columns",
            )
        else:
            st.info("No numeric columns found for summary statistics.")

    elif tab == "Correlations":
        corr = compute_correlation_matrix(df)
        if len(corr["columns"]) < 2:
            st.info("At least two numeric columns are required to compute Pearson correlations.")
        else:
            c1, c2 = st.columns([3, 1.5])
            with c1:
                fig = go.Figure(
                    go.Heatmap(
                        z=corr["matrix"],
                        x=corr["columns"],
                        y=corr["columns"],
                        zmin=-1,
                        zmax=1,
                        colorscale=[[0, "#d97706"], [0.5, "#18181b"], [1, "#3b82f6"]],
                        text=[["" if v is None else f"{v:.2f}" for v in row] for row in corr["matrix"]],
                        texttemplate="%{text}",
                    )
                )
                fig.update_layout(title="Numeric Pearson correlation matrix", height=420, yaxis_autorange="reversed")
                st.plotly_chart(fig, width="stretch", alt="Pearson correlation heatmap across numeric columns")
            with c2:
                st.subheader("Strong pairs (|r| ≥ 0.65)")
                if not corr["strong_pairs"]:
                    st.success("No strongly correlated numeric pairs detected.")
                else:
                    st.dataframe(
                        pd.DataFrame(corr["strong_pairs"]),
                        hide_index=True,
                        width="stretch",
                        alt="Table of strongly correlated numeric column pairs",
                    )

# ---------------------------------------------------------------------------
# 2. PREPARATION
# ---------------------------------------------------------------------------
elif section == "Preparation":
    st.subheader("Data preparation preview")
    st.caption("Proposed transforms never alter your raw file. Learned transforms fit strictly inside each CV training fold.")
    prep_dict = dict(st.session_state.dp_prep)
    c_left, c_mid, c_right = st.columns([1.1, 1.8, 1.1])
    with c_left:
        num_imp = st.selectbox("Numeric imputation", ["median", "mean", "most_frequent"], index=["median", "mean", "most_frequent"].index(prep_dict["numeric_impute"]), key="prep_num_imp")
        num_scl = st.selectbox("Numeric scaling", ["standard", "minmax", "none"], index=["standard", "minmax", "none"].index(prep_dict["numeric_scaling"]), key="prep_num_scl")
        cat_imp = st.selectbox("Categorical imputation", ["most_frequent", "constant"], index=["most_frequent", "constant"].index(prep_dict["categorical_impute"]), key="prep_cat_imp")
        cat_enc = st.selectbox("Categorical encoding", ["onehot", "ordinal"], index=["onehot", "ordinal"].index(prep_dict["categorical_encoding"]), key="prep_cat_enc")
        clip_iqr = st.checkbox("Clip numeric outliers (IQR)", value=prep_dict["outlier_strategy"] == "clip_iqr", key="prep_clip")
        drop_dups = st.checkbox(f"Remove exact duplicates ({profile.duplicate_row_count} found)", value=prep_dict["drop_duplicates"], key="prep_dups")
        excluded = st.multiselect(
            "Exclude columns from training",
            [c.name for c in profile.columns if c.name != st.session_state.dp_target],
            default=[c for c in st.session_state.dp_excluded if c != st.session_state.dp_target],
            key="prep_excl",
        )
        new_opts = PreprocessingOptions(
            numeric_impute=num_imp,
            numeric_scaling=num_scl,
            categorical_impute=cat_imp,
            categorical_encoding=cat_enc,
            outlier_strategy="clip_iqr" if clip_iqr else "none",
            drop_duplicates=drop_dups,
        )
        st.session_state.dp_prep = new_opts.model_dump()
        st.session_state.dp_excluded = excluded
        if st.button("Reset preparation", key="prep_reset", width="stretch"):
            _reset_prep()
            st.rerun()

    prev = preview_preparation(
        df,
        PreparationPreviewRequest(
            target_column=st.session_state.dp_target or None,
            excluded_features=st.session_state.dp_excluded,
            preprocessing_options=PreprocessingOptions.model_validate(st.session_state.dp_prep),
        ),
    )
    with c_mid:
        m1, m2, m3 = st.columns(3)
        m1.metric("Rows", f"{prev.rows_before} → {prev.rows_after}")
        m2.metric("Missing cells", f"{prev.missing_cells_before} → {prev.missing_cells_after}")
        m3.metric("Features kept", str(prev.included_feature_count))
        st.dataframe(
            pd.DataFrame(prev.preview_rows_after),
            hide_index=True,
            width="stretch",
            alt="Preview of the first 10 rows after proposed preparation steps",
        )
    with c_right:
        st.markdown("**Proposed steps**")
        for ev in prev.explanation_events:
            with st.container(border=True):
                st.markdown(f"**{ev['title']}** `{ev['status']}`")
                st.caption(ev["detail"])

# ---------------------------------------------------------------------------
# 3. AUTOML EXPERIMENT
# ---------------------------------------------------------------------------
elif section == "AutoML Experiment":
    st.subheader("Configure experiment")
    st.caption("Target selection is mandatory. Model selection uses cross-validation scores only; holdout stays untouched.")
    mode = st.segmented_control("Mode", ["Automatic", "Custom"], default="Automatic", key="exp_mode")
    options = ["— Select target —"] + [c.name for c in profile.columns]
    default_idx = options.index(st.session_state.dp_target) if st.session_state.dp_target in options else 0
    picked = st.selectbox("Target column (required)", options, index=default_idx, key="exp_target_pick")

    if picked == "— Select target —":
        st.info("Choose the column you want to predict to inspect task detection and metric recommendations.")
        st.stop()

    st.session_state.dp_target = picked
    tc = detect_task(df, picked)
    for w in tc.warnings:
        (st.error if w.severity == "error" else st.warning if w.severity == "warning" else st.info)(w.message)
    if not tc.can_train:
        st.error(tc.blocking_reason or "Target cannot be trained.", title="Training blocked")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    task_type = c1.selectbox("Task type", ["classification", "regression"], index=0 if tc.suggested_task == "classification" else 1, key="exp_task")
    metric_opts = (
        ["f1", "accuracy", "balanced_accuracy", "roc_auc", "precision", "recall"]
        if task_type == "classification"
        else ["rmse", "mae", "r2", "mape"]
    )
    primary_metric = c2.selectbox(
        "Primary metric (CV)",
        metric_opts,
        index=metric_opts.index(tc.recommended_metric) if tc.recommended_metric in metric_opts else 0,
        key="exp_metric",
    )
    test_size = c3.selectbox("Holdout split", [0.15, 0.2, 0.25, 0.3], index=1, key="exp_split")
    cv_folds = int(c4.number_input("CV folds", min_value=2, max_value=10, value=tc.recommended_cv_folds, key="exp_folds"))

    c5, c6 = st.columns(2)
    seed = int(c5.number_input("Random seed", min_value=0, value=42, key="exp_seed"))
    budget = int(c6.number_input("Compute budget (seconds)", min_value=10, max_value=300, value=60, key="exp_budget"))

    candidate_keys: list[str] = []
    if mode == "Custom":
        avail = [m for m in list_model_catalog(task_type) if m["available"]]
        candidate_keys = st.multiselect(
            "Candidate algorithms",
            [str(m["key"]) for m in avail],
            default=[str(m["key"]) for m in avail],
            key="exp_models",
        )

    if st.button("Start training", type="primary", key="start_training_btn", width="content"):
        with st.spinner("Running leakage-safe cross-validation and holdout evaluation…"):
            cfg = ExperimentConfig(
                dataset_id=dataset_id,
                target_column=picked,
                task_type=task_type,
                excluded_features=[c for c in st.session_state.dp_excluded if c != picked],
                primary_metric=primary_metric,
                test_size=test_size,
                cv_folds=cv_folds,
                random_seed=seed,
                preprocessing_options=PreprocessingOptions.model_validate(st.session_state.dp_prep),
                candidate_models=candidate_keys,
                compute_budget_seconds=budget,
                mode="custom" if mode == "Custom" else "guided",
            )
            exp = MANAGER.create_and_start(cfg, synchronous=True)
            st.session_state.dp_experiment_id = exp.experiment_id
        if exp.status == "COMPLETED":
            st.success(f"Completed experiment `{exp.experiment_id}` — selected **{exp.selected_model_name}** by CV `{exp.primary_metric}`.")
        else:
            st.error(exp.error_message or "Experiment failed.", title=f"Status: {exp.status}")

    if active_exp_id or st.session_state.dp_experiment_id:
        last_exp_id = st.session_state.dp_experiment_id
        last_exp = MANAGER.get_experiment(last_exp_id)
        if last_exp.status == "COMPLETED":
            with st.container(border=True):
                st.markdown(f"**Latest completed run:** `{last_exp.experiment_id}` — **{last_exp.selected_model_name}**")
                j1, j2, j3 = st.columns(3)
                j1.button("Open Results & Predict", type="primary", width="stretch", key="jump_results", on_click=_go_to, args=("Results & Predict",))
                j2.button("Open Explanations", width="stretch", key="jump_expl", on_click=_go_to, args=("Explanations",))
                j3.button("Open Notebook & Exports", width="stretch", key="jump_nb", on_click=_go_to, args=("Notebook & Exports",))

# ---------------------------------------------------------------------------
# 4. RESULTS & PREDICT
# ---------------------------------------------------------------------------
elif section == "Results & Predict":
    if not active_exp_id:
        st.info("Run an experiment under **AutoML Experiment** to view leaderboards and live predictions.")
        st.stop()
    exp = MANAGER.get_experiment(active_exp_id)
    winner = next((m for m in exp.models if m.selected), None)
    st.subheader(f"Results — experiment `{exp.experiment_id}`")
    st.caption(f"{exp.validation_strategy} · seed `{exp.config.random_seed}` · Selection used CV only (holdout untouched).")
    if winner:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected (CV)", winner.display_name)
        m2.metric(f"CV {exp.primary_metric}", _fmt_metric(winner.validation_metrics[exp.primary_metric].value))
        m3.metric(f"Holdout {exp.primary_metric}", _fmt_metric(winner.holdout_metrics[exp.primary_metric].value))
        m4.metric("Train / Holdout", f"{exp.train_row_count} / {exp.holdout_row_count}")

    lb_rows = []
    for m in exp.models:
        cv_p = m.validation_metrics.get(exp.primary_metric)
        hd_p = m.holdout_metrics.get(exp.primary_metric)
        lb_rows.append(
            {
                "Model": m.display_name + (" ★" if m.selected else ""),
                "Status": m.status,
                f"CV {exp.primary_metric}": _fmt_metric(cv_p.value if cv_p else None),
                "CV std": _fmt_metric(cv_p.std if cv_p else None, 3),
                f"Holdout {exp.primary_metric}": _fmt_metric(hd_p.value if hd_p else None) if m.selected else "—",
                "Time (ms)": round(m.fit_duration_ms),
            }
        )
    st.dataframe(pd.DataFrame(lb_rows), hide_index=True, width="stretch", alt="Model leaderboard separating cross-validation and holdout metrics")

    completed = [m for m in exp.models if m.status == "completed" and m.validation_metrics.get(exp.primary_metric) and m.validation_metrics[exp.primary_metric].value is not None]
    left, right = st.columns(2)
    with left:
        rev = list(reversed(completed))
        fig = go.Figure(
            go.Bar(
                orientation="h",
                y=[m.display_name for m in rev],
                x=[m.validation_metrics[exp.primary_metric].value for m in rev],
                error_x={"type": "data", "array": [m.validation_metrics[exp.primary_metric].std or 0 for m in rev]},
                marker_color=["#3b82f6" if m.selected else "#71717a" for m in rev],
            )
        )
        fig.update_layout(title=f"CV {exp.primary_metric} (mean ± std)", height=320, margin={"l": 180})
        st.plotly_chart(fig, width="stretch", alt="Horizontal bar chart comparing model cross-validation scores")
    with right:
        if exp.confusion_matrix:
            cm = exp.confusion_matrix
            fig2 = go.Figure(
                go.Heatmap(
                    z=cm.matrix,
                    x=[f"Pred: {l}" for l in cm.labels],
                    y=[f"True: {l}" for l in cm.labels],
                    colorscale=[[0, "#18181b"], [1, "#3b82f6"]],
                    text=[[str(v) for v in r] for r in cm.matrix],
                    texttemplate="%{text}",
                    showscale=False,
                )
            )
            fig2.update_layout(title="Holdout confusion matrix", height=320, yaxis_autorange="reversed")
            st.plotly_chart(fig2, width="stretch", alt="Holdout confusion matrix heatmap")
        elif exp.regression_diagnostic:
            rd = exp.regression_diagnostic
            fig2 = go.Figure(go.Scatter(x=rd.actual, y=rd.predicted, mode="markers", marker_color="#3b82f6"))
            fig2.update_layout(title="Actual vs predicted (holdout)", xaxis_title="Actual", yaxis_title="Predicted", height=320)
            st.plotly_chart(fig2, width="stretch", alt="Actual versus predicted scatter plot on holdout rows")

    if exp.feature_importances:
        fi = list(reversed(exp.feature_importances[:12]))
        fig3 = go.Figure(go.Bar(orientation="h", x=[i.importance for i in fi], y=[i.feature for i in fi], marker_color="#3b82f6"))
        fig3.update_layout(title="Permutation feature importance (holdout)", height=300, margin={"l": 150})
        st.plotly_chart(fig3, width="stretch", alt="Permutation feature importance chart")

    # Live prediction form
    pipe_art = next((a for a in exp.artifacts if a.kind == "pipeline"), None)
    if pipe_art and exp.status == "COMPLETED":
        st.divider()
        st.subheader("Try live prediction")
        with st.form("predict_form"):
            inputs: dict[str, Any] = {}
            cols = st.columns(3)
            for idx, feat in enumerate(exp.config.included_features or []):
                col_p = next((c for c in profile.columns if c.name == feat), None)
                with cols[idx % 3]:
                    if col_p and col_p.inferred_type == "numeric":
                        default_val = str(col_p.numeric_stats.median) if col_p.numeric_stats and col_p.numeric_stats.median is not None else ""
                    elif col_p and col_p.top_values:
                        default_val = col_p.top_values[0].value
                    else:
                        default_val = ""
                    inputs[feat] = st.text_input(feat, value=default_val, key=f"pred_{feat}")
            submitted = st.form_submit_button("Predict", type="primary")
        if submitted:
            pipe_path = Path(STORAGE.load_artifact_index(pipe_art.artifact_id)["path"])
            pipeline = joblib.load(pipe_path)
            frame = pd.DataFrame([{k: (None if v == "" else v) for k, v in inputs.items()}])
            pre = pipeline.named_steps.get("preprocessor")
            if pre is not None:
                for name, _, tcols in pre.transformers_:
                    if name.startswith("num_"):
                        for tc in tcols:
                            if tc in frame.columns:
                                frame[tc] = pd.to_numeric(frame[tc], errors="coerce")
            pred = pipeline.predict(frame)[0]
            st.success(f"Predicted **{exp.config.target_column}**: `{pred}`")

# ---------------------------------------------------------------------------
# 5. EXPLANATIONS
# ---------------------------------------------------------------------------
elif section == "Explanations":
    if not active_exp_id:
        st.info("Run an experiment first to inspect recorded execution events.")
        st.stop()
    events = MANAGER.get_events(active_exp_id)
    st.subheader("Execution event log & explanations")
    st.caption("Rendered strictly from recorded backend OperationEvent payloads — never invented.")
    for ev in events:
        with st.container(border=True):
            st.markdown(f"**#{ev.sequence} {ev.title}** · `{ev.status}` · {ev.duration_ms:.0f} ms")
            st.write(ev.rendered_explanation)
            with st.expander("Technical payload"):
                st.json(
                    {
                        "operation_key": ev.operation_key,
                        "columns": ev.columns,
                        "parameters": ev.parameters,
                        "input_summary": ev.input_summary,
                        "output_summary": ev.output_summary,
                    }
                )

# ---------------------------------------------------------------------------
# 6. NOTEBOOK & EXPORTS
# ---------------------------------------------------------------------------
elif section == "Notebook & Exports":
    if not active_exp_id:
        st.info("Run an experiment first to download its reproducible artifacts and Jupyter notebook.")
        st.stop()
    exp = MANAGER.get_experiment(active_exp_id)
    events = MANAGER.get_events(active_exp_id)
    nb = build_notebook_dict(exp, events)
    nb_bytes = json.dumps(nb, indent=2).encode("utf-8")

    st.subheader("Exports & standalone notebook")
    st.warning("Security notice: joblib/pickle files are executable serialization formats. Load only artifacts from trusted sources.", title="Trusted-source warning")

    dl_cols = st.columns(5)
    with dl_cols[0]:
        st.download_button(
            "Notebook (.ipynb)",
            data=nb_bytes,
            file_name=f"datapilot_{exp.experiment_id}_notebook.ipynb",
            mime="application/x-ipynb+json",
            width="stretch",
            key="dl_nb",
        )
    for idx, art in enumerate(exp.artifacts[:4]):
        p = Path(STORAGE.load_artifact_index(art.artifact_id)["path"])
        if p.exists():
            with dl_cols[idx + 1]:
                st.download_button(
                    art.kind.replace("_", " ").title(),
                    data=p.read_bytes(),
                    file_name=art.filename,
                    mime=art.media_type,
                    width="stretch",
                    key=f"dl_{art.artifact_id}",
                )

    st.divider()
    st.subheader("Notebook code cells & commands")
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code":
            st.caption(f"Cell {idx} · Python")
            st.code("".join(cell["source"]), language="python")
