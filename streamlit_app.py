"""DataPilot AI — Streamlit Cloud workbench with dynamic data dashboards and prediction studio."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings  # noqa: E402
from app.core.errors import AppError  # noqa: E402
from app.ml.dashboard_html import build_training_dashboard_html  # noqa: E402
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
from app.services.merge_service import (  # noqa: E402
    analyze_compatibility,
    combine_dataframes,
    save_combined_dataset,
)
from app.services.profiling_service import (  # noqa: E402
    compute_correlation_matrix,
    profile_dataframe,
)
from app.services.upload_service import ingest_upload, read_stored_dataframe  # noqa: E402
from app.storage.local_storage import LocalStorage, neutralize_csv_cell  # noqa: E402

st.set_page_config(
    page_title="DataPilot AI — Tabular AutoML Workbench",
    page_icon=":material/query_stats:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Isolated temporary runtime storage per session
if "dp_data_dir" not in st.session_state:
    st.session_state.dp_data_dir = Path(tempfile.mkdtemp(prefix="datapilot_"))
    st.session_state.dp_dataset_id = None
    st.session_state.dp_experiment_id = None
    st.session_state.dp_target = ""
    st.session_state.dp_excluded = []
    st.session_state.dp_prep = PreprocessingOptions().model_dump()
    st.session_state.dp_pred_history = []
    st.session_state.dp_pred_inputs = {}
    st.session_state.dp_actual_hint = None

SETTINGS = Settings(
    data_dir=st.session_state.dp_data_dir,
    sample_data_dir=REPO_ROOT / "sample_data",
    max_upload_mb=25,
    max_rows=50000,
    max_cols=200,
)
STORAGE = LocalStorage(SETTINGS.data_dir)
MANAGER = ExperimentManager(STORAGE, SETTINGS)

BLUE = "#3b82f6"
MUTED = "#71717a"
AMBER = "#eab308"
GREEN = "#22c55e"
DARK_BG = "#18181b"

NAV_ITEMS = [
    "Dashboard",
    "Analyze",
    "Combine Datasets",
    "Preparation",
    "AutoML",
    "Results & Predict",
    "Explanations",
    "Notebook & Exports",
    "Model Library",
]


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


def _reset_dataset_state(dataset_id: str) -> None:
    st.session_state.dp_dataset_id = dataset_id
    st.session_state.dp_experiment_id = None
    st.session_state.dp_target = ""
    st.session_state.dp_excluded = []
    st.session_state.dp_pred_history = []
    st.session_state.dp_pred_inputs = {}
    st.session_state.dp_actual_hint = None


def _load_sample(sample_name: str, display_name: str) -> None:
    path = SETTINGS.sample_data_dir / f"{sample_name}_sample.csv"
    meta, _ = ingest_upload(
        filename=display_name,
        content=path.read_bytes(),
        storage=STORAGE,
        settings=SETTINGS,
    )
    _reset_dataset_state(meta["dataset_id"])


def _reset_prep() -> None:
    st.session_state.dp_prep = PreprocessingOptions().model_dump()
    st.session_state.dp_excluded = []


def _go_to(page: str) -> None:
    st.session_state.dp_nav = page


def _chart_layout(title: str, height: int = 320, **extra: Any) -> dict[str, Any]:
    layout: dict[str, Any] = {
        "title": {"text": title, "font": {"size": 14}},
        "height": height,
        "margin": {"t": 44, "r": 20, "b": 44, "l": 50},
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
    }
    layout.update(extra)
    return layout


def _prepare_prediction_frame(pipeline: Any, raw_df: pd.DataFrame) -> pd.DataFrame:
    frame = raw_df.copy()
    pre = pipeline.named_steps.get("preprocessor")
    if pre is not None:
        for name, _, tcols in pre.transformers_:
            if name.startswith("num_"):
                for tc in tcols:
                    if tc in frame.columns:
                        frame[tc] = pd.to_numeric(frame[tc], errors="coerce")
    return frame


def _fill_defaults(profile_cols: list[Any], features: list[str]) -> dict[str, str]:
    col_map = {c.name: c for c in profile_cols}
    defaults: dict[str, str] = {}
    for feat in features:
        cp = col_map.get(feat)
        if cp and cp.inferred_type == "numeric" and cp.numeric_stats and cp.numeric_stats.median is not None:
            defaults[feat] = str(cp.numeric_stats.median)
        elif cp and cp.top_values:
            defaults[feat] = cp.top_values[0].value
        elif cp and cp.sample_values:
            defaults[feat] = cp.sample_values[0]
        else:
            defaults[feat] = ""
    return defaults


def _sync_pred_widget_keys(values: dict[str, str]) -> None:
    st.session_state.dp_pred_inputs = dict(values)
    for k, v in values.items():
        st.session_state[f"pred_{k}"] = v


# ---------------------------------------------------------------------------
# Sidebar — dataset loader & live runtime status
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### :material/query_stats: DataPilot")
    st.caption("Leakage-safe tabular AutoML workbench")

    pending_nav = st.session_state.pop("dp_pending_nav", None)
    if pending_nav in NAV_ITEMS:
        st.session_state.dp_nav = pending_nav

    section = st.radio(
        "Workspace",
        NAV_ITEMS,
        key="dp_nav",
    )
    st.divider()

    uploaded_files = st.file_uploader(
        "Upload one or more CSV / XLSX files",
        type=["csv", "xlsx"],
        accept_multiple_files=True,
        key="dp_uploader",
        help="Upload multiple related files at once to stack rows or join on a shared key.",
    )
    if uploaded_files:
        seen_tokens: set[str] = st.session_state.setdefault("dp_seen_uploads", set())
        newly_loaded = 0
        for uf in uploaded_files:
            token = f"{uf.name}:{uf.size}"
            if token in seen_tokens:
                continue
            try:
                meta, _ = ingest_upload(
                    filename=uf.name,
                    content=uf.getvalue(),
                    storage=STORAGE,
                    settings=SETTINGS,
                )
                seen_tokens.add(token)
                _reset_dataset_state(meta["dataset_id"])
                newly_loaded += 1
            except AppError as exc:
                st.error(f"{uf.name}: {exc.message}", title="Upload rejected")
        if newly_loaded == 1:
            st.toast("Dataset uploaded and ready.")
        elif newly_loaded >= 2:
            st.toast(f"Uploaded {newly_loaded} datasets. Open Combine Datasets to inspect relevance & merge.")

    st.caption("Synthetic sample datasets")
    c_s1, c_s2 = st.columns(2)
    with c_s1:
        if st.button("Churn (clf)", key="load_clf", width="stretch"):
            _load_sample("classification", "churn_classification_sample.csv")
            st.rerun()
    with c_s2:
        if st.button("Housing (reg)", key="load_reg", width="stretch"):
            _load_sample("regression", "housing_regression_sample.csv")
            st.rerun()

    all_ds_meta = STORAGE.list_dataset_metadata()
    if all_ds_meta:
        st.divider()
        id_list = [m["dataset_id"] for m in all_ds_meta]
        label_map = {
            m["dataset_id"]: f"{m['filename']} ({m.get('row_count', 0):,}×{m.get('column_count', 0)})"
            for m in all_ds_meta
        }
        cur_idx = id_list.index(st.session_state.dp_dataset_id) if st.session_state.dp_dataset_id in id_list else 0
        picked_ds = st.selectbox(
            f"Datasets ({len(all_ds_meta)})",
            id_list,
            index=cur_idx,
            format_func=lambda i: label_map[i],
            key="dp_ds_switcher",
        )
        if picked_ds != st.session_state.dp_dataset_id:
            _reset_dataset_state(picked_ds)
            st.rerun()
        if len(all_ds_meta) >= 2:
            st.button(
                ":material/merge: Combine uploaded files",
                width="stretch",
                key="sb_combine_btn",
                on_click=_go_to,
                args=("Combine Datasets",),
            )
    if st.session_state.dp_experiment_id:
        st.markdown("**Active experiment**")
        st.caption(f"`{st.session_state.dp_experiment_id}`")
    st.divider()
    st.caption("Limits: 25 MB · 50,000 rows · 200 cols")


dataset_id: str | None = st.session_state.dp_dataset_id
active_exp_id: str | None = st.session_state.dp_experiment_id

# Model library needs no dataset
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
        alt="Catalog of installed and optional supervised machine learning algorithms",
    )
    st.stop()

if section == "Combine Datasets":
    st.title("Combine multiple datasets")
    st.caption("Upload 2 or more related CSV/XLSX files in the sidebar to inspect schema overlap, detect shared join keys, preview, and merge them into a single dataset for AutoML.")
    all_meta = STORAGE.list_dataset_metadata()
    if len(all_meta) < 2:
        st.info(
            f"Currently {len(all_meta)} dataset(s) loaded. Upload at least **2** CSV or XLSX files in the sidebar (you can select multiple files at once), or click both sample buttons to try combining.",
            title="Need at least 2 datasets",
        )
        st.stop()

    name_lookup = {
        m["dataset_id"]: f"{m['filename']} ({m.get('row_count', 0):,} rows × {m.get('column_count', 0)} cols)"
        for m in all_meta
    }
    picked_ids = st.multiselect(
        "Select datasets to combine",
        list(name_lookup.keys()),
        default=list(name_lookup.keys())[:2],
        format_func=lambda i: name_lookup[i],
        key="merge_pick_ids",
    )
    if len(picked_ids) < 2:
        st.warning("Select at least 2 datasets to analyze compatibility.")
        st.stop()

    named_dfs = [
        (did, STORAGE.load_dataset_metadata(did)["filename"], _load_cached_df(did, str(SETTINGS.data_dir)))
        for did in picked_ids
    ]
    compat = analyze_compatibility(named_dfs)

    with st.container(border=True):
        st.subheader("Smart relevance check")
        c1, c2, c3 = st.columns(3)
        c1.metric("Datasets selected", str(compat["dataset_count"]))
        c2.metric("Shared columns", f"{len(compat['common_columns'])} / {len(compat['all_columns'])}")
        c3.metric("Schema overlap", f"{compat['schema_overlap_pct']}%")
        st.info(compat["summary"], title=f"Recommended: {compat['recommended_mode']}")
        if compat["candidate_keys"]:
            st.caption("Detected shared join key candidates:")
            st.dataframe(
                pd.DataFrame(compat["candidate_keys"]),
                hide_index=True,
                width="stretch",
                alt="Candidate join keys with value overlap and uniqueness metrics",
            )

    combine_mode = st.segmented_control(
        "Combine mode",
        ["Stack rows (concat)", "Join by shared key (merge)"],
        default="Stack rows (concat)" if compat["recommended_mode"] == "concat" else "Join by shared key (merge)",
        key="merge_mode",
    )
    is_concat = combine_mode == "Stack rows (concat)"
    align = "union"
    add_source = True
    join_key: str | None = None
    join_type = "inner"

    if is_concat:
        o1, o2 = st.columns(2)
        align = o1.selectbox("Column alignment", ["union", "intersection"], key="merge_align", help="union keeps all columns; intersection keeps only shared columns.")
        add_source = o2.checkbox("Add _source_file column", value=True, key="merge_add_src")
    else:
        if not compat["common_columns"]:
            st.error("These datasets have no matching column names to join on.", title="No shared key")
            st.stop()
        key_default = compat["candidate_keys"][0]["column"] if compat["candidate_keys"] else compat["common_columns"][0]
        o1, o2 = st.columns(2)
        join_key = o1.selectbox(
            "Shared join key",
            compat["common_columns"],
            index=compat["common_columns"].index(key_default),
            key="merge_join_key",
        )
        join_type = o2.selectbox("Join type", ["inner", "left", "outer"], index=1, key="merge_join_type")

    try:
        preview_df = combine_dataframes(
            named_dfs,
            mode="concat" if is_concat else "merge",
            settings=SETTINGS,
            align=align,  # type: ignore[arg-type]
            add_source_column=add_source,
            join_key=join_key,
            join_type=join_type,  # type: ignore[arg-type]
        )
        st.markdown(f"**Combined preview** — `{len(preview_df):,}` rows × `{len(preview_df.columns)}` columns")
        st.dataframe(
            preview_df.head(50),
            width="stretch",
            alt="Preview of the first 50 rows of the combined dataset",
        )
        out_col, btn_col = st.columns([2, 1], vertical_alignment="bottom")
        out_name = out_col.text_input("New dataset name", value="combined_dataset.csv", key="merge_out_name")
        if btn_col.button("Create & open combined dataset", type="primary", width="stretch", key="merge_save_btn"):
            new_meta, _ = save_combined_dataset(
                dataset_ids=picked_ids,
                output_name=out_name,
                mode="concat" if is_concat else "merge",
                storage=STORAGE,
                settings=SETTINGS,
                align=align,  # type: ignore[arg-type]
                add_source_column=add_source,
                join_key=join_key,
                join_type=join_type,  # type: ignore[arg-type]
            )
            _reset_dataset_state(new_meta["dataset_id"])
            st.session_state.dp_pending_nav = "Dashboard"
            st.rerun()
    except AppError as exc:
        st.error(exc.message, title="Cannot combine datasets")
        if exc.hint:
            st.caption(exc.hint)
    st.stop()

# Empty state when no dataset is loaded
if not dataset_id:
    st.title("Your Data Science Workspace")
    st.caption("Turn tabular datasets into interactive dashboards, reproducible AutoML experiments, and live predictions.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Formats", "CSV · XLSX")
    c2.metric("Algorithms", "16 installed")
    c3.metric("Upload limit", "25 MB")
    c4.metric("Validation", "CV + Holdout")

    with st.container(border=True):
        st.subheader("Start with a dataset")
        st.markdown(
            "Upload your own `.csv` or `.xlsx` file in the sidebar, or launch one of the synthetic sample datasets below to explore live dashboards, correlations, preprocessing previews, AutoML leaderboards, Prediction Studio, and standalone `.ipynb` notebook export."
        )
        b1, b2 = st.columns(2)
        with b1:
            if st.button(":material/dataset: Explore churn classification", type="primary", width="stretch", key="hero_clf"):
                _load_sample("classification", "churn_classification_sample.csv")
                st.rerun()
        with b2:
            if st.button(":material/home_work: Explore housing regression", width="stretch", key="hero_reg"):
                _load_sample("regression", "housing_regression_sample.csv")
                st.rerun()
    st.stop()

meta = STORAGE.load_dataset_metadata(dataset_id)
df = _load_cached_df(dataset_id, str(SETTINGS.data_dir))
profile = profile_dataframe(meta, df)
num_col_names = [c.name for c in profile.columns if c.inferred_type == "numeric"]
cat_col_names = [c.name for c in profile.columns if c.inferred_type != "numeric" and c.unique_count <= 25]

# Compact header
h_left, h_right = st.columns([3, 1.5], vertical_alignment="bottom")
with h_left:
    st.title(profile.filename)
    st.caption(
        f"`{profile.content_fingerprint[:14]}…` · {profile.row_count:,} rows × {profile.column_count} cols · {_fmt_bytes(profile.memory_bytes)} in memory"
    )
with h_right:
    if section not in ("AutoML", "Results & Predict"):
        st.button(
            ":material/play_arrow: Train models",
            type="primary",
            width="stretch",
            key="hdr_train_btn",
            on_click=_go_to,
            args=("AutoML",),
        )
    elif active_exp_id and section != "Results & Predict":
        st.button(
            ":material/leaderboard: View results",
            type="primary",
            width="stretch",
            key="hdr_results_btn",
            on_click=_go_to,
            args=("Results & Predict",),
        )

# ---------------------------------------------------------------------------
# 1. DYNAMIC DATA DASHBOARD
# ---------------------------------------------------------------------------
if section == "Dashboard":
    # Interactive filter toolbar
    filtered = df.copy()
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.2, 1.6, 1.2], vertical_alignment="bottom")
        with f1:
            filter_col = st.selectbox(
                "Filter by category",
                ["None"] + cat_col_names,
                key="dash_filter_col",
            )
        with f2:
            if filter_col != "None":
                vals = sorted(df[filter_col].dropna().astype(str).unique().tolist())
                picked_vals = st.multiselect(
                    f"Values in {filter_col}",
                    vals,
                    default=vals,
                    key=f"dash_filter_vals_{filter_col}",
                )
                filtered = filtered[filtered[filter_col].astype(str).isin(picked_vals)]
            else:
                st.caption("Pick a categorical column to slice every KPI and chart dynamically.")
        with f3:
            kpi_num = st.selectbox(
                "KPI numeric column",
                num_col_names if num_col_names else ["—"],
                key="dash_kpi_num",
            )

    # Responsive KPI row
    k1, k2, k3, k4, k5 = st.columns(5)
    pct_shown = (len(filtered) / max(len(df), 1)) * 100.0
    miss_filtered = int(filtered.isna().sum().sum())
    miss_pct = (miss_filtered / max(len(filtered) * max(len(filtered.columns), 1), 1)) * 100.0
    k1.metric("Rows shown", f"{len(filtered):,}", delta=f"{pct_shown:.0f}% of total" if filter_col != "None" else None)
    k2.metric("Columns", str(len(filtered.columns)))
    k3.metric("Missing cells", f"{miss_filtered:,}", delta=f"{miss_pct:.1f}%", delta_color="inverse" if miss_filtered > 0 else "off")
    k4.metric("Duplicates", f"{int(filtered.duplicated().sum()):,}")
    if kpi_num in filtered.columns and num_col_names:
        num_s = pd.to_numeric(filtered[kpi_num], errors="coerce").dropna()
        k5.metric(f"Avg {kpi_num}", _fmt_metric(float(num_s.mean()), 2) if len(num_s) else "—")
    else:
        k5.metric("Memory", _fmt_bytes(profile.memory_bytes))

    if filtered.empty:
        st.warning("No rows match the active filter. Select at least one category value.", title="Empty slice")
        st.stop()

    # Row 1 of charts: Group-by Aggregation + Numeric Distribution
    row1_l, row1_r = st.columns(2)
    with row1_l:
        with st.container(border=True):
            if cat_col_names and num_col_names:
                g1, g2, g3 = st.columns([1.2, 1.2, 0.9])
                grp_col = g1.selectbox("Group by", cat_col_names, key="dash_grp_col")
                agg_num = g2.selectbox("Measure", num_col_names, key="dash_agg_num")
                agg_fn = g3.selectbox("Aggregate", ["mean", "median", "sum", "count"], key="dash_agg_fn")

                tmp = filtered[[grp_col, agg_num]].copy()
                tmp[agg_num] = pd.to_numeric(tmp[agg_num], errors="coerce")
                grouped = (
                    tmp.dropna(subset=[grp_col])
                    .groupby(grp_col, as_index=False)[agg_num]
                    .agg(agg_fn)
                    .sort_values(agg_num, ascending=False)
                    .head(12)
                )
                fig_grp = go.Figure(
                    go.Bar(
                        x=grouped[grp_col].astype(str),
                        y=grouped[agg_num],
                        marker_color=BLUE,
                        text=[_fmt_metric(float(v), 2) for v in grouped[agg_num]],
                        textposition="auto",
                    )
                )
                fig_grp.update_layout(**_chart_layout(f"{agg_fn.title()} {agg_num} by {grp_col}", height=310))
                st.plotly_chart(fig_grp, width="stretch", alt=f"Bar chart showing {agg_fn} of {agg_num} grouped by {grp_col}")
            else:
                st.info("Need both categorical and numeric columns for group-by comparison.")

    with row1_r:
        with st.container(border=True):
            if num_col_names:
                dist_col = st.selectbox("Distribution column", num_col_names, key="dash_dist_num")
                series = pd.to_numeric(filtered[dist_col], errors="coerce").dropna()
                fig_hist = go.Figure()
                fig_hist.add_histogram(x=series, nbinsx=20, marker_color=BLUE, opacity=0.88, name="Count")
                mean_val = float(series.mean()) if len(series) else 0
                fig_hist.add_vline(
                    x=mean_val,
                    line_dash="dash",
                    line_color=AMBER,
                    annotation_text=f"mean {mean_val:,.1f}",
                )
                fig_hist.update_layout(**_chart_layout(f"Distribution of {dist_col}", height=310, xaxis_title=dist_col, yaxis_title="Rows"))
                st.plotly_chart(fig_hist, width="stretch", alt=f"Histogram showing distribution and mean of {dist_col}")
            else:
                st.info("No numeric columns available for distribution plotting.")

    # Row 2 of charts: Category Breakdown + 2D Scatter Explorer
    row2_l, row2_r = st.columns(2)
    with row2_l:
        with st.container(border=True):
            if cat_col_names:
                bd_col = st.selectbox("Category breakdown", cat_col_names, key="dash_bd_col")
                vc = filtered[bd_col].dropna().astype(str).value_counts().head(10)
                total_vc = max(int(vc.sum()), 1)
                fig_bd = go.Figure(
                    go.Bar(
                        orientation="h",
                        y=list(reversed(vc.index.tolist())),
                        x=list(reversed(vc.values.tolist())),
                        marker_color=BLUE,
                        text=[f"{v} ({v / total_vc * 100:.1f}%)" for v in reversed(vc.values.tolist())],
                        textposition="auto",
                    )
                )
                fig_bd.update_layout(**_chart_layout(f"Row count by {bd_col}", height=310, margin={"l": 120, "t": 44, "r": 24, "b": 40}))
                st.plotly_chart(fig_bd, width="stretch", alt=f"Horizontal bar chart of counts across {bd_col}")
            else:
                st.info("No low-cardinality categorical columns found.")

    with row2_r:
        with st.container(border=True):
            if len(num_col_names) >= 2:
                sc1, sc2, sc3 = st.columns(3)
                x_col = sc1.selectbox("X axis", num_col_names, index=0, key="dash_x")
                y_col = sc2.selectbox("Y axis", num_col_names, index=1, key="dash_y")
                c_col = sc3.selectbox("Color by", ["None"] + cat_col_names, key="dash_color")
                sample_df = filtered if len(filtered) <= 800 else filtered.sample(800, random_state=42)
                fig_sc = go.Figure()
                if c_col != "None":
                    palette = [BLUE, GREEN, AMBER, "#ef4444", "#a1a1aa", "#60a5fa"]
                    for idx, (lbl, grp) in enumerate(sample_df.groupby(c_col)):
                        fig_sc.add_scatter(
                            x=pd.to_numeric(grp[x_col], errors="coerce"),
                            y=pd.to_numeric(grp[y_col], errors="coerce"),
                            mode="markers",
                            name=str(lbl),
                            marker={"size": 6, "opacity": 0.72, "color": palette[idx % len(palette)]},
                        )
                else:
                    fig_sc.add_scatter(
                        x=pd.to_numeric(sample_df[x_col], errors="coerce"),
                        y=pd.to_numeric(sample_df[y_col], errors="coerce"),
                        mode="markers",
                        marker={"size": 6, "opacity": 0.72, "color": BLUE},
                    )
                fig_sc.update_layout(**_chart_layout(f"{y_col} vs {x_col}", height=310, xaxis_title=x_col, yaxis_title=y_col))
                st.plotly_chart(fig_sc, width="stretch", alt=f"Scatter plot comparing {y_col} against {x_col}")
            else:
                st.info("Need at least two numeric columns for scatter exploration.")

# ---------------------------------------------------------------------------
# 2. ANALYZE (Schema, Preview, Quality, Statistics, Correlations)
# ---------------------------------------------------------------------------
elif section == "Analyze":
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
            st.dataframe(schema_df, hide_index=True, width="stretch", alt="Dataset column schema summary")
        with right:
            col_pick = st.selectbox("Inspect column", [c.name for c in profile.columns], key="dist_col")
            col_prof = next(c for c in profile.columns if c.name == col_pick)
            fig = go.Figure()
            if col_prof.histogram:
                fig.add_bar(x=[b.label for b in col_prof.histogram], y=[b.count for b in col_prof.histogram], marker_color=BLUE)
                fig.update_layout(**_chart_layout(f"{col_pick} distribution", height=320, xaxis_title="Range", yaxis_title="Rows"))
            elif col_prof.top_values:
                tv = list(reversed(col_prof.top_values))
                fig.add_bar(x=[v.count for v in tv], y=[v.value for v in tv], orientation="h", marker_color=BLUE)
                fig.update_layout(**_chart_layout(f"Top values: {col_pick}", height=320, margin={"l": 110, "t": 44, "r": 20, "b": 40}))
            st.plotly_chart(fig, width="stretch", alt=f"Distribution chart for {col_pick}")

    elif tab == "Data preview":
        st.dataframe(df.head(250), width="stretch", alt="Read-only preview of first 250 dataset rows")

    elif tab == "Data quality":
        if not profile.warnings:
            st.success("No structural quality warnings flagged.", title="Clean schema")
        else:
            for w in profile.warnings:
                (st.error if w.severity == "error" else st.warning if w.severity == "warning" else st.info)(w.message)
        missing_cols = [c for c in profile.columns if c.missing_count > 0]
        if missing_cols:
            fig = go.Figure(go.Bar(x=[c.name for c in missing_cols], y=[c.missing_percent for c in missing_cols], marker_color=AMBER))
            fig.update_layout(**_chart_layout("Missing values by column (%)", height=300, yaxis_title="Missing %"))
            st.plotly_chart(fig, width="stretch", alt="Missing value percentage by column")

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
            st.dataframe(pd.DataFrame(num_rows), hide_index=True, width="stretch", alt="Descriptive quartile statistics")
        else:
            st.info("No numeric columns found.")

    elif tab == "Correlations":
        corr = compute_correlation_matrix(df)
        if len(corr["columns"]) < 2:
            st.info("At least two numeric columns are required for Pearson correlations.")
        else:
            c1, c2 = st.columns([3, 1.4])
            with c1:
                fig = go.Figure(
                    go.Heatmap(
                        z=corr["matrix"],
                        x=corr["columns"],
                        y=corr["columns"],
                        zmin=-1,
                        zmax=1,
                        colorscale=[[0, "#b45309"], [0.5, DARK_BG], [1, BLUE]],
                        text=[["" if v is None else f"{v:.2f}" for v in row] for row in corr["matrix"]],
                        texttemplate="%{text}",
                    )
                )
                fig.update_layout(**_chart_layout("Numeric Pearson correlation matrix", height=420, yaxis_autorange="reversed", margin={"l": 110, "t": 44, "r": 20, "b": 80}))
                st.plotly_chart(fig, width="stretch", alt="Pearson correlation heatmap across numeric columns")
            with c2:
                st.subheader("Strong pairs (|r| ≥ 0.65)")
                if not corr["strong_pairs"]:
                    st.success("No strongly correlated pairs detected.")
                else:
                    st.dataframe(pd.DataFrame(corr["strong_pairs"]), hide_index=True, width="stretch", alt="Strongly correlated numeric pairs")

# ---------------------------------------------------------------------------
# 3. PREPARATION
# ---------------------------------------------------------------------------
elif section == "Preparation":
    st.subheader("Data preparation preview")
    st.caption("Raw uploads stay untouched. Learned transforms fit strictly inside each CV training fold.")
    prep_dict = dict(st.session_state.dp_prep)
    c_left, c_mid, c_right = st.columns([1.1, 1.8, 1.1])
    with c_left:
        num_imp = st.selectbox("Numeric imputation", ["median", "mean", "most_frequent"], index=["median", "mean", "most_frequent"].index(prep_dict["numeric_impute"]), key="prep_num_imp")
        num_scl = st.selectbox("Numeric scaling", ["standard", "minmax", "none"], index=["standard", "minmax", "none"].index(prep_dict["numeric_scaling"]), key="prep_num_scl")
        cat_imp = st.selectbox("Categorical imputation", ["most_frequent", "constant"], index=["most_frequent", "constant"].index(prep_dict["categorical_impute"]), key="prep_cat_imp")
        cat_enc = st.selectbox("Categorical encoding", ["onehot", "ordinal"], index=["onehot", "ordinal"].index(prep_dict["categorical_encoding"]), key="prep_cat_enc")
        clip_iqr = st.checkbox("Clip numeric outliers (IQR)", value=prep_dict["outlier_strategy"] == "clip_iqr", key="prep_clip")
        drop_dups = st.checkbox(f"Remove duplicates ({profile.duplicate_row_count} found)", value=prep_dict["drop_duplicates"], key="prep_dups")
        excluded = st.multiselect(
            "Exclude columns",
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
        m2.metric("Missing", f"{prev.missing_cells_before} → {prev.missing_cells_after}")
        m3.metric("Features", str(prev.included_feature_count))
        st.dataframe(pd.DataFrame(prev.preview_rows_after), hide_index=True, width="stretch", alt="Preview of rows after proposed preparation")
    with c_right:
        st.markdown("**Proposed steps**")
        for ev in prev.explanation_events:
            with st.container(border=True):
                st.markdown(f"**{ev['title']}** `{ev['status']}`")
                st.caption(ev["detail"])

# ---------------------------------------------------------------------------
# 4. AUTOML EXPERIMENT
# ---------------------------------------------------------------------------
elif section == "AutoML":
    st.subheader("Configure experiment")
    st.caption("Target selection is mandatory. Selection uses CV metrics only; holdout remains untouched.")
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
    task_type = c1.selectbox("Task", ["classification", "regression"], index=0 if tc.suggested_task == "classification" else 1, key="exp_task")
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
            st.session_state.dp_pred_history = []
            st.session_state.dp_pred_inputs = _fill_defaults(profile.columns, exp.config.included_features or [])
        if exp.status == "COMPLETED":
            st.success(f"Completed `{exp.experiment_id}` — selected **{exp.selected_model_name}** by CV `{exp.primary_metric}`.")
        else:
            st.error(exp.error_message or "Experiment failed.", title=f"Status: {exp.status}")

    if st.session_state.dp_experiment_id:
        last_exp = MANAGER.get_experiment(st.session_state.dp_experiment_id)
        if last_exp.status == "COMPLETED":
            with st.container(border=True):
                st.markdown(f"**Completed run:** `{last_exp.experiment_id}` · **{last_exp.selected_model_name}**")
                j1, j2, j3 = st.columns(3)
                j1.button("Open Results & Predict", type="primary", width="stretch", key="jump_results", on_click=_go_to, args=("Results & Predict",))
                j2.button("Open Explanations", width="stretch", key="jump_expl", on_click=_go_to, args=("Explanations",))
                j3.button("Open Notebook & Exports", width="stretch", key="jump_nb", on_click=_go_to, args=("Notebook & Exports",))

# ---------------------------------------------------------------------------
# 5. RESULTS & DYNAMIC PREDICTION STUDIO
# ---------------------------------------------------------------------------
elif section == "Results & Predict":
    if not active_exp_id:
        st.info("Train an experiment under **AutoML** to inspect leaderboards and launch Prediction Studio.")
        st.stop()

    exp = MANAGER.get_experiment(active_exp_id)
    winner = next((m for m in exp.models if m.selected), None)
    view_mode = st.segmented_control(
        "Results section",
        ["Training Dashboard", "Prediction Studio", "Leaderboard & Diagnostics"],
        default="Training Dashboard",
        key="res_subview",
    )

    if view_mode == "Training Dashboard":
        events = MANAGER.get_events(active_exp_id)
        dash_html = build_training_dashboard_html(exp, events)
        d_l, d_r = st.columns([3, 1.2], vertical_alignment="center")
        with d_l:
            st.caption("Interactive HTML/CSS/JS dashboard generated strictly from your trained experiment's real metrics, confusion matrix / residuals, and feature drivers.")
        with d_r:
            st.download_button(
                "Download dashboard (.html)",
                data=dash_html.encode("utf-8"),
                file_name=f"datapilot_{exp.experiment_id}_dashboard.html",
                mime="text/html",
                width="stretch",
                key="dl_dash_html",
            )
        st.iframe(
            dash_html,
            width="stretch",
            height="content",
            alt=f"Interactive training performance dashboard for experiment {exp.experiment_id}",
        )
        st.stop()

    if winner:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Selected (CV)", winner.display_name)
        m2.metric(f"CV {exp.primary_metric}", _fmt_metric(winner.validation_metrics[exp.primary_metric].value))
        m3.metric(f"Holdout {exp.primary_metric}", _fmt_metric(winner.holdout_metrics[exp.primary_metric].value))
        m4.metric("Train / Holdout", f"{exp.train_row_count} / {exp.holdout_row_count}")

    if view_mode == "Leaderboard & Diagnostics":
        st.caption(f"{exp.validation_strategy} · seed `{exp.config.random_seed}` · Holdout scores are never used for selection.")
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
        st.dataframe(pd.DataFrame(lb_rows), hide_index=True, width="stretch", alt="Model leaderboard separating CV and holdout metrics")

        completed = [m for m in exp.models if m.status == "completed" and m.validation_metrics.get(exp.primary_metric) and m.validation_metrics[exp.primary_metric].value is not None]
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                rev = list(reversed(completed))
                fig = go.Figure(
                    go.Bar(
                        orientation="h",
                        y=[m.display_name for m in rev],
                        x=[m.validation_metrics[exp.primary_metric].value for m in rev],
                        error_x={"type": "data", "array": [m.validation_metrics[exp.primary_metric].std or 0 for m in rev]},
                        marker_color=[BLUE if m.selected else MUTED for m in rev],
                    )
                )
                fig.update_layout(**_chart_layout(f"CV {exp.primary_metric} (mean ± std)", height=320, margin={"l": 180, "t": 44, "r": 20, "b": 40}))
                st.plotly_chart(fig, width="stretch", alt="Cross-validation score comparison bar chart")
        with right:
            with st.container(border=True):
                if exp.confusion_matrix:
                    cm = exp.confusion_matrix
                    fig2 = go.Figure(
                        go.Heatmap(
                            z=cm.matrix,
                            x=[f"Pred: {l}" for l in cm.labels],
                            y=[f"True: {l}" for l in cm.labels],
                            colorscale=[[0, DARK_BG], [1, BLUE]],
                            text=[[str(v) for v in r] for r in cm.matrix],
                            texttemplate="%{text}",
                            showscale=False,
                        )
                    )
                    fig2.update_layout(**_chart_layout("Holdout confusion matrix", height=320, yaxis_autorange="reversed"))
                    st.plotly_chart(fig2, width="stretch", alt="Holdout confusion matrix heatmap")
                elif exp.regression_diagnostic:
                    rd = exp.regression_diagnostic
                    lo, hi = min(min(rd.actual), min(rd.predicted)), max(max(rd.actual), max(rd.predicted))
                    fig2 = go.Figure()
                    fig2.add_scatter(x=rd.actual, y=rd.predicted, mode="markers", marker={"color": BLUE, "size": 6, "opacity": 0.78}, name="Holdout")
                    fig2.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", line={"color": MUTED, "dash": "dash"}, name="Ideal")
                    fig2.update_layout(**_chart_layout("Actual vs predicted (holdout)", height=320, xaxis_title="Actual", yaxis_title="Predicted", showlegend=False))
                    st.plotly_chart(fig2, width="stretch", alt="Actual versus predicted scatter plot")

        if exp.feature_importances:
            with st.container(border=True):
                fi = list(reversed(exp.feature_importances[:12]))
                fig3 = go.Figure(go.Bar(orientation="h", x=[i.importance for i in fi], y=[i.feature for i in fi], marker_color=BLUE))
                fig3.update_layout(**_chart_layout("Permutation feature importance (holdout)", height=300, margin={"l": 150, "t": 44, "r": 20, "b": 40}))
                st.plotly_chart(fig3, width="stretch", alt="Permutation feature importance bar chart")

    else:
        # ---- DYNAMIC PREDICTION STUDIO ----
        pipe_art = next((a for a in exp.artifacts if a.kind == "pipeline"), None)
        if not pipe_art or exp.status != "COMPLETED":
            st.warning("Fitted pipeline artifact is not ready yet.")
            st.stop()
        pipe_path = Path(STORAGE.load_artifact_index(pipe_art.artifact_id)["path"])
        pipeline = joblib.load(pipe_path)
        features = exp.config.included_features or []

        pred_mode = st.segmented_control(
            "Prediction mode",
            ["Single scenario", "Batch CSV upload"],
            default="Single scenario",
            key="pred_studio_mode",
        )

        if pred_mode == "Batch CSV upload":
            with st.container(border=True):
                st.markdown("**Batch inference on raw CSV**")
                st.caption(f"Upload a CSV containing raw feature columns: `{', '.join(features)}` (no manual scaling or encoding needed).")
                batch_file = st.file_uploader("Upload CSV for batch predictions", type=["csv"], key="batch_pred_csv")
                if batch_file is not None:
                    bdf = pd.read_csv(batch_file)
                    missing_req = [f for f in features if f not in bdf.columns]
                    if missing_req:
                        st.error(f"Missing required column(s): {', '.join(missing_req)}")
                    else:
                        frame = _prepare_prediction_frame(pipeline, bdf[features])
                        preds = pipeline.predict(frame)
                        out_df = bdf.copy()
                        out_df[f"predicted_{exp.config.target_column}"] = preds
                        st.success(f"Generated {len(out_df):,} predictions using **{exp.selected_model_name}**.")
                        st.dataframe(out_df.head(100), width="stretch", alt="Batch prediction preview table")
                        safe_csv = out_df.map(neutralize_csv_cell).to_csv(index=False).encode("utf-8")
                        st.download_button(
                            "Download predictions.csv",
                            data=safe_csv,
                            file_name=f"predictions_{exp.experiment_id}.csv",
                            mime="text/csv",
                            type="primary",
                            key="dl_batch_preds",
                        )
        else:
            # Ensure defaults exist
            if not st.session_state.dp_pred_inputs:
                st.session_state.dp_pred_inputs = _fill_defaults(profile.columns, features)

            # Quick preset toolbar
            p1, p2, p3, _ = st.columns([1.2, 1.3, 1.1, 1.4])
            if p1.button(":material/tune: Fill medians / modes", width="stretch", key="preset_defaults"):
                st.session_state.dp_actual_hint = None
                _sync_pred_widget_keys(_fill_defaults(profile.columns, features))
                st.rerun()
            if p2.button(":material/shuffle: Load real sample row", width="stretch", key="preset_random"):
                row = df.sample(1).iloc[0]
                vals = {f: ("" if pd.isna(row[f]) else str(row[f])) for f in features}
                st.session_state.dp_actual_hint = None if pd.isna(row[exp.config.target_column]) else str(row[exp.config.target_column])
                _sync_pred_widget_keys(vals)
                st.rerun()
            if p3.button(":material/backspace: Clear all", width="stretch", key="preset_clear"):
                st.session_state.dp_actual_hint = None
                _sync_pred_widget_keys({f: "" for f in features})
                st.rerun()

            col_form, col_out = st.columns([1.45, 1.05], gap="large")
            col_map = {c.name: c for c in profile.columns}
            with col_form:
                with st.container(border=True):
                    st.markdown("**Input scenario**  \n" + ":gray[Leave any field blank to test fold-fitted imputation, or enter an unseen category.]")
                    with st.form("studio_predict_form"):
                        inputs: dict[str, Any] = {}
                        grid = st.columns(2)
                        for idx, feat in enumerate(features):
                            cp = col_map.get(feat)
                            cur_val = st.session_state.dp_pred_inputs.get(feat, "")
                            with grid[idx % 2]:
                                inputs[feat] = st.text_input(
                                    f"{feat} ({cp.inferred_type if cp else 'raw'})",
                                    value=cur_val,
                                    key=f"pred_{feat}",
                                    help="Blank value triggers fold-fitted imputation.",
                                )
                        submitted = st.form_submit_button(":material/bolt: Run live prediction", type="primary", width="stretch")

            with col_out:
                with st.container(border=True):
                    st.markdown("**Prediction output**")
                    if submitted:
                        st.session_state.dp_pred_inputs = dict(inputs)
                        raw = pd.DataFrame([{k: (None if v == "" else v) for k, v in inputs.items()}])
                        frame = _prepare_prediction_frame(pipeline, raw)
                        raw_pred = pipeline.predict(frame)[0]
                        pred_val = raw_pred.item() if hasattr(raw_pred, "item") else raw_pred

                        probs_list: list[tuple[str, float]] = []
                        if exp.config.task_type == "classification" and hasattr(pipeline, "predict_proba"):
                            try:
                                p_arr = pipeline.predict_proba(frame)[0]
                                classes = list(pipeline.named_steps["model"].classes_)
                                probs_list = sorted(
                                    [(str(c), float(p)) for c, p in zip(classes, p_arr)],
                                    key=lambda x: x[1],
                                    reverse=True,
                                )
                            except Exception:
                                probs_list = []

                        st.session_state.dp_last_pred = {
                            "value": round(float(pred_val), 4) if exp.config.task_type == "regression" else str(pred_val),
                            "probs": probs_list,
                            "actual_hint": st.session_state.dp_actual_hint,
                        }
                        # Record into live session history
                        rec: dict[str, Any] = {
                            "Prediction": st.session_state.dp_last_pred["value"],
                            "Top prob": f"{probs_list[0][1] * 100:.1f}%" if probs_list else "—",
                            "Actual (if sampled)": st.session_state.dp_actual_hint or "—",
                        }
                        for f in features[:4]:
                            rec[f] = inputs[f] or "null"
                        st.session_state.dp_pred_history = [rec] + st.session_state.dp_pred_history[:9]

                    last = st.session_state.get("dp_last_pred")
                    if not last:
                        st.info("Adjust any feature on the left and click **Run live prediction**.")
                    else:
                        display_val = _fmt_metric(float(last["value"]), 2) if exp.config.task_type == "regression" else str(last["value"])
                        st.metric(
                            f"Predicted {exp.config.target_column}",
                            display_val,
                            delta=f"Actual sample: {last['actual_hint']}" if last.get("actual_hint") else None,
                        )
                        if exp.config.task_type == "classification" and last["probs"]:
                            labels = [p[0] for p in reversed(last["probs"])]
                            pcts = [round(p[1] * 100, 1) for p in reversed(last["probs"])]
                            fig_p = go.Figure(
                                go.Bar(
                                    orientation="h",
                                    y=labels,
                                    x=pcts,
                                    marker_color=[BLUE if i == len(labels) - 1 else MUTED for i in range(len(labels))],
                                    text=[f"{v:.1f}%" for v in pcts],
                                    textposition="auto",
                                )
                            )
                            fig_p.update_layout(**_chart_layout("Class probabilities (%)", height=max(190, len(labels) * 44 + 80), xaxis_range=[0, 100], margin={"l": 80, "t": 38, "r": 20, "b": 34}))
                            st.plotly_chart(fig_p, width="stretch", alt="Predicted class probability bar chart")
                        elif exp.config.task_type == "regression" and winner and winner.holdout_metrics.get("rmse") and winner.holdout_metrics["rmse"].value is not None:
                            rmse = float(winner.holdout_metrics["rmse"].value)
                            v = float(last["value"])
                            fig_band = go.Figure(
                                go.Bar(
                                    x=[v],
                                    y=["Estimate"],
                                    orientation="h",
                                    marker_color=BLUE,
                                    error_x={"type": "data", "array": [rmse], "color": AMBER},
                                )
                            )
                            fig_band.update_layout(**_chart_layout(f"Predicted value ± holdout RMSE ({_fmt_metric(rmse, 1)})", height=160, margin={"l": 80, "t": 38, "r": 24, "b": 36}))
                            st.plotly_chart(fig_band, width="stretch", alt="Regression estimate with holdout RMSE error bar")

            if st.session_state.dp_pred_history:
                st.markdown("**Recent session predictions**")
                st.dataframe(
                    pd.DataFrame(st.session_state.dp_pred_history),
                    hide_index=True,
                    width="stretch",
                    alt="History of recent live predictions in this session",
                )

# ---------------------------------------------------------------------------
# 6. EXPLANATIONS
# ---------------------------------------------------------------------------
elif section == "Explanations":
    if not active_exp_id:
        st.info("Run an experiment first to inspect recorded execution events.")
        st.stop()
    events = MANAGER.get_events(active_exp_id)
    st.subheader("Execution event log & explanations")
    st.caption("Rendered strictly from recorded OperationEvent payloads — never invented.")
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
# 7. NOTEBOOK & EXPORTS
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
    st.warning("joblib/pickle files are executable serialization formats. Load only artifacts from trusted sources.", title="Security notice")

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
