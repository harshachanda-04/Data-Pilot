from __future__ import annotations

import json
from typing import Any

from app.schemas.experiment import ExperimentResponse, OperationEvent


def _lines(text: str) -> list[str]:
    stripped = text.strip("\n")
    raw = stripped.split("\n")
    return [line + "\n" for line in raw[:-1]] + ([raw[-1]] if raw else [])


def _md_cell(text: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def _code_cell(code: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def _model_constructor(model_key: str, seed: int) -> str:
    mapping = {
        "dummy_classifier": 'DummyClassifier(strategy="most_frequent")',
        "logistic_regression": f"LogisticRegression(max_iter=1000, random_state={seed})",
        "gaussian_nb": "GaussianNB()",
        "decision_tree_clf": f"DecisionTreeClassifier(max_depth=8, random_state={seed})",
        "extra_trees_clf": f"ExtraTreesClassifier(n_estimators=150, max_depth=18, random_state={seed}, n_jobs=1)",
        "knn_clf": "KNeighborsClassifier(n_neighbors=7)",
        "svm_clf": f'CalibratedClassifierCV(SVC(kernel="rbf", random_state={seed}), method="sigmoid", cv=3, ensemble=False)',
        "adaboost_clf": f"AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state={seed})",
        "gradient_boosting_clf": f"GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=3, random_state={seed})",
        "hist_gradient_boosting_clf": f"HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08, random_state={seed})",
        "lightgbm_clf": f"LGBMClassifier(n_estimators=120, learning_rate=0.08, num_leaves=31, n_jobs=1, verbose=-1, random_state={seed})",
        "xgboost_clf": f"XGBClassifier(n_estimators=120, learning_rate=0.08, max_depth=4, n_jobs=1, verbosity=0, random_state={seed})",
        "mlp_clf": f"MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state={seed})",
        "random_forest_clf": f"RandomForestClassifier(n_estimators=150, max_depth=16, random_state={seed}, n_jobs=1)",
        "dummy_regressor": 'DummyRegressor(strategy="mean")',
        "linear_regression": "LinearRegression()",
        "ridge": f"Ridge(alpha=1.0, random_state={seed})",
        "lasso": f"Lasso(alpha=1.0, max_iter=10000, random_state={seed})",
        "elastic_net": f"ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=10000, random_state={seed})",
        "huber_reg": "HuberRegressor(max_iter=500)",
        "decision_tree_reg": f"DecisionTreeRegressor(max_depth=8, random_state={seed})",
        "extra_trees_reg": f"ExtraTreesRegressor(n_estimators=150, max_depth=18, random_state={seed}, n_jobs=1)",
        "knn_reg": "KNeighborsRegressor(n_neighbors=7)",
        "random_forest_reg": f"RandomForestRegressor(n_estimators=150, max_depth=16, random_state={seed}, n_jobs=1)",
        "gradient_boosting_reg": f"GradientBoostingRegressor(n_estimators=120, learning_rate=0.08, max_depth=3, random_state={seed})",
        "hist_gradient_boosting_reg": f"HistGradientBoostingRegressor(max_iter=150, learning_rate=0.08, random_state={seed})",
        "lightgbm_reg": f"LGBMRegressor(n_estimators=120, learning_rate=0.08, num_leaves=31, n_jobs=1, verbose=-1, random_state={seed})",
        "xgboost_reg": f"XGBRegressor(n_estimators=120, learning_rate=0.08, max_depth=4, n_jobs=1, verbosity=0, random_state={seed})",
        "svr_reg": 'SVR(kernel="rbf", C=10.0)',
        "mlp_reg": f"MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state={seed})",
    }
    return mapping.get(model_key, f"# Unknown model key: {model_key}")


def _model_imports(task_type: str, model_keys: list[str]) -> list[str]:
    imports: list[str] = []
    if any(k.startswith("dummy_") for k in model_keys):
        imports.append(
            "from sklearn.dummy import DummyClassifier"
            if task_type == "classification"
            else "from sklearn.dummy import DummyRegressor"
        )
    linear = []
    if "logistic_regression" in model_keys:
        linear.append("LogisticRegression")
    for k, cls in (
        ("linear_regression", "LinearRegression"),
        ("ridge", "Ridge"),
        ("lasso", "Lasso"),
        ("elastic_net", "ElasticNet"),
        ("huber_reg", "HuberRegressor"),
    ):
        if k in model_keys:
            linear.append(cls)
    if linear:
        imports.append(f"from sklearn.linear_model import {', '.join(linear)}")
    if "gaussian_nb" in model_keys:
        imports.append("from sklearn.naive_bayes import GaussianNB")
    if "knn_clf" in model_keys:
        imports.append("from sklearn.neighbors import KNeighborsClassifier")
    if "knn_reg" in model_keys:
        imports.append("from sklearn.neighbors import KNeighborsRegressor")
    if "svm_clf" in model_keys:
        imports.append("from sklearn.calibration import CalibratedClassifierCV")
        imports.append("from sklearn.svm import SVC")
    if "svr_reg" in model_keys:
        imports.append("from sklearn.svm import SVR")
    if any("mlp_" in k for k in model_keys):
        imports.append(
            "from sklearn.neural_network import MLPClassifier"
            if task_type == "classification"
            else "from sklearn.neural_network import MLPRegressor"
        )
    if any("decision_tree" in k for k in model_keys):
        imports.append(
            "from sklearn.tree import DecisionTreeClassifier"
            if task_type == "classification"
            else "from sklearn.tree import DecisionTreeRegressor"
        )
    ensemble = []
    if any("extra_trees" in k for k in model_keys):
        ensemble.append("ExtraTreesClassifier" if task_type == "classification" else "ExtraTreesRegressor")
    if any("random_forest" in k for k in model_keys):
        ensemble.append("RandomForestClassifier" if task_type == "classification" else "RandomForestRegressor")
    if "adaboost_clf" in model_keys:
        ensemble.append("AdaBoostClassifier")
    if any(k.startswith("gradient_boosting") for k in model_keys):
        ensemble.append(
            "GradientBoostingClassifier" if task_type == "classification" else "GradientBoostingRegressor"
        )
    if any(k.startswith("hist_gradient_boosting") for k in model_keys):
        ensemble.append(
            "HistGradientBoostingClassifier"
            if task_type == "classification"
            else "HistGradientBoostingRegressor"
        )
    if ensemble:
        imports.append(f"from sklearn.ensemble import {', '.join(ensemble)}")
    if any("lightgbm" in k for k in model_keys):
        imports.append(
            "from lightgbm import LGBMClassifier"
            if task_type == "classification"
            else "from lightgbm import LGBMRegressor"
        )
    if any("xgboost" in k for k in model_keys):
        imports.append(
            "from xgboost import XGBClassifier"
            if task_type == "classification"
            else "from xgboost import XGBRegressor"
        )
    return imports


def _build_scoring_expr(task_type: str, primary_metric: str, binary: bool) -> str:
    if task_type == "classification":
        if primary_metric == "f1":
            return '"f1" if y.nunique() == 2 else "f1_weighted"' if binary else '"f1_weighted"'
        if primary_metric == "precision":
            return '"precision"' if binary else '"precision_weighted"'
        if primary_metric == "recall":
            return '"recall"' if binary else '"recall_weighted"'
        if primary_metric == "roc_auc":
            return '"roc_auc"' if binary else '"roc_auc_ovr_weighted"'
        return f'"{primary_metric}"'
    if primary_metric == "rmse":
        return '"neg_root_mean_squared_error"'
    if primary_metric == "mae":
        return '"neg_mean_absolute_error"'
    if primary_metric == "mape":
        return '"neg_mean_absolute_percentage_error"'
    return '"r2"'


def build_notebook_dict(exp: ExperimentResponse, events: list[OperationEvent]) -> dict[str, Any]:
    """Generate a self-contained, reproducible Jupyter Notebook v4 dict from an experiment."""
    cfg = exp.config
    opts = cfg.preprocessing_options
    pv = exp.package_versions
    model_keys = [m.model_key for m in exp.models] or [
        "logistic_regression" if cfg.task_type == "classification" else "ridge"
    ]
    winner_key = exp.selected_model_key or model_keys[0]
    is_clf = cfg.task_type == "classification"
    is_binary = is_clf and exp.confusion_matrix is not None and len(exp.confusion_matrix.labels) == 2

    # 1. Title & reproducibility metadata
    header_md = f"""# DataPilot AI — Reproducible Experiment Notebook

- **Experiment ID:** `{exp.experiment_id}`
- **Dataset:** `{exp.dataset_filename}`
- **SHA-256 fingerprint:** `{exp.dataset_fingerprint}`
- **Task:** `{cfg.task_type}`
- **Target column:** `{cfg.target_column}`
- **Primary metric (CV selection):** `{exp.primary_metric}`
- **Validation strategy:** {exp.validation_strategy or f"{cfg.cv_folds}-fold CV"}
- **Holdout test size:** `{cfg.test_size}` (untouched until after model selection)
- **Random seed:** `{cfg.random_seed}`
- **Selected model (best observed under CV):** **{exp.selected_model_name or winner_key}**

> **Evaluation honesty note:** Model selection used cross-validation scores only. Holdout scores do not guarantee future real-world accuracy."""

    # 2. Exact pip install command matching recorded package versions
    pip_pkgs = [
        f"pandas=={pv.get('python_pandas', '2.2.0')}",
        f"numpy=={pv.get('numpy', '1.26.0')}",
        f"scikit-learn=={pv.get('scikit_learn', '1.5.0')}",
        f"joblib=={pv.get('joblib', '1.4.0')}",
    ]
    if exp.dataset_filename.lower().endswith(".xlsx"):
        pip_pkgs.append("openpyxl")
    if any("lightgbm" in k for k in model_keys):
        pip_pkgs.append(f"lightgbm=={pv['lightgbm']}" if "lightgbm" in pv else "lightgbm")
    if any("xgboost" in k for k in model_keys):
        pip_pkgs.append(f"xgboost-cpu=={pv['xgboost']}" if "xgboost" in pv else "xgboost-cpu")
    install_cmd = f"# Run once in your environment\n!pip install {' '.join(pip_pkgs)}"

    # 3. Imports cell
    scaler_imp = (
        "StandardScaler, "
        if opts.numeric_scaling == "standard"
        else "MinMaxScaler, "
        if opts.numeric_scaling == "minmax"
        else ""
    )
    enc_imp = "OrdinalEncoder" if opts.categorical_encoding == "ordinal" else "OneHotEncoder"
    cv_imp = "StratifiedKFold" if is_clf else "KFold"
    metric_imp = (
        "classification_report, confusion_matrix, f1_score, accuracy_score"
        if is_clf
        else "root_mean_squared_error, mean_absolute_error, r2_score"
    )
    model_imp_lines = "\n".join(_model_imports(cfg.task_type, model_keys))
    imports_code = f"""import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import {metric_imp}
from sklearn.model_selection import {cv_imp}, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import {scaler_imp}{enc_imp}
{model_imp_lines}"""

    # 4. Data loading & target/feature split
    load_fn = "pd.read_excel" if exp.dataset_filename.lower().endswith(".xlsx") else "pd.read_csv"
    dedup_line = "\ndf = df.drop_duplicates().reset_index(drop=True)" if opts.drop_duplicates else "\n# Duplicate removal disabled (raw rows preserved)"
    y_cast = f'y = df["{cfg.target_column}"].astype(str)' if is_clf else f'y = pd.to_numeric(df["{cfg.target_column}"], errors="coerce")'
    features_repr = json.dumps(cfg.included_features or [])
    excluded_repr = json.dumps(cfg.excluded_features or [])
    load_code = f"""DATA_PATH = "{exp.dataset_filename}"
TARGET = "{cfg.target_column}"
FEATURES = {features_repr}
EXCLUDED = {excluded_repr}
RANDOM_SEED = {cfg.random_seed}

df = {load_fn}(DATA_PATH){dedup_line}
df = df.dropna(subset=[TARGET]).reset_index(drop=True)

X = df[FEATURES].copy()
{y_cast}
if not {str(is_clf)}:
    valid = y.notna()
    X, y = X.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True)

print(f"Loaded {{len(X)}} rows and {{len(FEATURES)}} features.")"""

    # 5. Train / holdout split
    stratify_line = "    stratify=y," if is_clf else "    stratify=None,"
    split_code = f"""X_train, X_holdout, y_train, y_holdout = train_test_split(
    X,
    y,
    test_size={cfg.test_size},
    random_state=RANDOM_SEED,
{stratify_line}
)
print(f"Train rows: {{len(X_train)}} | Holdout rows (untouched): {{len(X_holdout)}}")"""

    # 6. Leakage-safe preprocessing pipeline (standalone helpers inlined!)
    num_steps = []
    if opts.numeric_impute != "none":
        num_steps.append(f'    ("imputer", SimpleImputer(strategy="{opts.numeric_impute}")),')
    if opts.outlier_strategy == "clip_iqr":
        num_steps.append(f'    ("clipper", IQRClipper(factor={opts.outlier_iqr_factor})),')
    if opts.numeric_scaling == "standard":
        num_steps.append('    ("scaler", StandardScaler()),')
    elif opts.numeric_scaling == "minmax":
        num_steps.append('    ("scaler", MinMaxScaler()),')
    if not num_steps:
        num_steps.append('    ("identity", "passthrough"),')

    cat_imp_line = (
        f'SimpleImputer(strategy="constant", fill_value="{opts.categorical_constant_fill}")'
        if opts.categorical_impute == "constant"
        else 'SimpleImputer(strategy="most_frequent")'
    )
    cat_enc_line = (
        'OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)'
        if opts.categorical_encoding == "ordinal"
        else 'OneHotEncoder(handle_unknown="ignore", sparse_output=False)'
    )

    prep_code = f"""# Standalone helpers matching DataPilot AI's preprocessing engine
class IQRClipper(BaseEstimator, TransformerMixin):
    def __init__(self, factor=1.5):
        self.factor = factor
    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        q1, q3 = np.nanpercentile(arr, 25, axis=0), np.nanpercentile(arr, 75, axis=0)
        iqr = q3 - q1
        self.lower_, self.upper_ = q1 - self.factor * iqr, q3 + self.factor * iqr
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_, self.upper_)

class ToStringTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        frame = pd.DataFrame(X).where(lambda d: d.notna(), np.nan).astype(object)
        for c in frame.columns:
            m = frame[c].notna()
            frame.loc[m, c] = frame.loc[m, c].astype(str)
        return frame.to_numpy(dtype=object)

def build_preprocessor(frame):
    num_cols = [c for c in frame.columns if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])]
    cat_cols = [c for c in frame.columns if c not in num_cols]
    transformers = []
    if num_cols:
        num_pipe = Pipeline([
{chr(10).join(num_steps)}
        ])
        transformers.append(("num", num_pipe, num_cols))
    if cat_cols:
        cat_pipe = Pipeline([
            ("to_str", ToStringTransformer()),
            ("imputer", {cat_imp_line}),
            ("encoder", {cat_enc_line}),
        ])
        transformers.append(("cat", cat_pipe, cat_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")"""

    # 7. Cross-validation & model comparison
    scoring_expr = _build_scoring_expr(cfg.task_type, exp.primary_metric, is_binary)
    models_lines = "\n".join(
        f'    "{m.display_name}": {_model_constructor(m.model_key, cfg.random_seed)},'
        for m in exp.models
    )
    cv_code = f"""cv = {cv_imp}(n_splits={cfg.cv_folds}, shuffle=True, random_state=RANDOM_SEED)
scoring = {scoring_expr}
negate = scoring.startswith("neg_")

candidates = {{
{models_lines}
}}

results = []
for name, model in candidates.items():
    pipe = Pipeline([("preprocessor", build_preprocessor(X_train)), ("model", model)])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring)
    if negate:
        scores = -scores
    results.append({{"model": name, "cv_mean": scores.mean(), "cv_std": scores.std()}})

leaderboard = pd.DataFrame(results).sort_values("cv_mean", ascending=negate).reset_index(drop=True)
print(leaderboard.to_string(index=False))"""

    # 8. Final refit & untouched holdout evaluation
    winner_ctor = _model_constructor(winner_key, cfg.random_seed)
    eval_block = (
        """print("Holdout Accuracy:", round(accuracy_score(y_holdout, y_pred), 4))
print("Holdout F1:", round(f1_score(y_holdout, y_pred, average="binary" if y.nunique() == 2 else "weighted", zero_division=0), 4))
print("\\nConfusion Matrix:\\n", confusion_matrix(y_holdout, y_pred))
print("\\nClassification Report:\\n", classification_report(y_holdout, y_pred, zero_division=0))"""
        if is_clf
        else """print("Holdout RMSE:", round(root_mean_squared_error(y_holdout, y_pred), 4))
print("Holdout MAE:", round(mean_absolute_error(y_holdout, y_pred), 4))
print("Holdout R2:", round(r2_score(y_holdout, y_pred), 4))"""
    )
    final_code = f"""# Selected model (by CV only): {exp.selected_model_name or winner_key}
final_pipeline = Pipeline([
    ("preprocessor", build_preprocessor(X_train)),
    ("model", {winner_ctor}),
])
final_pipeline.fit(X_train, y_train)
y_pred = final_pipeline.predict(X_holdout)

{eval_block}"""

    # 9. Export / reload pipeline & inference test
    pipe_file = f"datapilot_{exp.experiment_id}_pipeline.joblib"
    export_code = f"""joblib.dump(final_pipeline, "{pipe_file}")
reloaded = joblib.load("{pipe_file}")

# Run inference directly on raw input rows (no manual scaling or encoding required)
sample_preds = reloaded.predict(X_holdout.head(5))
print("Sample predictions:", sample_preds)"""

    # 10. Recorded execution log (from actual OperationEvents)
    ev_lines = ["## Recorded Execution Event Log (DataPilot AI)", ""]
    for ev in events:
        ev_lines.append(
            f"- **#{ev.sequence} {ev.title}** (`{ev.status}`): {ev.rendered_explanation}"
        )
    events_md = "\n".join(ev_lines)

    # 11. CLI commands used to start DataPilot AI locally
    cli_md = """## Exact Local Commands Used

```powershell
# Backend (FastAPI + scikit-learn)
cd backend
.\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8010 --reload

# Frontend (React + Vite + Tailwind + Plotly)
cd frontend
$env:VITE_API_TARGET="http://127.0.0.1:8010"
npm run dev -- --host 127.0.0.1 --port 5174 --strictPort

# Run automated tests
cd backend
.\\.venv\\Scripts\\python.exe -m pytest -v
```"""

    cells = [
        _md_cell(header_md),
        _md_cell("### 1. Install pinned dependencies"),
        _code_cell(install_cmd),
        _md_cell("### 2. Imports"),
        _code_cell(imports_code),
        _md_cell("### 3. Load dataset and select features"),
        _code_cell(load_code),
        _md_cell("### 4. Split train and untouched holdout test set"),
        _code_cell(split_code),
        _md_cell("### 5. Define leakage-safe preprocessing pipeline"),
        _code_cell(prep_code),
        _md_cell("### 6. Cross-validate candidate models (selection on CV only)"),
        _code_cell(cv_code),
        _md_cell("### 7. Refit selected pipeline & evaluate once on holdout"),
        _code_cell(final_code),
        _md_cell("### 8. Save, reload, and run inference on raw rows"),
        _code_cell(export_code),
        _md_cell(events_md),
        _md_cell(cli_md),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "datapilot_experiment_id": exp.experiment_id,
        },
        "cells": cells,
    }
