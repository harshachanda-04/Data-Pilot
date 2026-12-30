from __future__ import annotations

import io
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.metrics import r2_score, root_mean_squared_error

from app.core.config import Settings
from app.main import create_app
from app.ml.experiment_runner import ExperimentManager
from app.ml.task_detection import detect_task
from app.schemas.experiment import ExperimentConfig, PreprocessingOptions
from app.services.upload_service import ingest_upload
from app.storage.local_storage import LocalStorage, neutralize_csv_cell


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        sample_data_dir=Path(__file__).resolve().parents[2] / "sample_data",
        max_upload_mb=1,
        max_rows=5000,
        max_cols=50,
    )


@pytest.fixture()
def client(test_settings: Settings) -> TestClient:
    return TestClient(create_app(test_settings))


def test_health_endpoint(client: TestClient) -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["limits"]["max_upload_mb"] == 1


def test_upload_validation_rejects_bad_files(client: TestClient) -> None:
    # Unsupported extension
    res = client.post(
        "/api/v1/datasets",
        files={"file": ("malware.pkl", b"\x80\x04\x95\x00", "application/octet-stream")},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "unsupported_format"

    # Empty CSV
    res = client.post("/api/v1/datasets", files={"file": ("empty.csv", b"", "text/csv")})
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "empty_file"

    # Spoofed XLSX (wrong magic bytes)
    res = client.post(
        "/api/v1/datasets",
        files={"file": ("fake.xlsx", b"not a zip archive", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_xlsx"

    # Binary bytes disguised as CSV
    res = client.post(
        "/api/v1/datasets",
        files={"file": ("evil.csv", b"\x80\x04\x00\x00pickle", "text/csv")},
    )
    assert res.status_code == 400
    assert res.json()["error"]["code"] == "invalid_csv"

    # Oversized file (>1 MB limit)
    big_csv = b"a,b\n" + (b"1,2\n" * 300_000)
    res = client.post("/api/v1/datasets", files={"file": ("big.csv", big_csv, "text/csv")})
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "file_too_large"


def test_xlsx_upload_and_path_traversal_sanitization(client: TestClient) -> None:
    df = pd.DataFrame({"x": [1, 2, 3, 4], "cat": ["a", "b", "a", "b"], "y": [0, 1, 0, 1]})
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    buf.seek(0)
    res = client.post(
        "/api/v1/datasets",
        files={"file": ("../../secret/data.xlsx", buf.getvalue(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert res.status_code == 201
    profile = res.json()
    assert ".." not in profile["filename"]
    assert "/" not in profile["filename"]
    assert profile["row_count"] == 4
    assert profile["column_count"] == 3


def test_csv_formula_neutralization() -> None:
    assert neutralize_csv_cell("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert neutralize_csv_cell("+SUM(A1:A2)") == "'+SUM(A1:A2)"
    assert neutralize_csv_cell("-100") == "'-100"
    assert neutralize_csv_cell("@foo") == "'@foo"
    assert neutralize_csv_cell("normal text") == "normal text"
    assert neutralize_csv_cell(42) == 42


def test_task_detection_edge_cases() -> None:
    # Constant target blocked
    df_const = pd.DataFrame({"x": range(20), "y": [1] * 20})
    res = detect_task(df_const, "y")
    assert res.can_train is False

    # Leakage detection on regression
    df_leak = pd.DataFrame({"x": np.arange(30, dtype=float), "y": np.arange(30, dtype=float) * 2.0})
    res_leak = detect_task(df_leak, "y")
    assert res_leak.suggested_task == "regression"
    assert "x" in res_leak.leakage_candidates

    # Zero target disables MAPE warning
    df_zero = pd.DataFrame({"x": np.arange(30, dtype=float), "y": np.linspace(0, 100, 30)})
    res_zero = detect_task(df_zero, "y")
    assert any(w.code == "zero_target_mape" for w in res_zero.warnings)


def test_classification_end_to_end_and_exported_pipeline(test_settings: Settings) -> None:
    storage = LocalStorage(test_settings.data_dir)
    manager = ExperimentManager(storage, test_settings)
    sample_path = test_settings.sample_data_dir / "classification_sample.csv"
    meta, df = ingest_upload(
        filename="classification_sample.csv",
        content=sample_path.read_bytes(),
        storage=storage,
        settings=test_settings,
    )

    cfg = ExperimentConfig(
        dataset_id=meta["dataset_id"],
        target_column="churned",
        task_type="classification",
        excluded_features=["customer_id", "region"],
        primary_metric="f1",
        test_size=0.2,
        cv_folds=3,
        random_seed=42,
        preprocessing_options=PreprocessingOptions(
            numeric_impute="median",
            numeric_scaling="standard",
            categorical_impute="most_frequent",
            categorical_encoding="onehot",
            outlier_strategy="clip_iqr",
            drop_duplicates=True,
        ),
    )
    exp = manager.create_and_start(cfg, synchronous=True)
    assert exp.status == "COMPLETED", exp.error_message
    assert len([m for m in exp.models if m.status == "completed"]) >= 4
    assert exp.selected_model_key is not None
    assert exp.confusion_matrix is not None
    assert exp.dropped_duplicate_rows == 2

    # Check explanation integrity: every numeric imputation event matches recorded parameters
    events = manager.get_events(exp.experiment_id)
    imp_events = [e for e in events if e.operation_key == "numeric_imputation"]
    assert imp_events
    assert "median" in imp_events[0].rendered_explanation.lower()

    # Load exported pipeline and run inference on raw rows including an UNSEEN category + NaN!
    pipe_artifact = next(a for a in exp.artifacts if a.kind == "pipeline")
    pipe_idx = storage.load_artifact_index(pipe_artifact.artifact_id)
    pipeline = joblib.load(pipe_idx["path"])
    raw_new = df.drop(columns=["churned", "customer_id", "region"]).head(5).copy()
    raw_new.loc[0, "payment_method"] = "brand_new_crypto_method"
    raw_new.loc[1, "tenure_months"] = np.nan
    preds = pipeline.predict(raw_new)
    assert len(preds) == 5
    assert set(preds).issubset({"yes", "no"})

    # Reproducibility check: same config + seed produces equivalent CV score
    exp2 = manager.create_and_start(cfg, synchronous=True)
    m1 = next(m for m in exp.models if m.model_key == "logistic_regression")
    m2 = next(m for m in exp2.models if m.model_key == "logistic_regression")
    assert abs(m1.validation_metrics["f1"].value - m2.validation_metrics["f1"].value) < 1e-6


def test_regression_end_to_end_and_metric_sanity(test_settings: Settings) -> None:
    storage = LocalStorage(test_settings.data_dir)
    manager = ExperimentManager(storage, test_settings)
    sample_path = test_settings.sample_data_dir / "regression_sample.csv"
    meta, df = ingest_upload(
        filename="regression_sample.csv",
        content=sample_path.read_bytes(),
        storage=storage,
        settings=test_settings,
    )

    cfg = ExperimentConfig(
        dataset_id=meta["dataset_id"],
        target_column="sale_price",
        task_type="regression",
        excluded_features=["listing_id"],
        primary_metric="rmse",
        test_size=0.2,
        cv_folds=3,
        random_seed=7,
    )
    exp = manager.create_and_start(cfg, synchronous=True)
    assert exp.status == "COMPLETED", exp.error_message
    assert len([m for m in exp.models if m.status == "completed"]) >= 4
    assert exp.regression_diagnostic is not None
    winner = next(m for m in exp.models if m.selected)
    assert winner.holdout_metrics["r2"].value is not None
    assert winner.holdout_metrics["r2"].value > 0.7

    # Verify reported holdout RMSE/R2 match direct scikit-learn computation
    diag = exp.regression_diagnostic
    assert abs(winner.holdout_metrics["rmse"].value - root_mean_squared_error(diag.actual, diag.predicted)) < 1e-2
    assert abs(winner.holdout_metrics["r2"].value - r2_score(diag.actual, diag.predicted)) < 1e-3
    assert len(exp.feature_importances) > 0


def test_correlations_live_predict_and_delete_experiment(client: TestClient) -> None:
    ds = client.post("/api/v1/datasets/sample/classification")
    assert ds.status_code == 201
    did = ds.json()["dataset_id"]

    corr = client.get(f"/api/v1/datasets/{did}/correlations")
    assert corr.status_code == 200
    body = corr.json()
    assert "tenure_months" in body["columns"]
    assert len(body["matrix"]) == len(body["columns"])

    exp_res = client.post(
        "/api/v1/experiments",
        json={
            "dataset_id": did,
            "target_column": "churned",
            "task_type": "classification",
            "excluded_features": ["customer_id", "region"],
            "primary_metric": "f1",
            "test_size": 0.2,
            "cv_folds": 3,
            "random_seed": 42,
            "candidate_models": ["logistic_regression"],
        },
    )
    assert exp_res.status_code == 201
    eid = exp_res.json()["experiment_id"]

    import time
    for _ in range(40):
        st = client.get(f"/api/v1/experiments/{eid}").json()
        if st["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(0.15)
    assert st["status"] == "COMPLETED"

    # String numeric, blank (triggers median imputation), and brand new unseen category
    pred = client.post(
        f"/api/v1/experiments/{eid}/predict",
        json={
            "row": {
                "tenure_months": "12",
                "monthly_charges": "",
                "total_charges": "900",
                "support_tickets": "3",
                "contract_type": "month-to-month",
                "payment_method": "brand_new_wallet",
                "internet_service": "fiber",
                "paperless_billing": "yes",
            }
        },
    )
    assert pred.status_code == 200, pred.text
    pbody = pred.json()
    assert pbody["prediction"] in ("yes", "no")
    assert len(pbody["probabilities"]) == 2
    assert abs(sum(p["probability"] for p in pbody["probabilities"]) - 1.0) < 0.01

    nb_res = client.get(f"/api/v1/experiments/{eid}/notebook")
    assert nb_res.status_code == 200
    nb = nb_res.json()["notebook"]
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 7
    assert any("!pip install" in "".join(c["source"]) for c in code_cells)
    # Every non-magic code cell must be syntactically valid Python
    for cell in code_cells:
        src = "".join(cell["source"])
        if "!pip install" in src:
            continue
        compile(src, "<notebook-cell>", "exec")

    nb_dl = client.get(f"/api/v1/experiments/{eid}/notebook/download")
    assert nb_dl.status_code == 200
    assert "application/x-ipynb+json" in nb_dl.headers["content-type"]
    assert ".ipynb" in nb_dl.headers["content-disposition"]

    dash = client.get(f"/api/v1/experiments/{eid}/dashboard")
    assert dash.status_code == 200
    assert "text/html" in dash.headers["content-type"]
    assert "Plain-English Key Takeaways" in dash.text
    assert "Holdout Confusion Matrix" in dash.text

    # XSS escape sanity check for _safe_json
    from app.ml.dashboard_html import _safe_json
    escaped = _safe_json({"col": "</script><script>alert(1)</script>"})
    assert "</script>" not in escaped

    deleted = client.delete(f"/api/v1/experiments/{eid}")
    assert deleted.status_code == 200 and deleted.json()["deleted"] is True
    assert client.get(f"/api/v1/experiments/{eid}").status_code == 404


def test_multi_dataset_compatibility_concat_and_merge(client: TestClient) -> None:
    # 1. Stack two monthly sales files with identical schema
    jan = b"customer_id,amount,region\nC1,100,north\nC2,200,south\n"
    feb = b"customer_id,amount,region\nC1,150,north\nC3,250,east\n"
    r1 = client.post("/api/v1/datasets", files={"file": ("jan.csv", jan, "text/csv")})
    r2 = client.post("/api/v1/datasets", files={"file": ("feb.csv", feb, "text/csv")})
    assert r1.status_code == 201 and r2.status_code == 201
    id1, id2 = r1.json()["dataset_id"], r2.json()["dataset_id"]

    compat = client.post("/api/v1/datasets/compatibility", json={"dataset_ids": [id1, id2]}).json()
    assert compat["recommended_mode"] == "concat"
    assert compat["schema_overlap_pct"] == 100.0

    stacked = client.post(
        "/api/v1/datasets/merge",
        json={"dataset_ids": [id1, id2], "output_name": "q1_sales.csv", "mode": "concat", "add_source_column": True},
    )
    assert stacked.status_code == 201
    assert stacked.json()["row_count"] == 4
    assert any(c["name"] == "_source_file" for c in stacked.json()["columns"])

    # 2. Relational join on shared customer_id key
    customers = b"customer_id,tier\nC1,gold\nC2,silver\nC3,bronze\n"
    r3 = client.post("/api/v1/datasets", files={"file": ("customers.csv", customers, "text/csv")})
    id3 = r3.json()["dataset_id"]
    compat_j = client.post("/api/v1/datasets/compatibility", json={"dataset_ids": [id1, id3]}).json()
    assert compat_j["recommended_mode"] == "merge"
    assert compat_j["candidate_keys"][0]["column"] == "customer_id"

    joined = client.post(
        "/api/v1/datasets/merge",
        json={
            "dataset_ids": [id1, id3],
            "output_name": "sales_enriched.csv",
            "mode": "merge",
            "join_key": "customer_id",
            "join_type": "left",
        },
    )
    assert joined.status_code == 201
    assert joined.json()["row_count"] == 2
    assert joined.json()["column_count"] == 4

    # 3. Preview right join diagnostics + lineage endpoint
    prev = client.post(
        "/api/v1/datasets/combine/preview",
        json={"dataset_ids": [id1, id3], "mode": "merge", "join_key": "customer_id", "join_type": "right"},
    )
    assert prev.status_code == 200
    assert prev.json()["relationship_stats"]["unmatched_right"] == 1
    assert prev.json()["relationship_stats"]["output_rows"] == 3

    lineage = client.get(f"/api/v1/datasets/{joined.json()['dataset_id']}/lineage")
    assert lineage.status_code == 200
    assert len(lineage.json()["parents"]) == 2
    assert lineage.json()["lineage_operation"] == "merge"


def test_external_roles_batch_predict_and_model_registry(client: TestClient) -> None:
    import time

    # Create train & external test datasets with matching schema
    sample_csv = (Path(__file__).resolve().parents[2] / "sample_data" / "classification_sample.csv").read_bytes()
    df = pd.read_csv(io.BytesIO(sample_csv))
    tr_bytes = df.iloc[:360].to_csv(index=False).encode("utf-8")
    va_bytes = df.iloc[360:420].to_csv(index=False).encode("utf-8")
    te_bytes = df.iloc[420:].to_csv(index=False).encode("utf-8")

    tr_id = client.post("/api/v1/datasets", files={"file": ("train.csv", tr_bytes, "text/csv")}).json()["dataset_id"]
    va_id = client.post("/api/v1/datasets", files={"file": ("val.csv", va_bytes, "text/csv")}).json()["dataset_id"]
    te_id = client.post("/api/v1/datasets", files={"file": ("test.csv", te_bytes, "text/csv")}).json()["dataset_id"]

    # Train using explicit external validation & test dataset roles
    res = client.post(
        "/api/v1/experiments",
        json={
            "dataset_id": tr_id,
            "validation_dataset_id": va_id,
            "test_dataset_id": te_id,
            "target_column": "churned",
            "task_type": "classification",
            "excluded_features": ["customer_id", "region"],
            "primary_metric": "f1",
            "candidate_models": ["logistic_regression"],
            "random_seed": 42,
        },
    )
    assert res.status_code == 201, res.text
    eid = res.json()["experiment_id"]
    for _ in range(40):
        st = client.get(f"/api/v1/experiments/{eid}").json()
        if st["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(0.15)
    assert st["status"] == "COMPLETED", st.get("error_message")
    assert "External validation" in st["validation_strategy"]
    assert st["holdout_row_count"] == len(df.iloc[420:].dropna(subset=["churned"]))

    # Batch prediction with a renamed column requiring explicit column_mapping
    batch_df = df.iloc[420:435].drop(columns=["churned", "region"]).rename(columns={"tenure_months": "months_active"})
    batch_bytes = batch_df.to_csv(index=False).encode("utf-8")
    insp = client.post(
        f"/api/v1/experiments/{eid}/predict/batch/inspect",
        files={"file": ("new_batch.csv", batch_bytes, "text/csv")},
    )
    assert insp.status_code == 200
    assert "tenure_months" in insp.json()["missing_columns"]

    batch = client.post(
        f"/api/v1/experiments/{eid}/predict/batch",
        files={"file": ("new_batch.csv", batch_bytes, "text/csv")},
        data={"column_mapping": '{"tenure_months":"months_active"}', "id_column": "customer_id"},
    )
    assert batch.status_code == 200, batch.text
    assert batch.json()["row_count"] == 15
    assert batch.json()["columns"][0] == "customer_id"
    assert batch.json()["columns"][1] == "predicted_churned"
    dl = client.get(batch.json()["download_url"])
    assert dl.status_code == 200 and len(dl.content) > 0

    hist = client.get("/api/v1/predictions/history").json()
    assert any(h["mode"] == "batch" and h["row_count"] == 15 for h in hist)

    # Model Registry versioning + production promotion archives previous prod
    reg1 = client.post("/api/v1/registry/models", json={"name": "churn-clf", "experiment_id": eid})
    assert reg1.status_code == 201
    mid = reg1.json()["model_id"]
    reg2 = client.post("/api/v1/registry/models", json={"name": "churn-clf", "experiment_id": eid})
    assert len(reg2.json()["versions"]) == 2
    client.post(f"/api/v1/registry/models/{mid}/versions/1/stage", json={"stage": "production"})
    after = client.post(f"/api/v1/registry/models/{mid}/versions/2/stage", json={"stage": "production"}).json()
    stages = {v["version"]: v["stage"] for v in after["versions"]}
    assert stages == {1: "archived", 2: "production"}
    assert client.delete(f"/api/v1/registry/models/{mid}").json()["deleted"] is True


def test_new_algorithms_tuning_and_binary_curves(client: TestClient) -> None:
    import time

    catalog = client.get("/api/v1/models?include_unavailable=true").json()
    clf_keys = {m["key"] for m in catalog if m["task_type"] == "classification" and m["available"]}
    reg_keys = {m["key"] for m in catalog if m["task_type"] == "regression" and m["available"]}
    assert {"lightgbm_clf", "xgboost_clf", "gaussian_nb", "extra_trees_clf", "adaboost_clf", "mlp_clf"} <= clf_keys
    assert {"lightgbm_reg", "xgboost_reg", "elastic_net", "huber_reg", "extra_trees_reg", "knn_reg", "svr_reg", "mlp_reg"} <= reg_keys

    # Train LightGBM + XGBoost (string labels!) + Naive Bayes with quick-tuning enabled
    ds = client.post("/api/v1/datasets/sample/classification").json()
    exp_res = client.post(
        "/api/v1/experiments",
        json={
            "dataset_id": ds["dataset_id"],
            "target_column": "churned",
            "task_type": "classification",
            "excluded_features": ["customer_id"],
            "primary_metric": "f1",
            "test_size": 0.2,
            "cv_folds": 3,
            "random_seed": 42,
            "mode": "custom",
            "candidate_models": ["gaussian_nb", "lightgbm_clf", "xgboost_clf"],
            "compute_budget_seconds": 90,
            "tune_best_model": True,
        },
    )
    assert exp_res.status_code == 201
    eid = exp_res.json()["experiment_id"]
    for _ in range(80):
        st = client.get(f"/api/v1/experiments/{eid}").json()
        if st["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(0.25)
    assert st["status"] == "COMPLETED", st
    assert all(m["status"] == "completed" for m in st["models"]), st["models"]
    assert st["roc_curve"] is not None and st["roc_curve"]["score"] is not None
    assert st["pr_curve"] is not None and st["pr_curve"]["score"] is not None
    assert st["tuning_summary"] is not None
    assert "lightgbm" in st["package_versions"] and "xgboost" in st["package_versions"]

    # Notebook export must remain syntactically valid for new libraries/models
    nb = client.get(f"/api/v1/experiments/{eid}/notebook").json()["notebook"]
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code_cells:
        src = "".join(cell["source"])
        if "!pip install" in src:
            assert "lightgbm" in src and "xgboost-cpu" in src
            continue
        compile(src, "<notebook-cell>", "exec")


def test_downloads_backup_restore_and_auto_eda(client: TestClient) -> None:
    import io
    import time
    import zipfile

    # Storage mode reported on /health and /backup/status
    h = client.get("/health").json()
    assert h["storage_mode"] in ("local", "ephemeral")
    ds = client.post("/api/v1/datasets/sample/classification").json()
    did = ds["dataset_id"]

    # Explicit raw dataset download
    raw_dl = client.get(f"/api/v1/datasets/{did}/download")
    assert raw_dl.status_code == 200 and len(raw_dl.content) > 100
    assert "attachment" in raw_dl.headers.get("content-disposition", "")

    # Advanced Automated EDA (SciPy + Pandas + NumPy)
    eda_res = client.get(f"/api/v1/datasets/{did}/eda")
    assert eda_res.status_code == 200, eda_res.text
    eda = eda_res.json()
    assert 0 <= eda["quality_score"]["overall"] <= 100
    assert eda["quality_score"]["grade"] in ("A", "B", "C", "D")
    assert len(eda["distributions"]) >= 3
    assert any(d["skewness"] is not None for d in eda["distributions"])
    assert len(eda["outliers"]) >= 3
    assert eda["correlations"]["spearman"]["method"] == "spearman"
    assert len(eda["recommendations"]) >= 1

    # Train 1 quick model and test direct .joblib model download
    exp_res = client.post(
        "/api/v1/experiments",
        json={
            "dataset_id": did,
            "target_column": "churned",
            "task_type": "classification",
            "excluded_features": ["customer_id"],
            "primary_metric": "f1",
            "cv_folds": 2,
            "mode": "custom",
            "candidate_models": ["logistic_regression"],
        },
    )
    eid = exp_res.json()["experiment_id"]
    for _ in range(40):
        st = client.get(f"/api/v1/experiments/{eid}").json()
        if st["status"] in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(0.15)
    assert st["status"] == "COMPLETED"

    mdl_dl = client.get(f"/api/v1/experiments/{eid}/model/download")
    assert mdl_dl.status_code == 200 and len(mdl_dl.content) > 200

    # Export full workspace ZIP backup
    bkp = client.get("/api/v1/backup/export")
    assert bkp.status_code == 200
    assert "application/zip" in bkp.headers["content-type"]
    with zipfile.ZipFile(io.BytesIO(bkp.content), "r") as zf:
        assert "backup_manifest.json" in zf.namelist()
        assert any(n.startswith("datasets/") for n in zf.namelist())
        assert any(n.startswith("experiments/") for n in zf.namelist())

    # Delete dataset/experiment, restore from backup ZIP, verify both return
    assert client.delete(f"/api/v1/datasets/{did}").status_code == 200
    assert client.get(f"/api/v1/datasets/{did}").status_code == 404
    rest = client.post(
        "/api/v1/backup/import",
        files={"file": ("backup.zip", bkp.content, "application/zip")},
        data={"overwrite": "true"},
    )
    assert rest.status_code == 200, rest.text
    assert rest.json()["restored_files"] > 0
    assert client.get(f"/api/v1/datasets/{did}").status_code == 200
    assert client.get(f"/api/v1/experiments/{eid}/model/download").status_code == 200

    # Reject zip-slip traversal
    bad = io.BytesIO()
    with zipfile.ZipFile(bad, "w") as zf:
        zf.writestr("backup_manifest.json", '{"format":"datapilot-backup-v1"}')
        zf.writestr("datasets/../../evil.txt", "boom")
    bad_res = client.post(
        "/api/v1/backup/import",
        files={"file": ("bad.zip", bad.getvalue(), "application/zip")},
    )
    assert bad_res.status_code == 400


def test_intelligent_cleaning_assistant_and_undo(client: TestClient) -> None:
    dirty = (
        "price,income,status,region\n"
        "\"$1,000\",50,Yes,north\n"
        "\"$2,000\",52,yes ,north\n"
        "\"$1,500\",51,YES,south\n"
        "\"$1,500\",51,YES,south\n"
        "\"$3,000\",,Yes,south\n"
        "\"$4,000\",5000,yes,north\n"
        "\"$1,200\",49,No,east\n"
        "\"$1,800\",53,no ,east\n"
    ).encode("utf-8")
    up = client.post("/api/v1/datasets", files={"file": ("dirty.csv", dirty, "text/csv")})
    assert up.status_code == 201
    did = up.json()["dataset_id"]
    orig_fp = up.json()["content_fingerprint"]

    an = client.get(f"/api/v1/datasets/{did}/cleaning/analyze")
    assert an.status_code == 200, an.text
    body = an.json()
    assert body["duplicates"]["count"] == 1
    assert any(w["column"] == "price" and w["suggested_type"] == "numeric" for w in body["wrong_types"])
    inc_mr = next(m for m in body["missing_recommendations"] if m["column"] == "income")
    assert inc_mr["recommended_strategy"] == "median"
    cat_cols = {c["column"] for c in body["inconsistent_categories"]}
    assert "status" in cat_cols

    status_map = next(c["mapping"] for c in body["inconsistent_categories"] if c["column"] == "status")
    ops = [
        {"kind": "drop_duplicates"},
        {"kind": "convert_type", "column": "price", "target_type": "numeric"},
        {"kind": "fill_missing", "column": "income", "strategy": "median"},
        {"kind": "normalize_categories", "column": "status", "mapping": status_map},
    ]

    # Preview must NOT mutate stored dataset
    prev = client.post(f"/api/v1/datasets/{did}/cleaning/preview", json={"operations": ops})
    assert prev.status_code == 200, prev.text
    pv = prev.json()
    assert pv["rows_before"] == 8 and pv["rows_after"] == 7
    assert pv["missing_after"] == 0 and pv["duplicates_after"] == 0
    assert client.get(f"/api/v1/datasets/{did}").json()["row_count"] == 8

    # Apply mutates + creates undo snapshot
    ap = client.post(f"/api/v1/datasets/{did}/cleaning/apply", json={"operations": ops})
    assert ap.status_code == 200, ap.text
    assert ap.json()["undo_steps_available"] == 1
    assert ap.json()["profile"]["row_count"] == 7
    assert ap.json()["profile"]["missing_cells"] == 0
    assert ap.json()["profile"]["duplicate_row_count"] == 0

    # Undo restores exact original bytes & fingerprint
    un = client.post(f"/api/v1/datasets/{did}/cleaning/undo")
    assert un.status_code == 200, un.text
    assert un.json()["undo_steps_available"] == 0
    assert un.json()["profile"]["row_count"] == 8
    assert un.json()["profile"]["content_fingerprint"] == orig_fp



