from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any, Callable

from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    task_type: str
    description: str
    is_baseline: bool
    factory: Callable[[int], Any]


@dataclass(frozen=True)
class OptionalModelNotice:
    key: str
    display_name: str
    task_type: str
    description: str
    package: str


OPTIONAL_PACKAGES: tuple[OptionalModelNotice, ...] = (
    OptionalModelNotice(
        key="xgboost_clf",
        display_name="XGBoost",
        task_type="classification",
        description="Gradient boosted decision trees (requires optional `xgboost` package).",
        package="xgboost",
    ),
    OptionalModelNotice(
        key="lightgbm_clf",
        display_name="LightGBM",
        task_type="classification",
        description="Fast leaf-wise boosted trees (requires optional `lightgbm` package).",
        package="lightgbm",
    ),
    OptionalModelNotice(
        key="xgboost_reg",
        display_name="XGBoost Regressor",
        task_type="regression",
        description="Gradient boosted decision trees (requires optional `xgboost` package).",
        package="xgboost",
    ),
    OptionalModelNotice(
        key="lightgbm_reg",
        display_name="LightGBM Regressor",
        task_type="regression",
        description="Fast leaf-wise boosted trees (requires optional `lightgbm` package).",
        package="lightgbm",
    ),
)


def _clf_registry() -> list[ModelSpec]:
    return [
        ModelSpec(
            key="dummy_classifier",
            display_name="Dummy Baseline (Most Frequent)",
            task_type="classification",
            description="Reference floor that always predicts the majority class.",
            is_baseline=True,
            factory=lambda seed: DummyClassifier(strategy="most_frequent"),
        ),
        ModelSpec(
            key="logistic_regression",
            display_name="Logistic Regression",
            task_type="classification",
            description="Fast, interpretable linear classifier well-suited as a strong baseline.",
            is_baseline=False,
            factory=lambda seed: LogisticRegression(max_iter=1000, random_state=seed),
        ),
        ModelSpec(
            key="decision_tree_clf",
            display_name="Decision Tree",
            task_type="classification",
            description="Rule-based nonlinear model; easy to inspect with bounded depth.",
            is_baseline=False,
            factory=lambda seed: DecisionTreeClassifier(max_depth=8, random_state=seed),
        ),
        ModelSpec(
            key="random_forest_clf",
            display_name="Random Forest",
            task_type="classification",
            description="Ensemble of bagged decision trees robust to mixed scales and nonlinearities.",
            is_baseline=False,
            factory=lambda seed: RandomForestClassifier(
                n_estimators=150, max_depth=16, random_state=seed, n_jobs=1
            ),
        ),
        ModelSpec(
            key="knn_clf",
            display_name="KNN (K-Nearest Neighbors)",
            task_type="classification",
            description="Distance-based classifier sensitive to feature scaling.",
            is_baseline=False,
            factory=lambda seed: KNeighborsClassifier(n_neighbors=7),
        ),
        ModelSpec(
            key="svm_clf",
            display_name="SVM (RBF Kernel)",
            task_type="classification",
            description="Margin-based classifier effective on small-to-medium tabular datasets.",
            is_baseline=False,
            factory=lambda seed: SVC(kernel="rbf", probability=True, random_state=seed),
        ),
        ModelSpec(
            key="gradient_boosting_clf",
            display_name="Gradient Boosting",
            task_type="classification",
            description="Sequential boosted trees capturing feature interactions effectively.",
            is_baseline=False,
            factory=lambda seed: GradientBoostingClassifier(
                n_estimators=120, learning_rate=0.08, max_depth=3, random_state=seed
            ),
        ),
        ModelSpec(
            key="hist_gradient_boosting_clf",
            display_name="Hist Gradient Boosting",
            task_type="classification",
            description="Histogram-based boosted trees designed for speed on larger tabular datasets.",
            is_baseline=False,
            factory=lambda seed: HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.08, random_state=seed
            ),
        ),
    ]


def _reg_registry() -> list[ModelSpec]:
    return [
        ModelSpec(
            key="dummy_regressor",
            display_name="Dummy Baseline (Mean)",
            task_type="regression",
            description="Reference floor that always predicts the training target mean.",
            is_baseline=True,
            factory=lambda seed: DummyRegressor(strategy="mean"),
        ),
        ModelSpec(
            key="linear_regression",
            display_name="Linear Regression",
            task_type="regression",
            description="Ordinary least squares baseline assuming linear feature effects.",
            is_baseline=False,
            factory=lambda seed: LinearRegression(),
        ),
        ModelSpec(
            key="ridge",
            display_name="Ridge Regression",
            task_type="regression",
            description="L2-regularized linear regression; strong, stable numeric baseline.",
            is_baseline=False,
            factory=lambda seed: Ridge(alpha=1.0, random_state=seed),
        ),
        ModelSpec(
            key="lasso",
            display_name="Lasso Regression",
            task_type="regression",
            description="L1-regularized linear regression that encourages sparse feature weights.",
            is_baseline=False,
            factory=lambda seed: Lasso(alpha=1.0, max_iter=10000, random_state=seed),
        ),
        ModelSpec(
            key="decision_tree_reg",
            display_name="Decision Tree Regressor",
            task_type="regression",
            description="Rule-based nonlinear regressor with bounded depth.",
            is_baseline=False,
            factory=lambda seed: DecisionTreeRegressor(max_depth=8, random_state=seed),
        ),
        ModelSpec(
            key="random_forest_reg",
            display_name="Random Forest Regressor",
            task_type="regression",
            description="Bagged tree ensemble effective across nonlinear tabular relationships.",
            is_baseline=False,
            factory=lambda seed: RandomForestRegressor(
                n_estimators=150, max_depth=16, random_state=seed, n_jobs=1
            ),
        ),
        ModelSpec(
            key="gradient_boosting_reg",
            display_name="Gradient Boosting Regressor",
            task_type="regression",
            description="Sequential boosted trees minimizing squared error.",
            is_baseline=False,
            factory=lambda seed: GradientBoostingRegressor(
                n_estimators=120, learning_rate=0.08, max_depth=3, random_state=seed
            ),
        ),
        ModelSpec(
            key="hist_gradient_boosting_reg",
            display_name="Hist Gradient Boosting Regressor",
            task_type="regression",
            description="Fast histogram-based boosted tree regressor.",
            is_baseline=False,
            factory=lambda seed: HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.08, random_state=seed
            ),
        ),
    ]


def list_models(task_type: str) -> list[ModelSpec]:
    if task_type == "classification":
        return _clf_registry()
    return _reg_registry()


def list_model_catalog(task_type: str | None = None) -> list[dict[str, object]]:
    tasks = [task_type] if task_type else ["classification", "regression"]
    items: list[dict[str, object]] = []
    for t in tasks:
        for spec in list_models(t):
            items.append(
                {
                    "key": spec.key,
                    "display_name": spec.display_name,
                    "task_type": spec.task_type,
                    "description": spec.description,
                    "is_baseline": spec.is_baseline,
                    "available": True,
                    "requires_package": None,
                }
            )
    for opt in OPTIONAL_PACKAGES:
        if task_type and opt.task_type != task_type:
            continue
        installed = importlib.util.find_spec(opt.package) is not None
        items.append(
            {
                "key": opt.key,
                "display_name": opt.display_name,
                "task_type": opt.task_type,
                "description": opt.description,
                "is_baseline": False,
                "available": installed,
                "requires_package": opt.package if not installed else None,
            }
        )
    return items


def get_models_for_keys(task_type: str, keys: list[str] | None) -> list[ModelSpec]:
    registry = list_models(task_type)
    if not keys:
        return registry
    lookup = {m.key: m for m in registry}
    selected = [lookup[k] for k in keys if k in lookup]
    return selected if selected else registry
