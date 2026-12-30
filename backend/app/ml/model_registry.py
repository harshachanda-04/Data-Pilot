from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import (
    ElasticNet,
    HuberRegressor,
    Lasso,
    LinearRegression,
    LogisticRegression,
    Ridge,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

HAS_LIGHTGBM = importlib.util.find_spec("lightgbm") is not None
HAS_XGBOOST = importlib.util.find_spec("xgboost") is not None


class LabelEncodedXGBClassifier(BaseEstimator, ClassifierMixin):
    """Wrap XGBClassifier so arbitrary string/object class labels work transparently and pickle cleanly."""

    def __init__(
        self,
        n_estimators: int = 120,
        learning_rate: float = 0.08,
        max_depth: int = 4,
        subsample: float = 0.9,
        colsample_bytree: float = 0.9,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit(self, X: Any, y: Any) -> "LabelEncodedXGBClassifier":
        from xgboost import XGBClassifier

        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        n_classes = len(self.classes_)
        eval_metric = "logloss" if n_classes == 2 else "mlogloss"
        self.model_ = XGBClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            eval_metric=eval_metric,
            n_jobs=1,
            verbosity=0,
            random_state=self.random_state,
        )
        self.model_.fit(X, y_idx)
        return self

    def predict(self, X: Any) -> np.ndarray:
        idx = self.model_.predict(X).astype(int)
        return self.classes_[idx]

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)


def _lgbm_clf(seed: int) -> Any:
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_estimators=120,
        learning_rate=0.08,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=1,
        verbose=-1,
        random_state=seed,
    )


def _lgbm_reg(seed: int) -> Any:
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        n_estimators=120,
        learning_rate=0.08,
        num_leaves=31,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=1,
        verbose=-1,
        random_state=seed,
    )


def _xgb_reg(seed: int) -> Any:
    from xgboost import XGBRegressor

    return XGBRegressor(
        n_estimators=120,
        learning_rate=0.08,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        n_jobs=1,
        verbosity=0,
        random_state=seed,
    )


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    task_type: str
    description: str
    is_baseline: bool
    family: str
    speed: str  # "fast" | "medium" | "heavy"
    factory: Callable[[int], Any]
    tune_grid: dict[str, list[Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class OptionalModelNotice:
    key: str
    display_name: str
    task_type: str
    description: str
    family: str
    speed: str
    package: str


OPTIONAL_PACKAGES: tuple[OptionalModelNotice, ...] = (
    OptionalModelNotice(
        key="lightgbm_clf",
        display_name="LightGBM",
        task_type="classification",
        description="Fast leaf-wise gradient boosted trees with low memory footprint.",
        family="Boosting",
        speed="fast",
        package="lightgbm",
    ),
    OptionalModelNotice(
        key="xgboost_clf",
        display_name="XGBoost",
        task_type="classification",
        description="Regularized gradient boosted decision trees (CPU build).",
        family="Boosting",
        speed="medium",
        package="xgboost",
    ),
    OptionalModelNotice(
        key="lightgbm_reg",
        display_name="LightGBM Regressor",
        task_type="regression",
        description="Fast leaf-wise gradient boosted tree regressor with low memory footprint.",
        family="Boosting",
        speed="fast",
        package="lightgbm",
    ),
    OptionalModelNotice(
        key="xgboost_reg",
        display_name="XGBoost Regressor",
        task_type="regression",
        description="Regularized gradient boosted decision tree regressor (CPU build).",
        family="Boosting",
        speed="medium",
        package="xgboost",
    ),
)


def _clf_registry() -> list[ModelSpec]:
    # Ordered fast -> medium -> heavy so quick high-value estimators finish first and never starve behind heavy models.
    specs: list[ModelSpec] = [
        ModelSpec(
            key="dummy_classifier",
            display_name="Dummy Baseline (Most Frequent)",
            task_type="classification",
            description="Reference floor that always predicts the majority class.",
            is_baseline=True,
            family="Baseline",
            speed="fast",
            factory=lambda seed: DummyClassifier(strategy="most_frequent"),
        ),
        ModelSpec(
            key="logistic_regression",
            display_name="Logistic Regression",
            task_type="classification",
            description="Fast, interpretable linear classifier well-suited as a strong baseline.",
            is_baseline=False,
            family="Linear",
            speed="fast",
            factory=lambda seed: LogisticRegression(max_iter=1000, random_state=seed),
            tune_grid={"model__C": [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]},
        ),
        ModelSpec(
            key="gaussian_nb",
            display_name="Gaussian Naive Bayes",
            task_type="classification",
            description="Ultra-fast probabilistic classifier assuming conditionally independent features.",
            is_baseline=False,
            family="Linear",
            speed="fast",
            factory=lambda seed: GaussianNB(),
            tune_grid={"model__var_smoothing": [1e-10, 1e-9, 1e-8, 1e-7, 1e-6]},
        ),
        ModelSpec(
            key="decision_tree_clf",
            display_name="Decision Tree",
            task_type="classification",
            description="Rule-based nonlinear model; easy to inspect with bounded depth.",
            is_baseline=False,
            family="Tree / Ensemble",
            speed="fast",
            factory=lambda seed: DecisionTreeClassifier(max_depth=8, random_state=seed),
            tune_grid={"model__max_depth": [4, 6, 8, 12, None], "model__min_samples_leaf": [1, 2, 5, 10]},
        ),
        ModelSpec(
            key="knn_clf",
            display_name="KNN (K-Nearest Neighbors)",
            task_type="classification",
            description="Distance-based classifier sensitive to feature scaling.",
            is_baseline=False,
            family="Distance",
            speed="fast",
            factory=lambda seed: KNeighborsClassifier(n_neighbors=7),
            tune_grid={"model__n_neighbors": [3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"]},
        ),
        ModelSpec(
            key="hist_gradient_boosting_clf",
            display_name="Hist Gradient Boosting",
            task_type="classification",
            description="Histogram-based boosted trees designed for speed on tabular datasets.",
            is_baseline=False,
            family="Boosting",
            speed="fast",
            factory=lambda seed: HistGradientBoostingClassifier(
                max_iter=150, learning_rate=0.08, random_state=seed
            ),
            tune_grid={
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__max_depth": [3, 5, 7, None],
                "model__l2_regularization": [0.0, 0.1, 1.0],
            },
        ),
    ]
    if HAS_LIGHTGBM:
        specs.append(
            ModelSpec(
                key="lightgbm_clf",
                display_name="LightGBM",
                task_type="classification",
                description="Fast leaf-wise gradient boosted trees with low memory footprint.",
                is_baseline=False,
                family="Boosting",
                speed="fast",
                factory=_lgbm_clf,
                tune_grid={
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__num_leaves": [15, 31, 63],
                    "model__n_estimators": [100, 160, 220],
                },
            )
        )
    if HAS_XGBOOST:
        specs.append(
            ModelSpec(
                key="xgboost_clf",
                display_name="XGBoost",
                task_type="classification",
                description="Regularized gradient boosted decision trees (CPU build).",
                is_baseline=False,
                family="Boosting",
                speed="medium",
                factory=lambda seed: LabelEncodedXGBClassifier(random_state=seed),
                tune_grid={
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__max_depth": [3, 4, 6],
                    "model__n_estimators": [100, 160, 220],
                },
            )
        )
    specs.extend(
        [
            ModelSpec(
                key="extra_trees_clf",
                display_name="Extra Trees",
                task_type="classification",
                description="Extremely randomized bagged trees; faster and often lower variance than Random Forest.",
                is_baseline=False,
                family="Tree / Ensemble",
                speed="medium",
                factory=lambda seed: ExtraTreesClassifier(
                    n_estimators=150, max_depth=18, random_state=seed, n_jobs=1
                ),
                tune_grid={
                    "model__n_estimators": [120, 200, 300],
                    "model__max_depth": [10, 16, None],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            ModelSpec(
                key="random_forest_clf",
                display_name="Random Forest",
                task_type="classification",
                description="Ensemble of bagged decision trees robust to mixed scales and nonlinearities.",
                is_baseline=False,
                family="Tree / Ensemble",
                speed="medium",
                factory=lambda seed: RandomForestClassifier(
                    n_estimators=150, max_depth=16, random_state=seed, n_jobs=1
                ),
                tune_grid={
                    "model__n_estimators": [120, 200, 300],
                    "model__max_depth": [8, 14, None],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            ModelSpec(
                key="adaboost_clf",
                display_name="AdaBoost",
                task_type="classification",
                description="Adaptive boosting that sequentially focuses on harder-to-classify examples.",
                is_baseline=False,
                family="Boosting",
                speed="medium",
                factory=lambda seed: AdaBoostClassifier(
                    n_estimators=100, learning_rate=0.5, random_state=seed
                ),
                tune_grid={"model__n_estimators": [60, 100, 160], "model__learning_rate": [0.1, 0.3, 0.6, 1.0]},
            ),
            ModelSpec(
                key="gradient_boosting_clf",
                display_name="Gradient Boosting",
                task_type="classification",
                description="Sequential boosted trees capturing feature interactions effectively.",
                is_baseline=False,
                family="Boosting",
                speed="medium",
                factory=lambda seed: GradientBoostingClassifier(
                    n_estimators=120, learning_rate=0.08, max_depth=3, random_state=seed
                ),
                tune_grid={
                    "model__n_estimators": [80, 120, 180],
                    "model__learning_rate": [0.04, 0.08, 0.12],
                    "model__max_depth": [2, 3, 4],
                },
            ),
            ModelSpec(
                key="svm_clf",
                display_name="SVM (RBF Kernel)",
                task_type="classification",
                description="Margin-based classifier with calibrated probabilities; best on small-to-medium datasets.",
                is_baseline=False,
                family="Kernel",
                speed="heavy",
                factory=lambda seed: CalibratedClassifierCV(
                    SVC(kernel="rbf", random_state=seed), method="sigmoid", cv=3, ensemble=False
                ),
                tune_grid={"model__estimator__C": [0.5, 1.0, 3.0, 10.0]},
            ),
            ModelSpec(
                key="mlp_clf",
                display_name="MLP Neural Network",
                task_type="classification",
                description="Feedforward neural network (64×32) with early stopping for nonlinear patterns.",
                is_baseline=False,
                family="Neural Net",
                speed="heavy",
                factory=lambda seed: MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    max_iter=300,
                    early_stopping=True,
                    random_state=seed,
                ),
                tune_grid={"model__alpha": [1e-4, 1e-3, 1e-2], "model__learning_rate_init": [1e-3, 3e-3]},
            ),
        ]
    )
    return specs


def _reg_registry() -> list[ModelSpec]:
    specs: list[ModelSpec] = [
        ModelSpec(
            key="dummy_regressor",
            display_name="Dummy Baseline (Mean)",
            task_type="regression",
            description="Reference floor that always predicts the training target mean.",
            is_baseline=True,
            family="Baseline",
            speed="fast",
            factory=lambda seed: DummyRegressor(strategy="mean"),
        ),
        ModelSpec(
            key="linear_regression",
            display_name="Linear Regression",
            task_type="regression",
            description="Ordinary least squares baseline assuming linear feature effects.",
            is_baseline=False,
            family="Linear",
            speed="fast",
            factory=lambda seed: LinearRegression(),
        ),
        ModelSpec(
            key="ridge",
            display_name="Ridge Regression",
            task_type="regression",
            description="L2-regularized linear regression; strong, stable numeric baseline.",
            is_baseline=False,
            family="Linear",
            speed="fast",
            factory=lambda seed: Ridge(alpha=1.0, random_state=seed),
            tune_grid={"model__alpha": [0.01, 0.1, 1.0, 5.0, 10.0, 50.0]},
        ),
        ModelSpec(
            key="lasso",
            display_name="Lasso Regression",
            task_type="regression",
            description="L1-regularized linear regression that encourages sparse feature weights.",
            is_baseline=False,
            family="Linear",
            speed="fast",
            factory=lambda seed: Lasso(alpha=1.0, max_iter=10000, random_state=seed),
            tune_grid={"model__alpha": [0.01, 0.1, 0.5, 1.0, 5.0]},
        ),
        ModelSpec(
            key="elastic_net",
            display_name="ElasticNet Regression",
            task_type="regression",
            description="Combined L1 + L2 regularization useful with correlated numeric features.",
            is_baseline=False,
            family="Linear",
            speed="fast",
            factory=lambda seed: ElasticNet(alpha=0.5, l1_ratio=0.5, max_iter=10000, random_state=seed),
            tune_grid={"model__alpha": [0.05, 0.2, 0.5, 1.0], "model__l1_ratio": [0.2, 0.5, 0.8]},
        ),
        ModelSpec(
            key="huber_reg",
            display_name="Huber Regressor",
            task_type="regression",
            description="Linear regressor robust to target outliers.",
            is_baseline=False,
            family="Linear",
            speed="fast",
            factory=lambda seed: HuberRegressor(max_iter=500),
            tune_grid={"model__alpha": [1e-4, 1e-3, 1e-2, 1e-1], "model__epsilon": [1.15, 1.35, 1.75]},
        ),
        ModelSpec(
            key="decision_tree_reg",
            display_name="Decision Tree Regressor",
            task_type="regression",
            description="Rule-based nonlinear regressor with bounded depth.",
            is_baseline=False,
            family="Tree / Ensemble",
            speed="fast",
            factory=lambda seed: DecisionTreeRegressor(max_depth=8, random_state=seed),
            tune_grid={"model__max_depth": [4, 6, 8, 12, None], "model__min_samples_leaf": [1, 2, 5, 10]},
        ),
        ModelSpec(
            key="knn_reg",
            display_name="KNN Regressor",
            task_type="regression",
            description="Distance-based regressor predicting local neighborhood averages.",
            is_baseline=False,
            family="Distance",
            speed="fast",
            factory=lambda seed: KNeighborsRegressor(n_neighbors=7),
            tune_grid={"model__n_neighbors": [3, 5, 7, 11, 15], "model__weights": ["uniform", "distance"]},
        ),
        ModelSpec(
            key="hist_gradient_boosting_reg",
            display_name="Hist Gradient Boosting Regressor",
            task_type="regression",
            description="Fast histogram-based boosted tree regressor.",
            is_baseline=False,
            family="Boosting",
            speed="fast",
            factory=lambda seed: HistGradientBoostingRegressor(
                max_iter=150, learning_rate=0.08, random_state=seed
            ),
            tune_grid={
                "model__learning_rate": [0.03, 0.06, 0.1],
                "model__max_depth": [3, 5, 7, None],
                "model__l2_regularization": [0.0, 0.1, 1.0],
            },
        ),
    ]
    if HAS_LIGHTGBM:
        specs.append(
            ModelSpec(
                key="lightgbm_reg",
                display_name="LightGBM Regressor",
                task_type="regression",
                description="Fast leaf-wise gradient boosted tree regressor with low memory footprint.",
                is_baseline=False,
                family="Boosting",
                speed="fast",
                factory=_lgbm_reg,
                tune_grid={
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__num_leaves": [15, 31, 63],
                    "model__n_estimators": [100, 160, 220],
                },
            )
        )
    if HAS_XGBOOST:
        specs.append(
            ModelSpec(
                key="xgboost_reg",
                display_name="XGBoost Regressor",
                task_type="regression",
                description="Regularized gradient boosted decision tree regressor (CPU build).",
                is_baseline=False,
                family="Boosting",
                speed="medium",
                factory=_xgb_reg,
                tune_grid={
                    "model__learning_rate": [0.03, 0.06, 0.1],
                    "model__max_depth": [3, 4, 6],
                    "model__n_estimators": [100, 160, 220],
                },
            )
        )
    specs.extend(
        [
            ModelSpec(
                key="extra_trees_reg",
                display_name="Extra Trees Regressor",
                task_type="regression",
                description="Randomized bagged tree regressor; lower variance and faster than Random Forest.",
                is_baseline=False,
                family="Tree / Ensemble",
                speed="medium",
                factory=lambda seed: ExtraTreesRegressor(
                    n_estimators=150, max_depth=18, random_state=seed, n_jobs=1
                ),
                tune_grid={
                    "model__n_estimators": [120, 200, 300],
                    "model__max_depth": [10, 16, None],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            ModelSpec(
                key="random_forest_reg",
                display_name="Random Forest Regressor",
                task_type="regression",
                description="Bagged tree ensemble effective across nonlinear tabular relationships.",
                is_baseline=False,
                family="Tree / Ensemble",
                speed="medium",
                factory=lambda seed: RandomForestRegressor(
                    n_estimators=150, max_depth=16, random_state=seed, n_jobs=1
                ),
                tune_grid={
                    "model__n_estimators": [120, 200, 300],
                    "model__max_depth": [8, 14, None],
                    "model__min_samples_leaf": [1, 2, 4],
                },
            ),
            ModelSpec(
                key="gradient_boosting_reg",
                display_name="Gradient Boosting Regressor",
                task_type="regression",
                description="Sequential boosted trees minimizing squared error.",
                is_baseline=False,
                family="Boosting",
                speed="medium",
                factory=lambda seed: GradientBoostingRegressor(
                    n_estimators=120, learning_rate=0.08, max_depth=3, random_state=seed
                ),
                tune_grid={
                    "model__n_estimators": [80, 120, 180],
                    "model__learning_rate": [0.04, 0.08, 0.12],
                    "model__max_depth": [2, 3, 4],
                },
            ),
            ModelSpec(
                key="svr_reg",
                display_name="SVR (RBF Kernel)",
                task_type="regression",
                description="Support Vector Regressor effective on small-to-medium smooth datasets.",
                is_baseline=False,
                family="Kernel",
                speed="heavy",
                factory=lambda seed: SVR(kernel="rbf", C=10.0),
                tune_grid={"model__C": [1.0, 10.0, 50.0], "model__epsilon": [0.05, 0.1, 0.2]},
            ),
            ModelSpec(
                key="mlp_reg",
                display_name="MLP Regressor",
                task_type="regression",
                description="Feedforward neural network (64×32) with early stopping for nonlinear regression.",
                is_baseline=False,
                family="Neural Net",
                speed="heavy",
                factory=lambda seed: MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    max_iter=300,
                    early_stopping=True,
                    random_state=seed,
                ),
                tune_grid={"model__alpha": [1e-4, 1e-3, 1e-2], "model__learning_rate_init": [1e-3, 3e-3]},
            ),
        ]
    )
    return specs


def list_models(task_type: str) -> list[ModelSpec]:
    if task_type == "classification":
        return _clf_registry()
    return _reg_registry()


def list_model_catalog(task_type: str | None = None) -> list[dict[str, object]]:
    tasks = [task_type] if task_type else ["classification", "regression"]
    items: list[dict[str, object]] = []
    present_keys: set[str] = set()
    for t in tasks:
        for spec in list_models(t):
            present_keys.add(spec.key)
            items.append(
                {
                    "key": spec.key,
                    "display_name": spec.display_name,
                    "task_type": spec.task_type,
                    "description": spec.description,
                    "is_baseline": spec.is_baseline,
                    "family": spec.family,
                    "speed": spec.speed,
                    "available": True,
                    "requires_package": None,
                }
            )
    for opt in OPTIONAL_PACKAGES:
        if opt.key in present_keys:
            continue
        if task_type and opt.task_type != task_type:
            continue
        items.append(
            {
                "key": opt.key,
                "display_name": opt.display_name,
                "task_type": opt.task_type,
                "description": opt.description,
                "is_baseline": False,
                "family": opt.family,
                "speed": opt.speed,
                "available": False,
                "requires_package": opt.package,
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
