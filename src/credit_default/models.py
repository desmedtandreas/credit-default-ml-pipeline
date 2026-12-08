"""Model definitions and the full preprocessing + model pipeline."""

from __future__ import annotations

from typing import Any

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from credit_default.features import ColumnPruner, FeatureEngineer, OrdinalCategoryEncoder

MODEL_CLASSES = {
    "xgboost": XGBClassifier,
    "lightgbm": LGBMClassifier,
    "catboost": CatBoostClassifier,
    "random_forest": RandomForestClassifier,
}

_SEED_PARAMETER = {
    "xgboost": "random_state",
    "lightgbm": "random_state",
    "catboost": "random_seed",
    "random_forest": "random_state",
}


def build_model(name: str, params: dict[str, Any] | None = None, random_state: int = 42) -> ClassifierMixin:
    """Instantiate one base model by name with the given parameters."""
    if name not in MODEL_CLASSES:
        raise ValueError(f"Unknown model '{name}', choose from {sorted(MODEL_CLASSES)}")
    params = dict(params or {})
    params.setdefault(_SEED_PARAMETER[name], random_state)
    return MODEL_CLASSES[name](**params)


def build_stacking(
    model_params: dict[str, dict[str, Any]],
    base_models: list[str],
    cv_folds: int = 5,
    random_state: int = 42,
) -> StackingClassifier:
    """Stack the base models with a logistic regression on their out-of-fold probabilities."""
    estimators = [(name, build_model(name, model_params.get(name), random_state)) for name in base_models]
    return StackingClassifier(
        estimators=estimators,
        final_estimator=LogisticRegression(max_iter=1000),
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state),
        stack_method="predict_proba",
        n_jobs=1,
    )


def build_pipeline(config: dict[str, Any], estimator: ClassifierMixin) -> Pipeline:
    """Preprocessing steps from the config followed by ``estimator``."""
    features = config["features"]
    pruning = config.get("pruning", {})
    return Pipeline(
        steps=[
            (
                "features",
                FeatureEngineer(
                    combined_code_columns=tuple(features.get("combined_code_columns", ())),
                    application_date_column=features.get("application_date_column"),
                    maturity_date_column=features.get("maturity_date_column"),
                    amount_column=features.get("amount_column"),
                    relationship_columns=tuple(features.get("relationship_columns", ())),
                    profit_column=features.get("profit_column"),
                    loss_column=features.get("loss_column"),
                    drop_columns=tuple(features.get("drop_columns", ())),
                ),
            ),
            ("prune", ColumnPruner(**pruning)),
            ("encode", OrdinalCategoryEncoder()),
            ("model", estimator),
        ]
    )


def build_stacking_pipeline(config: dict[str, Any], model_params: dict[str, dict] | None = None) -> Pipeline:
    """The final model: preprocessing + stacked ensemble, as configured."""
    stacking = config["stacking"]
    estimator = build_stacking(
        model_params or config["models"],
        base_models=stacking["base_models"],
        cv_folds=stacking.get("cv_folds", 5),
        random_state=config["split"]["random_state"],
    )
    return build_pipeline(config, estimator)
