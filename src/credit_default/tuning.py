"""Hyperparameter search for the individual base models."""

from __future__ import annotations

from typing import Any

import pandas as pd
from scipy import stats
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from credit_default.models import build_model, build_pipeline


def parse_search_space(space: dict[str, Any]) -> dict[str, Any]:
    """Convert the YAML search space into scipy distributions / lists of values.

    Keys are prefixed with ``model__`` so they address the model step of the pipeline.
    """
    parsed = {}
    for name, spec in space.items():
        if isinstance(spec, list):
            dist = spec
        elif isinstance(spec, dict) and len(spec) == 1:
            kind, (low, high) = next(iter(spec.items()))
            if kind == "uniform":
                dist = stats.uniform(low, high - low)
            elif kind == "loguniform":
                dist = stats.loguniform(low, high)
            elif kind == "randint":
                dist = stats.randint(low, high)
            else:
                raise ValueError(f"Unknown distribution '{kind}' for '{name}'")
        else:
            raise ValueError(f"Cannot parse search space for '{name}': {spec!r}")
        parsed[f"model__{name}"] = dist
    return parsed


def tune_base_models(
    config: dict[str, Any], X: pd.DataFrame, y: pd.Series, verbose: int = 1
) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Tune every base model of the stack; returns the updated parameters and the best CV AUCs."""
    tuning = config["tuning"]
    random_state = config["split"]["random_state"]
    params = {name: dict(values or {}) for name, values in config["models"].items()}
    best_scores = {}

    for name in config["stacking"]["base_models"]:
        space = tuning["search_spaces"].get(name)
        if not space:
            continue
        pipeline = build_pipeline(config, build_model(name, params.get(name), random_state))
        search = RandomizedSearchCV(
            pipeline,
            param_distributions=parse_search_space(space),
            n_iter=tuning.get("n_iter", 25),
            scoring="roc_auc",
            cv=StratifiedKFold(n_splits=tuning.get("cv_folds", 5), shuffle=True, random_state=random_state),
            random_state=random_state,
            n_jobs=1,
            verbose=0,
        )
        search.fit(X, y)
        best = {
            key.removeprefix("model__"): value.item() if hasattr(value, "item") else value
            for key, value in search.best_params_.items()
        }
        params[name].update(best)
        best_scores[name] = float(search.best_score_)
        if verbose:
            shown = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in best.items())
            print(f"  {name:<14} best CV AUC {search.best_score_:.4f}  ({shown})")

    return params, best_scores
