from __future__ import annotations

import copy
from pathlib import Path

import pytest

from credit_default.config import load_config
from credit_default.synthetic import make_synthetic_loans

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def config():
    """Project config with small models so the tests run in seconds."""
    cfg = copy.deepcopy(load_config(ROOT / "configs" / "config.yaml"))
    cfg["models"]["xgboost"].update(n_estimators=40)
    cfg["models"]["lightgbm"].update(n_estimators=40)
    cfg["models"]["catboost"].update(iterations=40)
    cfg["stacking"]["cv_folds"] = 3
    return cfg


@pytest.fixture(scope="session")
def loans():
    return make_synthetic_loans(n_rows=1500, seed=1)


@pytest.fixture(scope="session")
def xy(loans, config):
    X = loans.drop(columns=[config["data"]["target"], config["data"]["id_column"]])
    y = loans[config["data"]["target"]]
    return X, y
