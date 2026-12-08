import numpy as np
import pytest
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from credit_default.models import build_model, build_pipeline, build_stacking_pipeline
from credit_default.synthetic import make_synthetic_loans
from credit_default.tuning import parse_search_space


@pytest.fixture(scope="module")
def fitted(xy, config):
    X, y = xy
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    pipeline = build_stacking_pipeline(config).fit(X_train, y_train)
    return pipeline, X_test, y_test


def test_stacking_pipeline_learns_signal(fitted):
    pipeline, X_test, y_test = fitted
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    assert ((probabilities >= 0) & (probabilities <= 1)).all()
    assert roc_auc_score(y_test, probabilities) > 0.7


def test_scoring_data_without_target(fitted, config):
    pipeline, _, _ = fitted
    scoring = make_synthetic_loans(n_rows=200, seed=99, include_target=False)
    probabilities = pipeline.predict_proba(scoring.drop(columns=config["data"]["id_column"]))[:, 1]
    assert probabilities.shape == (200,)
    assert not np.isnan(probabilities).any()


def test_predictions_do_not_depend_on_the_batch(fitted):
    """A loan gets the same score whether it is scored alone or with others."""
    pipeline, X_test, _ = fitted
    batch = pipeline.predict_proba(X_test)[:, 1]
    single = [pipeline.predict_proba(X_test.iloc[[i]])[0, 1] for i in range(5)]
    reversed_batch = pipeline.predict_proba(X_test.iloc[::-1])[::-1, 1]
    np.testing.assert_allclose(single, batch[:5])
    np.testing.assert_allclose(reversed_batch, batch)


@pytest.mark.parametrize("name", ["xgboost", "lightgbm", "catboost", "random_forest"])
def test_every_base_model_fits_in_the_pipeline(xy, config, name):
    X, y = xy
    params = dict(config["models"][name])
    params.update(
        {
            "xgboost": {"n_estimators": 10},
            "lightgbm": {"n_estimators": 10},
            "catboost": {"iterations": 10},
            "random_forest": {"n_estimators": 10},
        }[name]
    )
    pipeline = build_pipeline(config, build_model(name, params)).fit(X, y)
    assert pipeline.predict_proba(X.head(10)).shape == (10, 2)


def test_unknown_model_name():
    with pytest.raises(ValueError):
        build_model("svm")


def test_search_space_parsing():
    space = parse_search_space(
        {
            "depth": {"randint": [2, 5]},
            "rate": {"loguniform": [0.01, 0.1]},
            "sub": {"uniform": [0.5, 1.0]},
            "leaves": [7, 15],
        }
    )
    assert set(space) == {"model__depth", "model__rate", "model__sub", "model__leaves"}
    assert space["model__leaves"] == [7, 15]
    assert isinstance(space["model__depth"], stats._distn_infrastructure.rv_frozen)
    samples = space["model__sub"].rvs(size=1000, random_state=0)
    assert samples.min() >= 0.5 and samples.max() <= 1.0
