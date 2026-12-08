import numpy as np
import pandas as pd
import pytest

from credit_default.features import ColumnPruner, FeatureEngineer, OrdinalCategoryEncoder


@pytest.fixture
def engineer():
    return FeatureEngineer(
        combined_code_columns=("status",),
        application_date_column="start",
        maturity_date_column="end",
        amount_column="amount",
        relationship_columns=("active_months",),
        profit_column="profit",
        loss_column="loss",
    )


@pytest.fixture
def frame():
    return pd.DataFrame(
        {
            "status": ["A-B", "C", None],
            "start": ["2015-01-01", "2020-06-15", "2018-03-01"],
            "end": ["2025-01-01", None, "2019-03-01"],
            "amount": [36500.0, 10000.0, 3650.0],
            "active_months": [12, 5, np.nan],
            "profit": [100.0, 50.0, 0.0],
            "loss": [30.0, 0.0, 20.0],
        }
    )


def test_combined_codes_are_split(engineer, frame):
    out = engineer.fit_transform(frame)
    assert out["status_1"].tolist()[:2] == ["A", "C"]
    assert out["status_2"].iloc[0] == "B"
    assert out[["status_1", "status_2"]].iloc[1:].isna().sum().sum() == 3
    assert "status" not in out


def test_dates_become_years_and_duration(engineer, frame):
    out = engineer.fit_transform(frame)
    assert out["application_year"].tolist() == [2015, 2020, 2018]
    assert out["loan_duration_days"].iloc[0] == 3653
    assert np.isnan(out["loan_duration_days"].iloc[1])
    assert out["amount_per_day"].iloc[2] == pytest.approx(10.0)
    assert not {"start", "end"} & set(out.columns)


def test_features_only_depend_on_their_own_row(engineer, frame):
    """Scoring a subset must give the same features as scoring the full frame."""
    full = engineer.fit_transform(frame)
    subset = frame.iloc[[2, 0]].reset_index(drop=True)
    part = engineer.transform(subset)
    pd.testing.assert_frame_equal(part, full.iloc[[2, 0]].reset_index(drop=True))


def test_relationship_tier_and_net_profit(engineer, frame):
    out = engineer.fit_transform(frame)
    assert out["active_months_tier"].tolist() == [2, 1, 0]
    assert out["net_profit"].tolist() == [70.0, 50.0, -20.0]


def test_pruner_drops_constant_missing_and_duplicate_columns():
    X = pd.DataFrame(
        {
            "keep": [1, 2, 3, 4, 5],
            "constant": [7, 7, 7, 7, 7],
            "mostly_missing": [np.nan, np.nan, np.nan, 1.0, 2.0],
            "copy": [1, 2, 3, 4, 5],
            "code": ["a", "b", "a", "c", "b"],
            "relabelled_code": ["x", "y", "x", "z", "y"],
        }
    )
    pruner = ColumnPruner(max_missing_ratio=0.5).fit(X)
    assert pruner.dropped_columns_ == {
        "constant": "constant",
        "mostly_missing": "missing",
        "copy": "duplicate of keep",
        "relabelled_code": "duplicate of code",
    }
    assert list(pruner.transform(X).columns) == ["keep", "code"]


def test_encoder_codes_do_not_depend_on_the_data_being_scored():
    train = pd.DataFrame({"country": ["BE", "NL", "FR", "BE"], "x": [1.0, 2.0, 3.0, 4.0]})
    encoder = OrdinalCategoryEncoder().fit(train)
    reference = encoder.transform(train)

    # Different order and composition than the training data: codes must stay the same.
    scoring = pd.DataFrame({"country": ["FR", "BE", "DE", None], "x": [0.0, 0.0, 0.0, 0.0]})
    codes = encoder.transform(scoring)["country"].tolist()
    assert codes[0] == reference["country"].iloc[2]  # FR
    assert codes[1] == reference["country"].iloc[0]  # BE
    assert codes[2] == OrdinalCategoryEncoder.UNKNOWN  # unseen
    assert codes[3] == OrdinalCategoryEncoder.MISSING
    assert all(pd.api.types.is_float_dtype(dtype) for dtype in encoder.transform(scoring).dtypes)
