import pandas as pd

from credit_default.synthetic import ID_COLUMN, TARGET, make_synthetic_loans


def test_shape_and_target_rate():
    df = make_synthetic_loans(n_rows=5000, seed=3, default_rate=0.05)
    assert len(df) == 5000
    assert df[ID_COLUMN].is_unique
    assert 0.035 < df[TARGET].mean() < 0.065


def test_reproducible_with_seed():
    pd.testing.assert_frame_equal(make_synthetic_loans(300, seed=5), make_synthetic_loans(300, seed=5))


def test_scoring_set_has_no_target():
    assert TARGET not in make_synthetic_loans(50, include_target=False)
