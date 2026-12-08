"""Preprocessing steps as scikit-learn transformers.

Every step is fitted on training data only and stored inside the model
pipeline, so cross-validation folds, the test set and new data to score are
all transformed in exactly the same way.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless, row-wise feature engineering.

    - splits combined applicant codes (``"A-B"``) into ``<col>_1`` and ``<col>_2``
    - turns the application and maturity dates into years, the loan duration in
      days and the applied amount per day of the loan
    - buckets account-activity months into a relationship tier
      (0 = no account, 1 = active part of the year, 2 = active all year)
    - combines profit and loss into one net profit column

    All values are computed from the rows that are passed in, never from
    another dataset.
    """

    def __init__(
        self,
        combined_code_columns: Sequence[str] = (),
        application_date_column: str | None = None,
        maturity_date_column: str | None = None,
        amount_column: str | None = None,
        relationship_columns: Sequence[str] = (),
        profit_column: str | None = None,
        loss_column: str | None = None,
        drop_columns: Sequence[str] = (),
    ):
        self.combined_code_columns = combined_code_columns
        self.application_date_column = application_date_column
        self.maturity_date_column = maturity_date_column
        self.amount_column = amount_column
        self.relationship_columns = relationship_columns
        self.profit_column = profit_column
        self.loss_column = loss_column
        self.drop_columns = drop_columns

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        to_drop = [c for c in self.drop_columns if c in X.columns]

        for col in self.combined_code_columns:
            parts = X[col].astype("string").str.split("-", n=1, expand=True)
            parts = parts.reindex(columns=[0, 1])
            X[f"{col}_1"] = parts[0].astype(object).where(parts[0].notna(), np.nan)
            X[f"{col}_2"] = parts[1].astype(object).where(parts[1].notna(), np.nan)
            to_drop.append(col)

        if self.application_date_column and self.maturity_date_column:
            start = pd.to_datetime(X[self.application_date_column], errors="coerce")
            end = pd.to_datetime(X[self.maturity_date_column], errors="coerce")
            X["application_year"] = start.dt.year.astype(float)
            X["maturity_year"] = end.dt.year.astype(float)
            duration = (end - start).dt.days.astype(float)
            X["loan_duration_days"] = duration.where(duration > 0)
            if self.amount_column:
                X["amount_per_day"] = X[self.amount_column] / X["loan_duration_days"]
            to_drop += [self.application_date_column, self.maturity_date_column]

        for col in self.relationship_columns:
            months = X[col].fillna(0)
            X[f"{col}_tier"] = np.select([months >= 12, months > 0], [2, 1], default=0)
            to_drop.append(col)

        if self.profit_column and self.loss_column:
            X["net_profit"] = X[self.profit_column] - X[self.loss_column]
            to_drop += [self.profit_column, self.loss_column]

        return X.drop(columns=to_drop)


class ColumnPruner(BaseEstimator, TransformerMixin):
    """Drops columns that carry no extra information, learned on the training data.

    - constant columns (at most one distinct non-missing value)
    - columns with a share of missing values above ``max_missing_ratio``
    - exact duplicates of an earlier column, also when the values are relabelled
      (e.g. a categorical code and its description)
    """

    def __init__(self, max_missing_ratio: float = 0.8, drop_constant: bool = True, drop_duplicates: bool = True):
        self.max_missing_ratio = max_missing_ratio
        self.drop_constant = drop_constant
        self.drop_duplicates = drop_duplicates

    def fit(self, X: pd.DataFrame, y=None):
        dropped: dict[str, str] = {}
        if self.drop_constant:
            for col in X.columns:
                if X[col].nunique(dropna=True) <= 1:
                    dropped[col] = "constant"
        missing = X.isna().mean()
        for col in missing[missing > self.max_missing_ratio].index:
            dropped.setdefault(col, "missing")
        if self.drop_duplicates:
            seen: dict[bytes, str] = {}
            for col in X.columns:
                if col in dropped:
                    continue
                key = pd.factorize(X[col], use_na_sentinel=True)[0].tobytes()
                if key in seen:
                    dropped[col] = f"duplicate of {seen[key]}"
                else:
                    seen[key] = col
        self.dropped_columns_ = dropped
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "dropped_columns_")
        return X.drop(columns=[c for c in self.dropped_columns_ if c in X.columns])


class OrdinalCategoryEncoder(BaseEstimator, TransformerMixin):
    """Maps every non-numeric column to integer codes learned on the training data.

    Missing values become -1 and categories that were not seen during training
    become -2, so the same category always gets the same code, whatever data
    is being transformed. The output is an all-float DataFrame.
    """

    MISSING = -1
    UNKNOWN = -2

    def fit(self, X: pd.DataFrame, y=None):
        self.categories_ = {
            col: sorted(X[col].dropna().astype(str).unique()) for col in X.columns if not is_numeric_dtype(X[col])
        }
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "categories_")
        X = X.copy()
        for col, categories in self.categories_.items():
            mapping = {value: code for code, value in enumerate(categories)}
            values = X[col].astype(object)
            codes = values.where(values.isna(), values.astype(str)).map(mapping)
            codes = codes.where(values.notna(), self.MISSING).fillna(self.UNKNOWN)
            X[col] = codes
        return X.astype(float)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_
