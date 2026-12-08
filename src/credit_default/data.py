"""Reading datasets and separating features, target and identifiers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_dataset(
    path: str | Path, target: str | None, id_column: str | None
) -> tuple[pd.DataFrame, pd.Series | None, pd.Series | None]:
    """Return ``(X, y, ids)``. ``y`` is ``None`` when the file has no target column."""
    df = pd.read_csv(path)
    ids = df.pop(id_column) if id_column and id_column in df.columns else None
    y = df.pop(target).astype(int) if target and target in df.columns else None
    return df, y, ids
