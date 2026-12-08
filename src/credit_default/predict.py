"""Score new loans with a trained model.

Usage:
    python -m credit_default.predict --input data/scoring.csv --output artifacts/predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from credit_default.config import DEFAULT_CONFIG, load_config
from credit_default.data import load_dataset


def predict(model_path: Path, input_path: Path, target: str | None, id_column: str | None) -> pd.DataFrame:
    pipeline = joblib.load(model_path)
    X, _, ids = load_dataset(input_path, target, id_column)
    probabilities = pipeline.predict_proba(X)[:, 1]
    result = pd.DataFrame({"default_probability": probabilities})
    if ids is not None:
        result.insert(0, id_column, ids.to_numpy())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", type=Path, help="trained model (default: <output dir>/model.joblib)")
    parser.add_argument("--input", type=Path, help="CSV to score (default: scoring path from the config)")
    parser.add_argument("--output", type=Path, help="where to write the predictions")
    args = parser.parse_args()

    config = load_config(args.config)
    output_dir = Path(config["output"]["dir"])
    model_path = args.model or output_dir / "model.joblib"
    input_path = args.input or Path(config["data"]["scoring_path"])
    output_path = args.output or output_dir / "predictions.csv"

    result = predict(model_path, input_path, config["data"]["target"], config["data"]["id_column"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"Scored {len(result):,} rows -> {output_path}")


if __name__ == "__main__":
    main()
