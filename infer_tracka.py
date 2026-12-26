"""Frozen Track A predictive scores for pre-assignment Maven features."""
import argparse
import json
from pathlib import Path

import numpy as np
import xgboost as xgb


def encode(rows, spec):
    features = []
    for row in rows:
        values = []
        for key, levels, default in zip(
            spec["categorical"], spec["levels"], spec["defaults"], strict=True
        ):
            value = row.get(key)
            if value is None:
                value = default
            values.extend(float(value == label) for label in levels)
        for key, median, mean, scale in zip(
            spec["numeric"], spec["medians"], spec["means"], spec["scales"], strict=True
        ):
            value = row.get(key)
            values.append(((median if value is None else float(value)) - mean) / scale)
        features.append(values)
    matrix = np.asarray(features, dtype=np.float32)
    if not len(matrix) or not np.isfinite(matrix).all():
        raise ValueError("Expected nonempty rows with finite values")
    return matrix


def score(root, rows):
    spec = json.loads((root / "preprocessing.json").read_text(encoding="utf-8"))
    matrix = encode(rows, spec)

    def predict(name, x):
        model = xgb.Booster()
        model.load_model(root / (name + ".ubj"))
        model.set_param({"device": "cpu", "nthread": 1})
        return model.predict(xgb.DMatrix(x))

    probabilities = predict("classifier", matrix).clip(1e-6, 1 - 1e-6)
    fixed = np.interp(probabilities, *spec["isotonic"])
    timing = predict("time", matrix)[:, 1:3]
    slope, bias = spec["platt"]
    forecasts = []
    for t in (1, 2):
        design = np.column_stack([matrix, np.full(len(rows), t)])
        raw = predict("win", design).astype(float).clip(1e-6, 1 - 1e-6)
        conditional = 1 / (1 + np.exp(-(slope * np.log(raw / (1 - raw)) + bias)))
        amount = np.maximum(0, np.expm1(predict("value", design)))
        forecasts.append(conditional * amount)
    value = (timing * np.column_stack(forecasts) * np.exp(-0.005 * np.array([15, 45]))).sum(1)
    return [
        {"probability_60d": float(p), "ap_ev": float(v)}
        for p, v in zip(fixed, value, strict=True)
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--rows", type=Path, help="JSON array of pre-assignment feature objects")
    args = parser.parse_args()
    rows = json.loads(args.rows.read_bytes()) if args.rows else [{}]
    print(json.dumps(score(args.weights, rows), allow_nan=False))
