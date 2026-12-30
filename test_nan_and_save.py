"""
Pytest coverage for:
1. train.py saving via StockNet.save_weights into a timestamped model_* dir
   that predict.py (StockPredictor) can load.
2. Dropping NaN rows from rolling indicators before normalize / train / predict.
"""

import json
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from stock_net import (
    StockNet,
    add_technical_indicators,
    calculate_metrics,
    drop_incomplete_feature_rows,
    train_test_split_manual,
)
from train import train_model
from predict import StockPredictor, drop_incomplete_feature_rows as predict_drop


DEFAULT_X = ["open", "high", "low", "close", "vol", "ma_10", "rsi", "price_change", "volatility_10"]
DEFAULT_Y = "close"


def _make_ohlcv(n=80, seed=42):
    rng = np.random.default_rng(seed)
    close = 100 + np.cumsum(rng.normal(0, 1, n))
    close = np.maximum(close, 1.0)
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.005, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.005, n)))
    vol = rng.integers(1_000_000, 5_000_000, n)
    return pd.DataFrame(
        {
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "vol": vol,
        }
    )


def test_drop_incomplete_feature_rows_removes_leading_nans():
    df = add_technical_indicators(_make_ohlcv(60))
    cols = DEFAULT_X + [DEFAULT_Y]
    assert df[cols].isna().any().any()

    cleaned = drop_incomplete_feature_rows(df, cols)
    assert not cleaned[cols].isna().any().any()
    assert len(cleaned) < len(df)
    assert len(cleaned) > 0

    # Same helper behavior in predict.py
    cleaned2 = predict_drop(df, cols)
    assert len(cleaned2) == len(cleaned)


def test_default_features_train_produces_finite_metrics(tmp_path):
    """Simulate stock_net.py default-feature path: indicators -> drop -> normalize -> metrics."""
    df = add_technical_indicators(_make_ohlcv(100))
    cols = DEFAULT_X + [DEFAULT_Y]
    df = drop_incomplete_feature_rows(df, cols)

    X = df[DEFAULT_X].values.astype(float)
    Y = df[DEFAULT_Y].values.reshape(-1, 1).astype(float)

    X_min, X_max = X.min(axis=0), X.max(axis=0)
    Y_min, Y_max = float(Y.min()), float(Y.max())
    Xn = (X - X_min) / (X_max - X_min + 1e-8)
    Yn = (Y - Y_min) / (Y_max - Y_min + 1e-8)

    assert np.isfinite(Xn).all()
    assert np.isfinite(Yn).all()

    X_train, X_test, Y_train, Y_test = train_test_split_manual(Xn, Yn, test_size=0.2, random_state=0)
    model = StockNet(input_size=len(DEFAULT_X), hidden_size=4)
    model.X_min, model.X_max = X_min, X_max
    model.Y_min, model.Y_max = Y_min, Y_max
    model.has_target_norm = True

    train_losses, val_losses = model.train(
        X_train,
        Y_train,
        X_val=X_test,
        y_val=Y_test,
        epochs=30,
        learning_rate=0.01,
        batch_size=16,
        save_history=False,
    )
    assert train_losses
    assert np.isfinite(train_losses[-1])
    assert np.isfinite(val_losses[-1])

    preds = model.forward(X_test) * (Y_max - Y_min) + Y_min
    y_true = Y_test * (Y_max - Y_min) + Y_min
    metrics = calculate_metrics(y_true, preds)
    for key in ("mse", "rmse", "mae", "r2", "mape"):
        assert np.isfinite(metrics[key]), f"{key} is not finite: {metrics[key]}"

    # Histogram of errors must not raise (the previous plot crash path)
    errors = preds.flatten() - y_true.flatten()
    assert np.isfinite(errors).all()
    _counts, _bins = np.histogram(errors, bins=10)

    model_dir = tmp_path / "model_test"
    model_dir.mkdir()
    model.save_weights(str(model_dir), prefix="stock_model")
    assert (model_dir / "stock_model.npz").exists()


def test_train_py_save_weights_loads_in_predict(tmp_path):
    csv_path = tmp_path / "ohlcv.csv"
    _make_ohlcv(90).to_csv(csv_path, index=False)

    parent = tmp_path / "models"
    run_dir = train_model(
        str(csv_path),
        str(parent),
        DEFAULT_X,
        DEFAULT_Y,
        hidden_size=4,
        learning_rate=0.01,
        batch_size=16,
    )

    assert os.path.basename(run_dir).startswith("model_")
    assert os.path.exists(os.path.join(run_dir, "stock_model.npz"))
    assert os.path.exists(os.path.join(run_dir, "feature_info.json"))
    assert os.path.exists(os.path.join(run_dir, "scaler_mean.csv"))

    with open(os.path.join(run_dir, "feature_info.json")) as f:
        info = json.load(f)
    assert info["x_features"] == DEFAULT_X
    assert info["y_feature"] == DEFAULT_Y

    # StockNet exposes save_weights, not save (the old train.py bug)
    assert hasattr(StockNet, "save_weights")
    assert not hasattr(StockNet, "save")

    predictor = StockPredictor(run_dir)
    df = drop_incomplete_feature_rows(add_technical_indicators(pd.read_csv(csv_path)), DEFAULT_X)
    preds = predictor.predict(df[DEFAULT_X].values.astype(float))
    assert len(preds) == len(df)
    assert np.isfinite(preds).all()
