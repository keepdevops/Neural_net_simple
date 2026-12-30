"""
Pytest coverage for:
1. train.py saving via StockNet.save_weights into a timestamped model_* dir
   that predict.py (StockPredictor) can load.
2. Dropping NaN rows from rolling indicators before normalize / train / predict.
3. ReLU activation train + predict round-trip.
4. New scaler_min/range filenames and legacy scaler_mean/std loading.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from stock_net import (
    SCALER_MIN_FILE,
    SCALER_RANGE_FILE,
    LEGACY_SCALER_MIN_FILE,
    LEGACY_SCALER_RANGE_FILE,
    StockNet,
    add_technical_indicators,
    calculate_metrics,
    drop_incomplete_feature_rows,
    load_feature_scaler_csvs,
    save_feature_scaler_csvs,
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
    model = StockNet(input_size=len(DEFAULT_X), hidden_size=4, activation="sigmoid")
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
    with np.load(model_dir / "stock_model.npz", allow_pickle=True) as data:
        assert str(data["activation"]) == "sigmoid" or data["activation"].item() == "sigmoid"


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
        activation="sigmoid",
    )

    assert os.path.basename(run_dir).startswith("model_")
    assert os.path.exists(os.path.join(run_dir, "stock_model.npz"))
    assert os.path.exists(os.path.join(run_dir, "feature_info.json"))
    assert os.path.exists(os.path.join(run_dir, SCALER_MIN_FILE))
    assert os.path.exists(os.path.join(run_dir, SCALER_RANGE_FILE))
    assert not os.path.exists(os.path.join(run_dir, LEGACY_SCALER_MIN_FILE))

    with open(os.path.join(run_dir, "feature_info.json")) as f:
        info = json.load(f)
    assert info["x_features"] == DEFAULT_X
    assert info["y_feature"] == DEFAULT_Y
    assert info["activation"] == "sigmoid"

    # StockNet exposes save_weights, not save (the old train.py bug)
    assert hasattr(StockNet, "save_weights")
    assert not hasattr(StockNet, "save")

    predictor = StockPredictor(run_dir)
    assert predictor.activation == "sigmoid"
    df = drop_incomplete_feature_rows(add_technical_indicators(pd.read_csv(csv_path)), DEFAULT_X)
    preds = predictor.predict(df[DEFAULT_X].values.astype(float))
    assert len(preds) == len(df)
    assert np.isfinite(preds).all()


def test_relu_train_and_predict(tmp_path):
    csv_path = tmp_path / "ohlcv.csv"
    _make_ohlcv(100, seed=7).to_csv(csv_path, index=False)

    run_dir = train_model(
        str(csv_path),
        str(tmp_path / "models"),
        DEFAULT_X,
        DEFAULT_Y,
        hidden_size=4,
        learning_rate=0.01,
        batch_size=16,
        activation="relu",
    )

    with open(os.path.join(run_dir, "feature_info.json")) as f:
        info = json.load(f)
    assert info["activation"] == "relu"

    with np.load(os.path.join(run_dir, "stock_model.npz"), allow_pickle=True) as data:
        act = data["activation"]
        assert str(act.item() if hasattr(act, "item") else act) == "relu"

    predictor = StockPredictor(run_dir)
    assert predictor.activation == "relu"
    df = drop_incomplete_feature_rows(add_technical_indicators(pd.read_csv(csv_path)), DEFAULT_X)
    preds = predictor.predict(df[DEFAULT_X].values.astype(float))
    assert len(preds) == len(df)
    assert np.isfinite(preds).all()


def test_relu_forward_uses_relu_not_sigmoid():
    """Sanity: with known weights, ReLU and sigmoid diverge on negative pre-activations."""
    np.random.seed(0)
    model_s = StockNet(input_size=3, hidden_size=2, activation="sigmoid")
    model_r = StockNet(input_size=3, hidden_size=2, activation="relu")
    model_r.W1 = model_s.W1.copy()
    model_r.b1 = model_s.b1.copy()
    model_r.W2 = model_s.W2.copy()
    model_r.b2 = model_s.b2.copy()

    X = np.array([[-2.0, -1.0, 0.5], [1.0, -3.0, -0.5]])
    out_s = model_s.forward(X)
    out_r = model_r.forward(X)
    assert not np.allclose(out_s, out_r)
    assert np.all(out_r >= 0)  # ReLU outputs non-negative


def test_scaler_filenames_new_and_legacy_load(tmp_path):
    X_min = np.array([1.0, 2.0, 3.0])
    X_range = np.array([4.0, 5.0, 6.0])

    new_dir = tmp_path / "new"
    new_dir.mkdir()
    save_feature_scaler_csvs(str(new_dir), X_min, X_range)
    assert (new_dir / SCALER_MIN_FILE).exists()
    loaded_min, loaded_range = load_feature_scaler_csvs(str(new_dir))
    np.testing.assert_allclose(loaded_min, X_min)
    np.testing.assert_allclose(loaded_range, X_range)

    legacy_dir = tmp_path / "legacy"
    legacy_dir.mkdir()
    np.savetxt(legacy_dir / LEGACY_SCALER_MIN_FILE, X_min, delimiter=",")
    np.savetxt(legacy_dir / LEGACY_SCALER_RANGE_FILE, X_range, delimiter=",")
    loaded_min2, loaded_range2 = load_feature_scaler_csvs(str(legacy_dir))
    np.testing.assert_allclose(loaded_min2, X_min)
    np.testing.assert_allclose(loaded_range2, X_range)

    # Predictor loads legacy-only scaler CSVs when NPZ lacks norms
    model = StockNet(input_size=3, hidden_size=2, activation="sigmoid")
    model.X_min = None
    model.X_max = None
    model.Y_min = 0.0
    model.Y_max = 1.0
    model.has_target_norm = True
    # Force CSV fallback: save weights without valid norms by writing NPZ manually
    np.savez(
        legacy_dir / "stock_model.npz",
        W1=model.W1,
        b1=model.b1,
        W2=model.W2,
        b2=model.b2,
        input_size=3,
        hidden_size=2,
        activation="sigmoid",
    )
    np.savetxt(legacy_dir / "target_min.csv", np.array([0.0]), delimiter=",")
    np.savetxt(legacy_dir / "target_max.csv", np.array([1.0]), delimiter=",")
    with open(legacy_dir / "feature_info.json", "w") as f:
        json.dump({"x_features": ["a", "b", "c"], "y_feature": "y", "activation": "sigmoid"}, f)

    predictor = StockPredictor(str(legacy_dir))
    np.testing.assert_allclose(predictor.X_min, X_min)
    np.testing.assert_allclose(predictor.X_max, X_min + X_range)


def test_invalid_activation_raises():
    with pytest.raises(ValueError):
        StockNet(input_size=2, hidden_size=2, activation="tanh")
