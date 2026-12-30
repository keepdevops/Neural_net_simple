"""
Training script for Stock Price Prediction Neural Network

Usage:
    python train.py --data_file <path_to_csv> [--model_dir <parent_dir>] --x_features <features> --y_feature <target>

Saves a timestamped model_* directory (same layout as stock_net.py) that predict.py can load.
"""

import os
import sys
import argparse
import json
from datetime import datetime

import numpy as np
import pandas as pd

# Add the project directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from stock_net import (
    StockNet,
    VALID_ACTIVATIONS,
    add_technical_indicators,
    drop_incomplete_feature_rows,
    save_feature_scaler_csvs,
)


def train_model(
    data_file,
    model_dir,
    x_features,
    y_feature,
    hidden_size=4,
    learning_rate=0.001,
    batch_size=32,
    activation="sigmoid",
):
    """
    Train a neural network model for stock price prediction.

    Args:
        data_file (str): Path to the input CSV data file
        model_dir (str): Parent directory for the timestamped model_* folder (None = cwd)
        x_features (list): List of input feature names
        y_feature (str): Name of the target feature
        hidden_size (int): Size of the hidden layer
        learning_rate (float): Learning rate for weight updates
        batch_size (int): Size of mini-batches for training
        activation (str): 'sigmoid' (default) or 'relu'

    Returns:
        str: Path to the created timestamped model directory
    """
    activation = (activation or "sigmoid").lower().strip()
    if activation not in VALID_ACTIVATIONS:
        raise ValueError(f"activation must be one of {VALID_ACTIVATIONS}, got {activation!r}")

    print(f"\nTraining parameters:")
    print(f"Data File: {data_file}")
    print(f"Model parent Dir: {model_dir}")
    print(f"X Features: {x_features}")
    print(f"Y Feature: {y_feature}")
    print(f"Hidden Size: {hidden_size}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Batch Size: {batch_size}")
    print(f"Activation: {activation}")

    if not os.path.exists(data_file):
        raise ValueError(f"Data file not found: {data_file}")

    # Timestamped model_* directory, matching stock_net.py
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if model_dir:
        os.makedirs(model_dir, exist_ok=True)
        run_dir = os.path.join(model_dir, f"model_{timestamp}")
    else:
        run_dir = f"model_{timestamp}"
    os.makedirs(run_dir, exist_ok=True)
    plots_dir = os.path.join(run_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    print(f"Created model directory: {run_dir}")

    print("\nLoading data...")
    df = pd.read_csv(data_file)

    print("Adding technical indicators...")
    df = add_technical_indicators(df)

    required_features = list(x_features) + [y_feature]
    missing = [c for c in required_features if c not in df.columns]
    if missing:
        raise ValueError(f"Features not found in data after indicator computation: {missing}")

    print("Dropping incomplete feature rows...")
    df = drop_incomplete_feature_rows(df, required_features)

    X = df[x_features].values.astype(float)
    y = df[y_feature].values.reshape(-1, 1).astype(float)

    # Min-max normalization (same convention as stock_net.py)
    X_min = np.min(X, axis=0)
    X_max = np.max(X, axis=0)
    y_min = float(np.min(y))
    y_max = float(np.max(y))

    X_norm = (X - X_min) / (X_max - X_min + 1e-8)
    y_norm = (y - y_min) / (y_max - y_min + 1e-8)

    save_feature_scaler_csvs(run_dir, X_min, X_max - X_min)
    np.savetxt(os.path.join(run_dir, "target_min.csv"), np.array([y_min]).reshape(1, -1), delimiter=",")
    np.savetxt(os.path.join(run_dir, "target_max.csv"), np.array([y_max]).reshape(1, -1), delimiter=",")

    feature_info = {
        "x_features": x_features,
        "y_feature": y_feature,
        "input_size": len(x_features),
        "activation": activation,
    }
    with open(os.path.join(run_dir, "feature_info.json"), "w") as f:
        json.dump(feature_info, f, indent=4)

    input_size = len(x_features)
    net = StockNet(input_size, hidden_size, 1, activation=activation)
    net.X_min = X_min
    net.X_max = X_max
    net.Y_min = y_min
    net.Y_max = y_max
    net.has_target_norm = True

    print(f"\nTraining model with parameters:")
    print(f"Hidden Size: {hidden_size}")
    print(f"Learning Rate: {learning_rate}")
    print(f"Batch Size: {batch_size}")
    print(f"Input Features: {x_features}")
    print(f"Target Feature: {y_feature}")
    print(f"Data File: {data_file}")
    print(f"Model Directory: {run_dir}")

    train_losses, val_losses = net.train(
        X_norm,
        y_norm,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=1000,
        save_history=True,
        history_interval=10,
    )

    if os.path.exists("weights_history"):
        import shutil

        weights_history_dir = os.path.join(run_dir, "weights_history")
        if os.path.exists(weights_history_dir):
            shutil.rmtree(weights_history_dir)
        shutil.move("weights_history", weights_history_dir)
        print(f"Weight history saved to: {weights_history_dir}")

    np.savetxt(
        os.path.join(run_dir, "training_losses.csv"),
        np.column_stack((train_losses, val_losses)),
        delimiter=",",
    )

    net.save_weights(run_dir, prefix="stock_model")

    print(f"\nModel training completed successfully!")
    print(f"Model saved to: {run_dir}")
    if train_losses:
        print(f"Final training MSE: {train_losses[-1]:.6f}")
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a stock price prediction model")
    parser.add_argument("--data_file", type=str, required=True, help="Path to input CSV data file")
    parser.add_argument(
        "--model_dir",
        type=str,
        default=None,
        help="Parent directory for timestamped model_* folder (default: current directory)",
    )
    parser.add_argument("--x_features", type=str, required=True, help="Comma-separated list of input features")
    parser.add_argument("--y_feature", type=str, required=True, help="Target feature name")
    parser.add_argument("--hidden_size", type=int, default=4, help="Size of hidden layer")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument(
        "--activation",
        type=str,
        default="sigmoid",
        choices=list(VALID_ACTIVATIONS),
        help="Activation for hidden and output layers (default: sigmoid)",
    )

    args = parser.parse_args()

    print(f"\nReceived arguments:")
    print(f"Data File: {args.data_file}")
    print(f"Model Dir: {args.model_dir}")
    print(f"X Features: {args.x_features}")
    print(f"Y Feature: {args.y_feature}")
    print(f"Hidden Size: {args.hidden_size}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Activation: {args.activation}")

    x_features = [f.strip() for f in args.x_features.split(",") if f.strip()]
    if not x_features:
        raise ValueError("No input features specified")

    train_model(
        args.data_file,
        args.model_dir,
        x_features,
        args.y_feature,
        args.hidden_size,
        args.learning_rate,
        args.batch_size,
        args.activation,
    )
