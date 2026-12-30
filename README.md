# Neural_net_simple

NumPy two-layer neural net for OHLCV stock CSV training, prediction, and matplotlib/Tkinter visualization.

## What it does

This repository is a small, self-contained **Python** toolkit for experimenting with stock-price prediction from CSV data. Install dependencies from `requirements.txt`, then run scripts from the repo root.

Core pieces:

| Script | Role |
| --- | --- |
| `stock_net.py` | `StockNet` model (input → hidden → output, **sigmoid** default or **relu**, **Adam** updates, mini-batches, early stopping). CLI trains from a CSV, writes a timestamped `model_YYYYMMDD_HHMMSS/` directory. |
| `predict.py` | Loads `stock_model.npz` (+ scaler CSVs) and writes a predictions CSV and actual-vs-predicted plots. Activation is read from the saved model. |
| `stock_gui.py` | Tkinter GUI that shells out to `stock_net.py` / `predict.py` / viewers for training, prediction, and plots. |
| `create_sample_stock_data.py` | Writes synthetic `sample_stock_data.csv` and `enhanced_stock_data.csv` for local trials. |
| `data_converter.py` | Detects/converts CSVs toward OHLCV columns (`open`, `high`, `low`, `close`, `vol`). |
| `view_results.py` / `view_results_cli.py` | Inspect a trained model directory (loss, features, predictions, summary). |
| `gradient_descent_3d.py` | 3D loss-surface / weight-path visualization from a model’s training artifacts (`--save_png` for non-interactive runs). |
| `path_utils.py` / `script_launcher.py` | Path resolution helpers used by the GUI and CLI viewers. |

Supporting / experimental files (not required for the main CLI flow): `*_backup.py`, many `test_*.py` scripts, `enhanced_display_panel.py`, `enhanced_model_analysis.py`, `view_results_enhanced.py`, `STOCK_GUI_USER_MANUAL.py`, `QUICK_REFERENCE_CARD.py`, `debug_help_display.py`, `simple_training_test.py`, and `train.py` (alternate CLI that also writes a timestamped `model_*` directory via `save_weights`).

A successful `stock_net.py` run typically creates a directory containing at least:

- `stock_model.npz` — weights, sizes, norms, and activation  
- `feature_info.json` — selected X/Y feature names and activation  
- `scaler_min.csv` / `scaler_range.csv` — feature min and (max−min) for min-max scaling  
- `target_min.csv` / `target_max.csv`  
- `training_data.csv`, `training_losses.csv`  
- `weights_history/` — periodic weight snapshots  
- `plots/` — loss and prediction figures  

Older `model_*` directories may still use legacy `scaler_mean.csv` / `scaler_std.csv` names (same min / range contents). Loaders accept both.

## How it fits in Cofiswarm

[Part of Cofiswarm](https://keepdevops.github.io/cofiswarm-desktop/)

Author: **Bret Kuhne, Coficube LLC**.

Unlike the Cofiswarm Go modules (self-supporting pieces of the larger Go application), this repo is a **standalone Python educational/demo ML + GUI project**. It is not imported by the Cofiswarm Desktop swarm runtime; it lives under the same keepdevops / Coficube author orbit as related tooling.

## Requirements

- Python 3.8+ (verified with Python 3.12)
- Third-party packages: see `requirements.txt` (`numpy`, `pandas`, `matplotlib`, `Pillow`)
- System Tk for the GUI: `python3-tk` (Debian/Ubuntu) or equivalent; a display is required for `stock_gui.py`
- No TensorFlow, PyTorch, scikit-learn, or Plotly imports in the runnable core

## Install / build

There is nothing to compile. From a clone of this repository:

```bash
# Debian/Ubuntu GUI support (skip if you only use the CLI)
sudo apt-get update
sudo apt-get install -y python3-tk python3-pil.imagetk

pip3 install -r requirements.txt
```

Optional for headless plot saving:

```bash
export MPLBACKEND=Agg
```

## Usage

Commands below were run successfully from the repository root (except where noted under limitations).

### 1. Create sample CSV data

```bash
python3 create_sample_stock_data.py
```

Produces `sample_stock_data.csv` (OHLCV) and `enhanced_stock_data.csv`.

### 2. Train with `stock_net.py`

```bash
python3 stock_net.py --help

python3 stock_net.py \
  --data_file sample_stock_data.csv \
  --x_features open,high,low,vol \
  --y_feature close \
  --hidden_size 4 \
  --learning_rate 0.001 \
  --batch_size 32 \
  --activation sigmoid
```

Creates `model_<timestamp>/`. Epochs are fixed at 1000 in code; early stopping (patience 20) often finishes sooner. Default `--x_features` include rolling indicators; incomplete leading rows are dropped before normalization.

Default-feature train (no `--x_features` override):

```bash
python3 stock_net.py --data_file sample_stock_data.csv
```

ReLU activation:

```bash
python3 stock_net.py --data_file sample_stock_data.csv --activation relu
```

Alternate trainer (`train.py`) writes the same timestamped `model_*` layout:

```bash
python3 train.py \
  --data_file sample_stock_data.csv \
  --x_features open,high,low,close,vol,ma_10,rsi,price_change,volatility_10 \
  --y_feature close \
  --activation sigmoid
```

### 3. Predict

```bash
python3 predict.py --help

python3 predict.py sample_stock_data.csv \
  --model_dir model_<timestamp> \
  --x_features open,high,low,close,vol,ma_10,rsi,price_change,volatility_10 \
  --y_feature close \
  --output_dir ./pred_out
```

If `--x_features` / `--y_feature` are omitted, `predict.py` uses `feature_info.json` from the model directory when present. Activation is loaded from the model (NPZ / `feature_info.json`); older models without that field default to sigmoid.

### 4. Inspect results / 3D path

```bash
python3 view_results_cli.py --list-models
python3 view_results_cli.py model_<timestamp> --plot-type summary

python3 view_results.py model_<timestamp> --plot-type loss --save-plots

python3 gradient_descent_3d.py --model_dir model_<timestamp> --save_png --n_points 10
```

### 5. Data converter

```bash
python3 data_converter.py --help
python3 data_converter.py sample_stock_data.csv -o /tmp/converted_ohlcv.csv
```

### 6. GUI

```bash
python3 stock_gui.py
# optional: python3 stock_gui.py --test_mode
```

Needs a working display and Tk. The GUI launches `stock_net.py` and related scripts via subprocess. Training Parameters include an Activation control (sigmoid / relu).

### 7. Helpers

```bash
python3 script_launcher.py   # self-test of script path resolution
python3 STOCK_GUI_USER_MANUAL.py   # prints the in-repo user manual
```

## Configuration

There is no central config file for training. Behavior is controlled by CLI flags and (for the 3D visualizer) an optional JSON via `--config`.

**`stock_net.py`**

| Flag | Default | Meaning |
| --- | --- | --- |
| `--data_file` | (required) | Input CSV path |
| `--x_features` | `open,high,low,close,vol,ma_10,rsi,price_change,volatility_10` | Comma-separated inputs (indicators are added at train time) |
| `--y_feature` | `close` | Target column |
| `--hidden_size` | `4` | Hidden layer width |
| `--learning_rate` | `0.0001` | Adam step size |
| `--batch_size` | `32` | Mini-batch size |
| `--activation` | `sigmoid` | `sigmoid` or `relu` for both layers |

**`predict.py`**: positional `input_file`; `--model_dir` (default `models`); `--x_features` / `--y_feature`; `--output_dir` / `--output_file`.

**`gradient_descent_3d.py`**: `--model_dir`, surface/view knobs (`--w1_range`, `--w2_range`, `--n_points`, `--color`, …), `--save_png`, optional `--config` JSON.

Expected CSV columns for the happy path: at least `open`, `high`, `low`, `close`, `vol` (volume column name is `vol`). Optional `date` / `timestamp` for plotting.

## Status / limitations

Honest notes from reading and running the code:

- **Sample data generator** can explode to unrealistically large prices (geometric random walk); fine for plumbing tests, not for evaluating forecast quality.
- Large number of **backup and ad-hoc test scripts** in the repo root; treat them as development leftovers unless you need a specific experiment.
- Output-layer backprop still omits the activation derivative (same simplification as before); the hidden layer uses the matching sigmoid or ReLU derivative.
- This is a teaching / demo network, not a production trading system.

## Tests

```bash
python3 -m pytest test_nan_and_save.py -q
```

### Verification metrics (generated OHLCV, 200 rows, default features)

Trained with `--learning_rate 0.001 --hidden_size 4 --batch_size 32` on bounded synthetic OHLCV:

| Activation | Split | MSE | RMSE | MAE | R² | MAPE |
| --- | --- | --- | --- | --- | --- | --- |
| sigmoid | Train | 0.256 | 0.506 | 0.395 | 0.989 | 0.41% |
| sigmoid | Test | 0.463 | 0.681 | 0.530 | 0.983 | 0.55% |
| relu | Train | 0.032 | 0.179 | 0.140 | 0.999 | 0.14% |
| relu | Test | 0.031 | 0.175 | 0.147 | 0.999 | 0.15% |

`predict.py` on the full cleaned series (191 rows after dropping indicator NaNs): sigmoid MSE 0.297 / R² 0.988; relu MSE 0.032 / R² 0.999.

## License

Apache License 2.0. See [LICENSE](LICENSE).

Copyright 2026 Bret Kuhne, Coficube LLC.
