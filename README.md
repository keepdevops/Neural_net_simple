# Neural_net_simple

NumPy two-layer neural net for OHLCV stock CSV training, prediction, and matplotlib/Tkinter visualization.

## What it does

This repository is a small, self-contained **Python** toolkit for experimenting with stock-price prediction from CSV data. There is no package install step and no `requirements.txt`; scripts are run from the repo root.

Core pieces:

| Script | Role |
| --- | --- |
| `stock_net.py` | `StockNet` model (input → hidden → output, **sigmoid** activations, **Adam** updates, mini-batches, early stopping). CLI trains from a CSV, writes a timestamped `model_YYYYMMDD_HHMMSS/` directory. |
| `predict.py` | Loads `stock_model.npz` (+ scaler CSVs) and writes a predictions CSV and actual-vs-predicted plots. |
| `stock_gui.py` | Tkinter GUI that shells out to `stock_net.py` / `predict.py` / viewers for training, prediction, and plots. |
| `create_sample_stock_data.py` | Writes synthetic `sample_stock_data.csv` and `enhanced_stock_data.csv` for local trials. |
| `data_converter.py` | Detects/converts CSVs toward OHLCV columns (`open`, `high`, `low`, `close`, `vol`). |
| `view_results.py` / `view_results_cli.py` | Inspect a trained model directory (loss, features, predictions, summary). |
| `gradient_descent_3d.py` | 3D loss-surface / weight-path visualization from a model’s training artifacts (`--save_png` for non-interactive runs). |
| `path_utils.py` / `script_launcher.py` | Path resolution helpers used by the GUI and CLI viewers. |

Supporting / experimental files (not required for the main CLI flow): `*_backup.py`, many `test_*.py` scripts, `enhanced_display_panel.py`, `enhanced_model_analysis.py`, `view_results_enhanced.py`, `STOCK_GUI_USER_MANUAL.py`, `QUICK_REFERENCE_CARD.py`, `debug_help_display.py`, `simple_training_test.py`, and `train.py` (alternate CLI that also writes a timestamped `model_*` directory via `save_weights`).

A successful `stock_net.py` run typically creates a directory containing at least:

- `stock_model.npz` — weights and sizes  
- `feature_info.json` — selected X/Y feature names  
- `scaler_mean.csv` / `scaler_std.csv` — feature min and range used for scaling (names are historical; values are min / max−min)  
- `target_min.csv` / `target_max.csv`  
- `training_data.csv`, `training_losses.csv`  
- `weights_history/` — periodic weight snapshots  
- `plots/` — loss and prediction figures  

## How it fits in Cofiswarm

[Part of Cofiswarm](https://keepdevops.github.io/cofiswarm-desktop/)

Author: **Bret Kuhne, Coficube LLC**.

Unlike the Cofiswarm Go modules (self-supporting pieces of the larger Go application), this repo is a **standalone Python educational/demo ML + GUI project**. It is not imported by the Cofiswarm Desktop swarm runtime; it lives under the same keepdevops / Coficube author orbit as related tooling.

## Requirements

- Python 3.8+ (verified with Python 3.12)
- Third-party packages used by the working scripts: `numpy`, `pandas`, `matplotlib`, `Pillow`
- System Tk for the GUI: `python3-tk` (Debian/Ubuntu) or equivalent; a display is required for `stock_gui.py`
- No TensorFlow, PyTorch, scikit-learn, or Plotly imports in the runnable core (older help text that mentions them is outdated)

## Install / build

There is nothing to compile. From a clone of this repository:

```bash
# Debian/Ubuntu GUI support (skip if you only use the CLI)
sudo apt-get update
sudo apt-get install -y python3-tk python3-pil.imagetk

pip3 install numpy pandas matplotlib pillow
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
  --batch_size 32
```

Creates `model_<timestamp>/`. Epochs are fixed at 1000 in code; early stopping (patience 20) often finishes sooner. Default `--x_features` include rolling indicators; incomplete leading rows are dropped before normalization.

Default-feature train (no `--x_features` override):

```bash
python3 stock_net.py --data_file sample_stock_data.csv
```

Alternate trainer (`train.py`) writes the same timestamped `model_*` layout:

```bash
python3 train.py \
  --data_file sample_stock_data.csv \
  --x_features open,high,low,close,vol,ma_10,rsi,price_change,volatility_10 \
  --y_feature close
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

If `--x_features` / `--y_feature` are omitted, `predict.py` uses `feature_info.json` from the model directory when present.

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

Needs a working display and Tk. The GUI launches `stock_net.py` and related scripts via subprocess.

### 7. Helpers

```bash
python3 script_launcher.py   # self-test of script path resolution
python3 STOCK_GUI_USER_MANUAL.py   # prints an in-repo user manual (some install tips are outdated)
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

**`predict.py`**: positional `input_file`; `--model_dir` (default `models`); `--x_features` / `--y_feature`; `--output_dir` / `--output_file`.

**`gradient_descent_3d.py`**: `--model_dir`, surface/view knobs (`--w1_range`, `--w2_range`, `--n_points`, `--color`, …), `--save_png`, optional `--config` JSON.

Expected CSV columns for the happy path: at least `open`, `high`, `low`, `close`, `vol` (volume column name is `vol`). Optional `date` / `timestamp` for plotting.

## Status / limitations

Honest notes from reading and running the code:

- **`relu` / `relu_derivative` are defined but unused**; the forward pass always uses sigmoid. Class docstrings that mention ReLU or momentum are stale—the optimizer is Adam.
- **Sample data generator** can explode to unrealistically large prices (geometric random walk); fine for plumbing tests, not for evaluating forecast quality.
- **Normalization naming is misleading**: `scaler_mean.csv` / `scaler_std.csv` store feature min and (max−min), not mean/std. `predict.py` may fall back from NPZ norms to those CSVs.
- **No `requirements.txt` / packaging**; dependencies must be installed manually.
- **GUI help text** still mentions Plotly / scikit-learn; the implementation uses matplotlib and does not import those packages.
- Large number of **backup and ad-hoc test scripts** in the repo root; treat them as development leftovers unless you need a specific experiment.
- This is a teaching / demo network, not a production trading system.

## Tests

```bash
python3 -m pytest test_nan_and_save.py -q
```

## License

Apache License 2.0. See [LICENSE](LICENSE).

Copyright 2026 Bret Kuhne, Coficube LLC.
