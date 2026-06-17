"""
train.py — Neural surrogate model for fast effective index prediction.

Architecture
------------
3-layer MLP:  [3 inputs] → [128] → [64] → [32] → [1 output]
Inputs  : (width_nm, height_nm, wavelength_nm)  — StandardScaler normalised
Output  : effective index n_eff

Training pipeline
-----------------
1. Generate N samples via the real EIM solver (solver.waveguide.effective_index)
2. Filter out unguided geometries (n_eff == n_clad)
3. Normalise inputs (zero mean, unit variance)  — scaler saved alongside model
4. 70 / 15 / 15  train / val / test split
5. Train with early stopping on val loss
6. Report test MAE and Max Error
7. Save model + scaler to config/model/

Usage
-----
    python -m ml.train --samples 10000 --epochs 500 --output config/model
    python -m ml.train --help
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from solver.waveguide import effective_index

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class NeffMLP(nn.Module):
    """Small MLP surrogate for n_eff prediction."""

    def __init__(self, hidden: tuple[int, ...] = (128, 64, 32)):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = 3
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.LayerNorm(h), nn.GELU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def generate_dataset(
    n_samples: int,
    n_core: float = 3.47,
    n_clad: float = 1.44,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Sample the parameter space uniformly and compute n_eff via EIM.

    Returns
    -------
    X : float32 array, shape (M, 3)  — width, height, wavelength
    y : float32 array, shape (M,)    — effective index
    (M ≤ n_samples; unguided samples are dropped)
    """
    rng = np.random.default_rng(seed)
    width_nm  = rng.uniform(200,  1200, n_samples)
    height_nm = rng.uniform(100,  600,  n_samples)
    wl_nm     = rng.uniform(1200, 1700, n_samples)

    X_list, y_list = [], []
    skipped = 0

    for w, h, wl in zip(width_nm, height_nm, wl_nm):
        neff = effective_index(w, h, wl, n_core, n_clad)
        if neff <= n_clad + 1e-6:   # unguided — skip
            skipped += 1
            continue
        X_list.append([w, h, wl])
        y_list.append(neff)

    if skipped > 0:
        logger.info("Skipped %d unguided geometries (%.1f %%)",
                    skipped, 100 * skipped / n_samples)

    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


# ---------------------------------------------------------------------------
# Normalisation (saved as JSON so the app can reload without sklearn)
# ---------------------------------------------------------------------------

class StandardScalerNumpy:
    """Minimal StandardScaler backed by numpy — no sklearn dependency."""

    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerNumpy":
        self.mean_ = X.mean(axis=0)
        self.std_  = X.std(axis=0) + 1e-8
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def save(self, path: Path) -> None:
        data = {"mean": self.mean_.tolist(), "std": self.std_.tolist()}
        path.write_text(json.dumps(data, indent=2))

    @classmethod
    def load(cls, path: Path) -> "StandardScalerNumpy":
        data = json.loads(path.read_text())
        sc = cls()
        sc.mean_ = np.array(data["mean"], dtype=np.float32)
        sc.std_  = np.array(data["std"],  dtype=np.float32)
        return sc


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train(
    n_samples: int = 8000,
    epochs: int = 500,
    batch_size: int = 256,
    lr: float = 1e-3,
    patience: int = 30,
    output_dir: str = "config/model",
    seed: int = 42,
) -> dict:
    """
    Full training pipeline. Returns a metrics dict.
    """
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── 1. Data ──────────────────────────────────────────────────────────────
    logger.info("Generating %d training samples via EIM solver…", n_samples)
    t0 = time.time()
    X_raw, y_raw = generate_dataset(n_samples, seed=seed)
    logger.info("Generated %d guided samples in %.1f s", len(y_raw), time.time() - t0)

    # ── 2. Normalise ──────────────────────────────────────────────────────────
    scaler = StandardScalerNumpy()
    X_norm = scaler.fit_transform(X_raw)

    # ── 3. Split ──────────────────────────────────────────────────────────────
    n = len(X_norm)
    idx = np.random.default_rng(seed).permutation(n)
    n_train = int(0.70 * n)
    n_val   = int(0.15 * n)

    def _split(arr):
        return arr[idx[:n_train]], arr[idx[n_train:n_train+n_val]], arr[idx[n_train+n_val:]]

    X_tr, X_va, X_te = _split(X_norm)
    y_tr, y_va, y_te = _split(y_raw)

    def _tensors(X, y):
        return (
            torch.tensor(X, dtype=torch.float32).to(device),
            torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(device),
        )

    Xt_tr, yt_tr = _tensors(X_tr, y_tr)
    Xt_va, yt_va = _tensors(X_va, y_va)
    Xt_te, yt_te = _tensors(X_te, y_te)

    loader = DataLoader(TensorDataset(Xt_tr, yt_tr), batch_size=batch_size, shuffle=True)

    # ── 4. Model ──────────────────────────────────────────────────────────────
    model = NeffMLP().to(device)
    opt   = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5)
    loss_fn = nn.MSELoss()

    best_val_loss  = float("inf")
    patience_count = 0
    train_losses, val_losses = [], []

    # ── 5. Training loop ──────────────────────────────────────────────────────
    logger.info("Training for up to %d epochs (patience=%d)…", epochs, patience)
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for Xb, yb in loader:
            pred = model(Xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            epoch_loss += loss.item() * len(Xb)
        epoch_loss /= len(Xt_tr)

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xt_va), yt_va).item()

        sched.step(val_loss)
        train_losses.append(epoch_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            patience_count = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_count += 1

        if epoch % 50 == 0:
            logger.info("Epoch %4d | train=%.6f | val=%.6f | lr=%.2e",
                        epoch, epoch_loss, val_loss,
                        opt.param_groups[0]["lr"])

        if patience_count >= patience:
            logger.info("Early stopping at epoch %d.", epoch)
            break

    # ── 6. Evaluate on test set ───────────────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        y_pred = model(Xt_te).cpu().numpy().flatten()
    y_true = yt_te.cpu().numpy().flatten()

    mae      = float(np.mean(np.abs(y_pred - y_true)))
    max_err  = float(np.max(np.abs(y_pred - y_true)))
    rmse     = float(np.sqrt(np.mean((y_pred - y_true)**2)))

    logger.info("Test MAE=%.6f  RMSE=%.6f  MaxErr=%.6f", mae, rmse, max_err)

    # ── 7. Save ───────────────────────────────────────────────────────────────
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_path  = out / "neff_model.pt"
    scaler_path = out / "scaler.json"
    meta_path   = out / "meta.json"

    torch.save(model.state_dict(), model_path)
    scaler.save(scaler_path)

    meta = {
        "n_samples_guided": int(len(X_raw)),
        "n_train": int(len(X_tr)),
        "n_val":   int(len(X_va)),
        "n_test":  int(len(X_te)),
        "test_mae":  mae,
        "test_rmse": rmse,
        "test_max_err": max_err,
        "epochs_run": epoch,
        "hidden_layers": [128, 64, 32],
        "train_losses": train_losses,
        "val_losses":   val_losses,
    }
    meta_path.write_text(json.dumps(meta, indent=2))

    logger.info("Saved model → %s", model_path)
    logger.info("Saved scaler → %s", scaler_path)
    logger.info("Saved meta → %s", meta_path)

    return meta


# ---------------------------------------------------------------------------
# Inference helper (used by the app)
# ---------------------------------------------------------------------------

def load_model(model_dir: str = "config/model") -> tuple[NeffMLP, StandardScalerNumpy] | None:
    """Load saved model + scaler. Returns None if files not found."""
    p = Path(model_dir)
    mp = p / "neff_model.pt"
    sp = p / "scaler.json"
    if not mp.exists() or not sp.exists():
        return None
    model = NeffMLP()
    model.load_state_dict(torch.load(mp, map_location="cpu"))
    model.eval()
    scaler = StandardScalerNumpy.load(sp)
    return model, scaler


def predict(
    width_nm: float,
    height_nm: float,
    wavelength_nm: float,
    model_dir: str = "config/model",
) -> float | None:
    """
    Fast ML prediction of n_eff. Returns None if model not trained yet.
    """
    result = load_model(model_dir)
    if result is None:
        return None
    model, scaler = result
    X = np.array([[width_nm, height_nm, wavelength_nm]], dtype=np.float32)
    X_norm = scaler.transform(X)
    with torch.no_grad():
        return float(model(torch.tensor(X_norm)).item())


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PhotonForge surrogate model.")
    parser.add_argument("--samples", type=int,  default=8000,        help="Number of EIM samples")
    parser.add_argument("--epochs",  type=int,  default=500,         help="Max training epochs")
    parser.add_argument("--batch",   type=int,  default=256,         help="Batch size")
    parser.add_argument("--lr",      type=float,default=1e-3,        help="Learning rate")
    parser.add_argument("--patience",type=int,  default=30,          help="Early stopping patience")
    parser.add_argument("--output",  type=str,  default="config/model", help="Output directory")
    args = parser.parse_args()

    train(
        n_samples=args.samples,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        patience=args.patience,
        output_dir=args.output,
    )
