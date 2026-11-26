"""PyTorch Multi-Scale 1D-ResNet + BiGRU Sequence Model for Solar Britain (GPU).

Processes full 48-step days with +/- 8 half-hour (4h) context padding -> [B, 64, C_in]
and predicts capacity factor for the center 48 half-hours with exact capacity-weighted L1 loss.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from v2_features import build_sequence_tensor

PAD = 8  # +/- 4 hours context around each 48-step day
DAY_STEPS = 48


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class ResConvBlock1D(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size, padding=padding, dilation=dilation),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class SolarSeqNet(nn.Module):
    def __init__(self, c_in: int, hidden: int = 192, dropout: float = 0.12):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(c_in, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.conv1 = ResConvBlock1D(hidden, kernel_size=3, dilation=1, dropout=dropout)
        self.conv2 = ResConvBlock1D(hidden, kernel_size=5, dilation=1, dropout=dropout)
        self.conv3 = ResConvBlock1D(hidden, kernel_size=3, dilation=2, dropout=dropout)
        self.conv4 = ResConvBlock1D(hidden, kernel_size=3, dilation=4, dropout=dropout)
        self.gru = nn.GRU(
            input_size=hidden,
            hidden_size=hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.gru_proj = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 64, C_in]
        h = self.in_proj(x)
        hc = h.transpose(1, 2)  # [B, H, 64]
        hc = self.conv1(hc)
        hc = self.conv2(hc)
        hc = self.conv3(hc)
        hc = self.conv4(hc)
        hc = hc.transpose(1, 2)  # [B, 64, H]
        g, _ = self.gru(hc)
        h = hc + self.gru_proj(g)
        out = self.head(h[:, PAD : PAD + DAY_STEPS, :]).squeeze(-1)  # [B, 48]
        return torch.sigmoid(out)


def make_day_windows(X_seq: np.ndarray, n_days: int) -> np.ndarray:
    """Slice [N, C] into [n_days, 64, C] with edge-clamped +/- PAD padding."""
    N, C = X_seq.shape
    assert N == n_days * DAY_STEPS
    padded = np.concatenate(
        [np.repeat(X_seq[:1], PAD, axis=0), X_seq, np.repeat(X_seq[-1:], PAD, axis=0)],
        axis=0,
    )
    windows = np.empty((n_days, DAY_STEPS + 2 * PAD, C), dtype=np.float32)
    for d in range(n_days):
        s = d * DAY_STEPS
        windows[d] = padded[s : s + DAY_STEPS + 2 * PAD]
    return windows


def weighted_daytime_l1(pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    w = weight * mask
    return (torch.abs(pred - target) * w).sum() / (w.sum() + 1e-8)


def train_one_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    m_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    w_va: np.ndarray,
    m_va: np.ndarray,
    X_eval_list: list[np.ndarray],
    seed: int,
    epochs: int = 55,
    batch_size: int = 64,
    lr: float = 1.5e-3,
    device: str = "cuda",
) -> tuple[np.ndarray, list[np.ndarray]]:
    set_seed(seed)
    c_in = X_tr.shape[-1]
    model = SolarSeqNet(c_in=c_in, hidden=192, dropout=0.12).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.02)

    ds_tr = TensorDataset(
        torch.from_numpy(X_tr),
        torch.from_numpy(y_tr),
        torch.from_numpy(w_tr),
        torch.from_numpy(m_tr),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    X_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    w_va_t = torch.from_numpy(w_va).to(device)
    m_va_t = torch.from_numpy(m_va).to(device)

    best_loss = float("inf")
    best_state = None

    for ep in range(epochs):
        model.train()
        for xb, yb, wb, mb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            wb = wb.to(device)
            mb = mb.to(device)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = weighted_daytime_l1(pred, yb, wb, mb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(X_va_t)
            va_loss = float(weighted_daytime_l1(va_pred, y_va_t, w_va_t, m_va_t).item())
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_out = model(X_va_t).cpu().numpy()
        eval_outs = []
        for Xe in X_eval_list:
            preds = []
            for i in range(0, len(Xe), 128):
                xb = torch.from_numpy(Xe[i : i + 128]).to(device)
                preds.append(model(xb).cpu().numpy())
            eval_outs.append(np.concatenate(preds, axis=0))
    return va_out, eval_outs


def run_validation(
    train_path: str = "data/train.csv",
    outdir: str = "run/v2_val",
    seeds: tuple[int, ...] = (42, 1024),
    epochs: int = 55,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running SolarSeqNet validation on {device}, seeds={seeds}, epochs={epochs}", flush=True)
    raw = pd.read_csv(train_path)
    raw["dt"] = pd.to_datetime(raw["datetime_utc"], utc=True)
    raw = raw.sort_values("dt").reset_index(drop=True)

    X_seq, dark = build_sequence_tensor(raw)
    n_days = len(raw) // DAY_STEPS
    windows = make_day_windows(X_seq, n_days)

    y_cf = (raw["generation_mw"] / raw["installed_capacity_mwp"]).to_numpy(dtype=np.float32).reshape(n_days, DAY_STEPS)
    cap = raw["installed_capacity_mwp"].to_numpy(dtype=np.float32).reshape(n_days, DAY_STEPS)
    y_mw = raw["generation_mw"].to_numpy(dtype=np.float64)
    day_mask = (~dark).astype(np.float32).reshape(n_days, DAY_STEPS)
    day_dates = raw["dt"].iloc[::DAY_STEPS].reset_index(drop=True)

    out_root = Path(outdir)
    results = []
    for start in ("2023-07-01", "2024-07-01"):
        t0 = time.monotonic()
        cutoff = pd.Timestamp(start, tz="UTC")
        tag = cutoff.strftime("%Y%m")
        fold_dir = out_root / tag
        fold_dir.mkdir(parents=True, exist_ok=True)

        tr_d = np.where((day_dates < cutoff).to_numpy())[0]
        ho_d = np.where(((day_dates >= cutoff) & (day_dates < cutoff + pd.DateOffset(years=1))).to_numpy())[0]
        ho_row_mask = ((raw["dt"] >= cutoff) & (raw["dt"] < cutoff + pd.DateOffset(years=1))).to_numpy()
        tr_row_mask = (raw["dt"] < cutoff).to_numpy()

        # Append clamped capacity channel (clamped at training max so NN uses recent regime without linear extrapolation!)
        cap_tr_max = float(cap[tr_d].max())
        cap_tr_ch = np.minimum(cap[tr_d], cap_tr_max)
        cap_ho_ch = np.minimum(cap[ho_d], cap_tr_max)
        # Pad cap channel to 64 steps per day (constant within day)
        cap_tr_pad = np.repeat(cap_tr_ch[:, :1], DAY_STEPS + 2 * PAD, axis=1)[..., None]
        cap_ho_pad = np.repeat(cap_ho_ch[:, :1], DAY_STEPS + 2 * PAD, axis=1)[..., None]
        W_tr_raw = np.concatenate([windows[tr_d], cap_tr_pad], axis=-1)
        W_ho_raw = np.concatenate([windows[ho_d], cap_ho_pad], axis=-1)

        # Standardize features strictly on training days
        mean = W_tr_raw.mean(axis=(0, 1), keepdims=True)
        std = W_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
        W_tr_all = (W_tr_raw - mean) / std
        W_ho = (W_ho_raw - mean) / std

        # 5-fold blocked by 14-day blocks (identical fold scheme to GBDT!)
        block_id = tr_d // 14
        fold_id = block_id % 5

        oof_cf = np.zeros((len(tr_d), DAY_STEPS), dtype=np.float64)
        ho_cf = np.zeros((len(ho_d), DAY_STEPS), dtype=np.float64)

        for seed in seeds:
            oof_s = np.zeros_like(oof_cf)
            ho_s = np.zeros_like(ho_cf)
            for f in range(5):
                f_tr = np.where(fold_id != f)[0]
                f_va = np.where(fold_id == f)[0]
                va_pred, [ho_pred] = train_one_fold(
                    W_tr_all[f_tr], y_cf[tr_d[f_tr]], cap[tr_d[f_tr]], day_mask[tr_d[f_tr]],
                    W_tr_all[f_va], y_cf[tr_d[f_va]], cap[tr_d[f_va]], day_mask[tr_d[f_va]],
                    [W_ho], seed=seed + f * 17, epochs=epochs, device=device,
                )
                oof_s[f_va] = va_pred
                ho_s += ho_pred / 5.0
            oof_cf += oof_s / len(seeds)
            ho_cf += ho_s / len(seeds)

        oof_cf_flat = oof_cf.ravel()
        ho_cf_flat = ho_cf.ravel()
        cap_tr_flat = raw.loc[tr_row_mask, "installed_capacity_mwp"].to_numpy()
        cap_ho_flat = raw.loc[ho_row_mask, "installed_capacity_mwp"].to_numpy()
        dark_tr = dark[tr_row_mask]
        dark_ho = dark[ho_row_mask]

        oof_mw = np.where(dark_tr, 0.0, np.clip(oof_cf_flat, 0.0, 1.0) * cap_tr_flat)
        ho_mw = np.where(dark_ho, 0.0, np.clip(ho_cf_flat, 0.0, 1.0) * cap_ho_flat)

        oof_mae = float(np.mean(np.abs(oof_mw - y_mw[tr_row_mask])))
        ho_mae = float(np.mean(np.abs(ho_mw - y_mw[ho_row_mask])))
        ho_bias = float(np.mean(ho_mw - y_mw[ho_row_mask]))
        dt_s = time.monotonic() - t0

        np.savez_compressed(fold_dir / "pred_seq_nn_clamped.npz", oof_cf=oof_cf_flat, hold_cf=ho_cf_flat)
        rec = dict(model="seq_nn_clamped", tag=tag, oof_mae=oof_mae, hold_mae=ho_mae, hold_bias=ho_bias, seconds=dt_s)
        results.append(rec)
        print(f"[seq_nn_clamped] {tag} | OOF MAE: {oof_mae:7.3f} | Hold MAE: {ho_mae:7.3f} (bias {ho_bias:+6.2f}) | {dt_s:5.1f}s", flush=True)

    mean_mae = float(np.mean([r["hold_mae"] for r in results]))
    print(f"[seq_nn_clamped] Equal-year Mean Holdout MAE: {mean_mae:.3f} MW", flush=True)
    (out_root / "metrics_seq_nn_clamped.json").write_text(json.dumps(results, indent=2))
    return results


def run_test(
    train_path: str = "data/train.csv",
    test_path: str = "data/test.csv",
    outdir: str = "run/v2_test",
    seeds: tuple[int, ...] = (42, 1024, 2025),
    epochs: int = 55,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running SolarSeqNet full train -> test on {device}, seeds={seeds}", flush=True)
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train["dt"] = pd.to_datetime(train["datetime_utc"], utc=True)
    test["dt"] = pd.to_datetime(test["datetime_utc"], utc=True)
    train = train.sort_values("dt").reset_index(drop=True)
    ordered = test.sort_values("dt").reset_index(drop=True)

    # Concatenate train + ordered test for seamless boundary features
    both = pd.concat([train.drop(columns=["generation_mw"]), ordered], ignore_index=True)
    X_seq_all, dark_all = build_sequence_tensor(both)
    n_tr_days = len(train) // DAY_STEPS
    n_te_days = len(ordered) // DAY_STEPS
    all_windows = make_day_windows(X_seq_all, n_tr_days + n_te_days)

    cap_tr_d = train["installed_capacity_mwp"].to_numpy(dtype=np.float32).reshape(n_tr_days, DAY_STEPS)
    cap_te_d = ordered["installed_capacity_mwp"].to_numpy(dtype=np.float32).reshape(n_te_days, DAY_STEPS)
    cap_tr_max = float(cap_tr_d.max())
    cap_tr_pad = np.repeat(np.minimum(cap_tr_d[:, :1], cap_tr_max), DAY_STEPS + 2 * PAD, axis=1)[..., None]
    cap_te_pad = np.repeat(np.minimum(cap_te_d[:, :1], cap_tr_max), DAY_STEPS + 2 * PAD, axis=1)[..., None]

    W_tr_raw = np.concatenate([all_windows[:n_tr_days], cap_tr_pad], axis=-1)
    W_te_raw = np.concatenate([all_windows[n_tr_days:], cap_te_pad], axis=-1)
    mean = W_tr_raw.mean(axis=(0, 1), keepdims=True)
    std = W_tr_raw.std(axis=(0, 1), keepdims=True) + 1e-6
    W_tr = (W_tr_raw - mean) / std
    W_te = (W_te_raw - mean) / std

    y_cf = (train["generation_mw"] / train["installed_capacity_mwp"]).to_numpy(dtype=np.float32).reshape(n_tr_days, DAY_STEPS)
    cap = train["installed_capacity_mwp"].to_numpy(dtype=np.float32).reshape(n_tr_days, DAY_STEPS)
    day_mask = (~dark_all[: len(train)]).astype(np.float32).reshape(n_tr_days, DAY_STEPS)

    block_id = np.arange(n_tr_days) // 14
    fold_id = block_id % 5

    oof_cf = np.zeros((n_tr_days, DAY_STEPS), dtype=np.float64)
    te_cf = np.zeros((n_te_days, DAY_STEPS), dtype=np.float64)
    t0 = time.monotonic()

    for seed in seeds:
        oof_s = np.zeros_like(oof_cf)
        te_s = np.zeros_like(te_cf)
        for f in range(5):
            f_tr = np.where(fold_id != f)[0]
            f_va = np.where(fold_id == f)[0]
            va_pred, [te_pred] = train_one_fold(
                W_tr[f_tr], y_cf[f_tr], cap[f_tr], day_mask[f_tr],
                W_tr[f_va], y_cf[f_va], cap[f_va], day_mask[f_va],
                [W_te], seed=seed + f * 17, epochs=epochs, device=device,
            )
            oof_s[f_va] = va_pred
            te_s += te_pred / 5.0
        oof_cf += oof_s / len(seeds)
        te_cf += te_s / len(seeds)

    out_dir = Path(outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "pred_seq_nn_clamped.npz", oof_cf=oof_cf.ravel(), test_cf=te_cf.ravel())
    oof_mw = np.where(dark_all[: len(train)], 0.0, np.clip(oof_cf.ravel(), 0.0, 1.0) * train["installed_capacity_mwp"].to_numpy())
    oof_mae = float(np.mean(np.abs(oof_mw - train["generation_mw"].to_numpy())))
    print(f"[seq_nn] FULL OOF MAE: {oof_mae:.3f} MW | {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["val", "test"], default="val")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--test", default="data/test.csv")
    p.add_argument("--outdir", default=None)
    args = p.parse_args()
    if args.mode == "val":
        run_validation(train_path=args.train, outdir=args.outdir or "v2/run/val", epochs=args.epochs)
    else:
        run_test(train_path=args.train, test_path=args.test, outdir=args.outdir or "v2/run/test", epochs=args.epochs)
