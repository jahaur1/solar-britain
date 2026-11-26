"""OOF-optimized multi-family ensembling, calibration, and strict validation vs frozen baseline.

Compares against frozen_validation.json:
  202307: 112.071 MW
  202407: 111.634 MW
  Mean:   111.853 MW
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax

from v2_features import build_base_v2_features

FROZEN_MAE = {"202307": 112.07130175874244, "202407": 111.63372542585749}


def weighted_median(values, weights):
    order = np.argsort(values)
    x = np.asarray(values)[order]
    w = np.asarray(weights)[order]
    return float(x[np.searchsorted(np.cumsum(w), w.sum() / 2)])


def slot_offsets(predicted_mw, actual_mw, capacity, slots, dark, shrinkage=300):
    pred = np.asarray(predicted_mw)
    actual = np.asarray(actual_mw)
    cap = np.asarray(capacity)
    residual = (pred - actual) / cap
    offsets = np.zeros(48)
    for slot in range(48):
        mask = (np.asarray(slots) == slot) & (~np.asarray(dark, dtype=bool))
        n = int(mask.sum())
        offsets[slot] = weighted_median(residual[mask], cap[mask]) * n / (n + shrinkage) if n >= 50 else 0.0
    return offsets


def optimize_simplex_l1(P_oof: np.ndarray, y_oof: np.ndarray, w_oof: np.ndarray, reg: float = 1e-4) -> np.ndarray:
    """Find non-negative simplex weights minimizing capacity-weighted smoothed L1 loss on OOF."""
    m = P_oof.shape[1]
    w = w_oof / (w_oof.sum() + 1e-12)

    def obj(a):
        s = softmax(a)
        r = P_oof @ s - y_oof
        smooth = np.sqrt(r * r + 0.00025**2)
        val = float(w @ smooth + reg * np.sum(a * a) / m)
        grad_s = np.sum(P_oof * (w * r / smooth)[:, None], axis=0)
        grad = s * (grad_s - float(s @ grad_s)) + 2.0 * reg * a / m
        return val, grad

    opt = minimize(obj, np.zeros(m), jac=True, method="L-BFGS-B", bounds=[(-4.0, 4.0)] * m,
                   options=dict(maxiter=500, ftol=1e-12, gtol=1e-9))
    return softmax(opt.x)


def evaluate_validation(
    train_path: str = "data/train.csv",
    val_dir: str = "run/v2_val",
    models: list[str] | None = None,
):
    raw = pd.read_csv(train_path)
    raw["dt"] = pd.to_datetime(raw["datetime_utc"], utc=True)
    raw = raw.sort_values("dt").reset_index(drop=True)
    _, dark, _ = build_base_v2_features(raw)

    y_mw = raw["generation_mw"].to_numpy(dtype=np.float64)
    cap = raw["installed_capacity_mwp"].to_numpy(dtype=np.float64)
    y_cf = y_mw / cap

    val_root = Path(val_dir)
    if models is None:
        # Discover models present in both folds
        m23 = {p.stem.replace("pred_", "") for p in (val_root / "202307").glob("pred_*.npz")}
        m24 = {p.stem.replace("pred_", "") for p in (val_root / "202407").glob("pred_*.npz")}
        models = sorted(m23 & m24)
    print(f"Ensembling models: {models}", flush=True)

    summary_rows = []
    ens_maes = {}
    cal_maes = {}

    for start in ("2023-07-01", "2024-07-01"):
        cutoff = pd.Timestamp(start, tz="UTC")
        tag = cutoff.strftime("%Y%m")
        fdir = val_root / tag

        tr_mask = (raw["dt"] < cutoff).to_numpy()
        ho_mask = ((raw["dt"] >= cutoff) & (raw["dt"] < cutoff + pd.DateOffset(years=1))).to_numpy()
        tr_day = ~dark[tr_mask]
        ho_dark = dark[ho_mask]

        oof_list, ho_list = [], []
        print(f"\n=== Fold {tag} (Frozen baseline: {FROZEN_MAE[tag]:.3f} MW) ===")
        for mk in models:
            with np.load(fdir / f"pred_{mk}.npz") as z:
                oof_cf = np.clip(z["oof_cf"], 0.0, 1.0)
                ho_cf = np.clip(z["hold_cf"], 0.0, 1.0)
            oof_list.append(oof_cf)
            ho_list.append(ho_cf)
            oof_mw = np.where(dark[tr_mask], 0.0, oof_cf * cap[tr_mask])
            ho_mw = np.where(ho_dark, 0.0, ho_cf * cap[ho_mask])
            o_mae = float(np.mean(np.abs(oof_mw - y_mw[tr_mask])))
            h_mae = float(np.mean(np.abs(ho_mw - y_mw[ho_mask])))
            h_bias = float(np.mean(ho_mw - y_mw[ho_mask]))
            print(f"  {mk:14s} | OOF: {o_mae:7.3f} | Hold: {h_mae:7.3f} (bias {h_bias:+6.2f}) | vs frozen: {h_mae - FROZEN_MAE[tag]:+7.3f}")
            summary_rows.append(dict(tag=tag, model=mk, oof_mae=o_mae, hold_mae=h_mae, bias=h_bias))

        P_oof = np.column_stack(oof_list)
        P_ho = np.column_stack(ho_list)

        # Optimize weights strictly on daytime OOF
        w_opt = optimize_simplex_l1(P_oof[tr_day], y_cf[tr_mask][tr_day], cap[tr_mask][tr_day], reg=2e-4)
        ens_oof_cf = P_oof @ w_opt
        ens_ho_cf = P_ho @ w_opt
        ens_oof_mw = np.where(dark[tr_mask], 0.0, np.clip(ens_oof_cf, 0.0, 1.0) * cap[tr_mask])
        ens_ho_mw = np.where(ho_dark, 0.0, np.clip(ens_ho_cf, 0.0, 1.0) * cap[ho_mask])
        ens_mae = float(np.mean(np.abs(ens_ho_mw - y_mw[ho_mask])))
        ens_bias = float(np.mean(ens_ho_mw - y_mw[ho_mask]))
        ens_maes[tag] = ens_mae

        w_str = ", ".join(f"{m}:{w:.3f}" for m, w in zip(models, w_opt))
        print(f"  [OOF-Opt Ens ] | Weights: {w_str}")
        print(f"  [OOF-Opt Ens ] | Hold: {ens_mae:7.3f} (bias {ens_bias:+6.2f}) | vs frozen: {ens_mae - FROZEN_MAE[tag]:+7.3f}")

        # Post-processing: 48 half-hour slot offsets fit strictly on last 12 months of OOF (< cutoff)
        tr_dt = raw.loc[tr_mask, "dt"].reset_index(drop=True)
        cal_mask = (tr_dt >= cutoff - pd.DateOffset(years=1)).to_numpy()
        tr_slot = (tr_dt.loc[cal_mask].dt.hour * 2 + tr_dt.loc[cal_mask].dt.minute // 30).to_numpy()
        offsets = slot_offsets(
            ens_oof_mw[cal_mask],
            y_mw[tr_mask][cal_mask],
            cap[tr_mask][cal_mask],
            tr_slot,
            dark[tr_mask][cal_mask],
            shrinkage=300,
        )
        ho_slot = (raw.loc[ho_mask, "dt"].dt.hour * 2 + raw.loc[ho_mask, "dt"].dt.minute // 30).to_numpy()
        cal_ho_mw = np.where(ho_dark, 0.0, np.clip(ens_ho_mw - offsets[ho_slot] * cap[ho_mask], 0.0, cap[ho_mask]))
        cal_mae = float(np.mean(np.abs(cal_ho_mw - y_mw[ho_mask])))
        cal_bias = float(np.mean(cal_ho_mw - y_mw[ho_mask]))
        cal_maes[tag] = cal_mae
        print(f"  [+48Slot Cal ] | Hold: {cal_mae:7.3f} (bias {cal_bias:+6.2f}) | vs frozen: {cal_mae - FROZEN_MAE[tag]:+7.3f}")

        err = np.abs(cal_ho_mw - y_mw[ho_mask])
        tail = err >= np.quantile(err, 0.95)
        summary_rows.append(dict(
            tag=tag, model="ensemble_raw", hold_mae=ens_mae, bias=ens_bias,
            weights=dict(zip(models, [float(v) for v in w_opt])),
        ))
        summary_rows.append(dict(
            tag=tag, model="ensemble_cal", hold_mae=cal_mae, bias=cal_bias,
            daytime_mae=float(err[~ho_dark].mean()),
            rmse=float(np.sqrt(np.mean((cal_ho_mw - y_mw[ho_mask])**2))),
            tail5_share=float(err[tail].sum() / err.sum()),
        ))

    frozen_mean = float(np.mean(list(FROZEN_MAE.values())))
    ens_mean = float(np.mean(list(ens_maes.values())))
    cal_mean = float(np.mean(list(cal_maes.values())))
    print("\n================ FINAL VALIDATION SUMMARY ================")
    print(f"Frozen 7-model baseline | 202307: {FROZEN_MAE['202307']:7.3f} | 202407: {FROZEN_MAE['202407']:7.3f} | Mean: {frozen_mean:7.3f}")
    print(f"v2 OOF-Opt Ensemble     | 202307: {ens_maes['202307']:7.3f} | 202407: {ens_maes['202407']:7.3f} | Mean: {ens_mean:7.3f} ({ens_mean - frozen_mean:+.3f} MW)")
    print(f"v2 + Hour Calibration   | 202307: {cal_maes['202307']:7.3f} | 202407: {cal_maes['202407']:7.3f} | Mean: {cal_mean:7.3f} ({cal_mean - frozen_mean:+.3f} MW)")
    (val_root / "ensemble_summary.json").write_text(json.dumps(summary_rows, indent=2))


def export_test_submission(
    train_path: str = "data/train.csv",
    test_path: str = "data/test.csv",
    test_dir: str = "run/v2_test",
    out_path: str = "run/submission_v2.csv",
    models: list[str] | None = None,
    use_hour_calib: bool = True,
):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train["dt"] = pd.to_datetime(train["datetime_utc"], utc=True)
    test["dt"] = pd.to_datetime(test["datetime_utc"], utc=True)
    train = train.sort_values("dt").reset_index(drop=True)
    ordered = test.sort_values("dt").reset_index(drop=True)

    both = pd.concat([train.drop(columns=["generation_mw"]), ordered], ignore_index=True)
    _, dark_all, _ = build_base_v2_features(both)
    n_tr = len(train)
    dark_tr = dark_all[:n_tr]
    dark_te = dark_all[n_tr:]

    y_mw = train["generation_mw"].to_numpy(dtype=np.float64)
    cap_tr = train["installed_capacity_mwp"].to_numpy(dtype=np.float64)
    cap_te = ordered["installed_capacity_mwp"].to_numpy(dtype=np.float64)
    y_cf = y_mw / cap_tr

    tdir = Path(test_dir)
    if models is None:
        models = sorted(p.stem.replace("pred_", "") for p in tdir.glob("pred_*.npz"))

    oof_list, te_list = [], []
    print(f"Building final test submission from models: {models}")
    for mk in models:
        with np.load(tdir / f"pred_{mk}.npz") as z:
            oof_cf = np.clip(z["oof_cf"], 0.0, 1.0)
            te_cf = np.clip(z["test_cf"], 0.0, 1.0)
        oof_list.append(oof_cf)
        te_list.append(te_cf)
        oof_mw = np.where(dark_tr, 0.0, oof_cf * cap_tr)
        print(f"  {mk:14s} | FULL OOF MAE: {np.mean(np.abs(oof_mw - y_mw)):7.3f} MW")

    P_oof = np.column_stack(oof_list)
    P_te = np.column_stack(te_list)
    w_opt = optimize_simplex_l1(P_oof[~dark_tr], y_cf[~dark_tr], cap_tr[~dark_tr], reg=2e-4)
    print("  Optimal OOF weights:", {m: round(float(w), 4) for m, w in zip(models, w_opt)})

    ens_oof_mw = np.where(dark_tr, 0.0, np.clip(P_oof @ w_opt, 0.0, 1.0) * cap_tr)
    ens_te_mw = np.where(dark_te, 0.0, np.clip(P_te @ w_opt, 0.0, 1.0) * cap_te)
    print(f"  Ensemble FULL OOF MAE: {np.mean(np.abs(ens_oof_mw - y_mw)):7.3f} MW")

    if use_hour_calib:
        cal_mask = (train["dt"] >= train["dt"].max() - pd.DateOffset(years=1)).to_numpy()
        tr_slot = (train.loc[cal_mask, "dt"].dt.hour * 2 + train.loc[cal_mask, "dt"].dt.minute // 30).to_numpy()
        offsets = slot_offsets(
            ens_oof_mw[cal_mask],
            y_mw[cal_mask],
            cap_tr[cal_mask],
            tr_slot,
            dark_tr[cal_mask],
            shrinkage=300,
        )
        te_slot = (ordered["dt"].dt.hour * 2 + ordered["dt"].dt.minute // 30).to_numpy()
        ens_te_mw = np.where(dark_te, 0.0, np.clip(ens_te_mw - offsets[te_slot] * cap_te, 0.0, cap_te))

    p_final = np.round(ens_te_mw, 4)
    by_id = pd.Series(p_final, index=ordered["id"]).reindex(test["id"]).to_numpy()
    sub = pd.DataFrame({"id": test["id"], "generation_mw": by_id})

    # Strict submission verification
    assert len(sub) == 17520 and sub["id"].is_unique and sub["id"].equals(test["id"])
    assert np.isfinite(sub["generation_mw"]).all()
    assert (sub["generation_mw"] >= 0.0).all()
    assert (sub["generation_mw"] <= test["installed_capacity_mwp"] + 1e-4).all()

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(out, index=False)

    # Compare against previous frozen submission if present
    prev_path = Path("run/submission.csv")
    diff_msg = ""
    if prev_path.exists():
        prev = pd.read_csv(prev_path)
        diff = float(np.mean(np.abs(sub["generation_mw"] - prev["generation_mw"])))
        diff_msg = f" | Mean abs diff vs frozen submission.csv: {diff:.2f} MW"
    print(
        f"Wrote {out} | rows={len(sub)} | mean={sub['generation_mw'].mean():.2f} MW | "
        f"max={sub['generation_mw'].max():.2f} MW | zeros={(sub['generation_mw'] == 0).mean():.4f}{diff_msg}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["val", "test"], default="val")
    p.add_argument("--models", default="lgb_et_l1,lgb_huber,cat_mae,seq_nn_clamped")
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--test", default="data/test.csv")
    p.add_argument("--val-dir", default="v2/run/val")
    p.add_argument("--test-dir", default="v2/run/test")
    p.add_argument("--out", default="v2/run/submission_v2.csv")
    p.add_argument("--no-calib", action="store_true")
    args = p.parse_args()
    m_list = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    if args.mode == "val":
        evaluate_validation(train_path=args.train, val_dir=args.val_dir, models=m_list)
    else:
        export_test_submission(
            train_path=args.train,
            test_path=args.test,
            test_dir=args.test_dir,
            out_path=args.out,
            models=m_list,
            use_hour_calib=not args.no_calib,
        )
