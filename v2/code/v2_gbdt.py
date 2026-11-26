"""Diverse 5-Fold Blocked GBDT Suite (LightGBM-ET, LightGBM-GBDT, XGBoost-GPU, CatBoost) on v2_features.

Saves OOF and Holdout/Test capacity-factor predictions for every model family so downstream
ensembling and calibration can optimize strictly on out-of-fold predictions.
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from v2_features import apply_fleet_features, build_base_v2_features, fit_fleet_weights


def make_folds(dt: pd.Series, tr_idx: np.ndarray, n_folds: int = 5, block_days: int = 14) -> np.ndarray:
    block_id = ((dt.iloc[tr_idx] - dt.iloc[0]).dt.days // block_days).to_numpy()
    return block_id % n_folds


def train_predict_model(
    model_key: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    dark_tr: np.ndarray,
    fold_id: np.ndarray,
    X_ev: pd.DataFrame,
    seeds: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    n_tr = len(X_tr)
    n_ev = len(X_ev)
    oof = np.zeros(n_tr, dtype=np.float64)
    ev_pred = np.zeros(n_ev, dtype=np.float64)

    X_ev_np = X_ev.to_numpy(dtype=np.float32) if model_key in ("xgb_l1", "xgb_huber") else X_ev

    for seed in seeds:
        oof_s = np.zeros(n_tr, dtype=np.float64)
        ev_s = np.zeros(n_ev, dtype=np.float64)

        for f in range(5):
            f_tr = np.where((fold_id != f) & (~dark_tr))[0]
            f_va = np.where((fold_id == f) & (~dark_tr))[0]
            w_f_tr = w_tr[f_tr] / w_tr[f_tr].mean()
            w_f_va = w_tr[f_va] / w_tr[f_va].mean()

            if model_key == "lgb_et_l1":
                model = lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=6000,
                    learning_rate=0.015,
                    num_leaves=111,
                    min_child_samples=21,
                    extra_trees=True,
                    colsample_bytree=0.85,
                    subsample=0.85,
                    subsample_freq=1,
                    reg_lambda=1.0,
                    n_jobs=16,
                    verbose=-1,
                    random_state=seed + f * 17,
                )
                model.fit(
                    X_tr.iloc[f_tr], y_tr[f_tr],
                    sample_weight=w_f_tr,
                    eval_set=[(X_tr.iloc[f_va], y_tr[f_va])],
                    eval_sample_weight=[w_f_va],
                    eval_metric="l1",
                    callbacks=[lgb.early_stopping(150, verbose=False)],
                )
                oof_s[f_va] = model.predict(X_tr.iloc[f_va])
                ev_s += model.predict(X_ev) / 5.0

            elif model_key == "lgb_gbdt_l1":
                model = lgb.LGBMRegressor(
                    objective="regression_l1",
                    n_estimators=6000,
                    learning_rate=0.015,
                    num_leaves=63,
                    min_child_samples=35,
                    extra_trees=False,
                    colsample_bytree=0.6,
                    subsample=0.8,
                    subsample_freq=1,
                    reg_lambda=5.0,
                    reg_alpha=0.1,
                    n_jobs=16,
                    verbose=-1,
                    random_state=seed + f * 17,
                )
                model.fit(
                    X_tr.iloc[f_tr], y_tr[f_tr],
                    sample_weight=w_f_tr,
                    eval_set=[(X_tr.iloc[f_va], y_tr[f_va])],
                    eval_sample_weight=[w_f_va],
                    eval_metric="l1",
                    callbacks=[lgb.early_stopping(150, verbose=False)],
                )
                oof_s[f_va] = model.predict(X_tr.iloc[f_va])
                ev_s += model.predict(X_ev) / 5.0

            elif model_key == "xgb_l1":
                X_tr_np = X_tr.iloc[f_tr].to_numpy(dtype=np.float32)
                X_va_np = X_tr.iloc[f_va].to_numpy(dtype=np.float32)
                model = xgb.XGBRegressor(
                    objective="reg:absoluteerror",
                    eval_metric="mae",
                    tree_method="hist",
                    device="cpu",
                    n_jobs=16,
                    n_estimators=4500,
                    learning_rate=0.02,
                    max_depth=8,
                    min_child_weight=5.0,
                    colsample_bytree=0.55,
                    subsample=0.8,
                    reg_lambda=3.0,
                    reg_alpha=0.1,
                    early_stopping_rounds=120,
                    random_state=seed + f * 17,
                )
                model.fit(
                    X_tr_np, y_tr[f_tr],
                    sample_weight=w_f_tr,
                    eval_set=[(X_va_np, y_tr[f_va])],
                    sample_weight_eval_set=[w_f_va],
                    verbose=False,
                )
                oof_s[f_va] = model.predict(X_va_np)
                ev_s += model.predict(X_ev_np) / 5.0

            elif model_key == "lgb_huber":
                model = lgb.LGBMRegressor(
                    objective="huber",
                    alpha=0.05,
                    n_estimators=5000,
                    learning_rate=0.02,
                    num_leaves=111,
                    min_child_samples=25,
                    extra_trees=True,
                    colsample_bytree=0.85,
                    subsample=0.85,
                    subsample_freq=1,
                    reg_lambda=2.0,
                    n_jobs=16,
                    verbose=-1,
                    random_state=seed + f * 17,
                )
                model.fit(
                    X_tr.iloc[f_tr], y_tr[f_tr],
                    sample_weight=w_f_tr,
                    eval_set=[(X_tr.iloc[f_va], y_tr[f_va])],
                    eval_sample_weight=[w_f_va],
                    eval_metric="l1",
                    callbacks=[lgb.early_stopping(120, verbose=False)],
                )
                oof_s[f_va] = model.predict(X_tr.iloc[f_va])
                ev_s += model.predict(X_ev) / 5.0

            elif model_key == "cat_mae":
                model = CatBoostRegressor(
                    loss_function="MAE",
                    eval_metric="MAE",
                    iterations=5500,
                    learning_rate=0.03,
                    depth=8,
                    l2_leaf_reg=4.0,
                    random_seed=seed + f * 17,
                    thread_count=16,
                    allow_writing_files=False,
                    verbose=0,
                )
                model.fit(
                    X_tr.iloc[f_tr], y_tr[f_tr],
                    sample_weight=w_f_tr,
                    eval_set=(X_tr.iloc[f_va], y_tr[f_va]),
                    early_stopping_rounds=200,
                    verbose=False,
                )
                oof_s[f_va] = model.predict(X_tr.iloc[f_va])
                ev_s += model.predict(X_ev) / 5.0

            else:
                raise ValueError(f"Unknown model_key: {model_key}")

        oof += oof_s / len(seeds)
        ev_pred += ev_s / len(seeds)

    return oof, ev_pred


def run_validation(
    models: list[str],
    train_path: str = "data/train.csv",
    outdir: str = "run/v2_val",
):
    raw = pd.read_csv(train_path)
    raw["dt"] = pd.to_datetime(raw["datetime_utc"], utc=True)
    raw = raw.sort_values("dt").reset_index(drop=True)

    X_base, dark, site_mats = build_base_v2_features(raw)
    y_cf = (raw["generation_mw"] / raw["installed_capacity_mwp"]).to_numpy(dtype=np.float64)
    cap = raw["installed_capacity_mwp"].to_numpy(dtype=np.float64)
    y_mw = raw["generation_mw"].to_numpy(dtype=np.float64)
    print(f"Base v2 features: {X_base.shape[1]} cols", flush=True)

    out_root = Path(outdir)
    all_records = []

    for start in ("2023-07-01", "2024-07-01"):
        cutoff = pd.Timestamp(start, tz="UTC")
        tag = cutoff.strftime("%Y%m")
        fold_dir = out_root / tag
        fold_dir.mkdir(parents=True, exist_ok=True)

        tr_mask = (raw["dt"] < cutoff).to_numpy()
        ho_mask = ((raw["dt"] >= cutoff) & (raw["dt"] < cutoff + pd.DateOffset(years=1))).to_numpy()

        # Fit fleet NNLS weights strictly on tr_mask & ~dark
        weights = fit_fleet_weights(site_mats, tr_mask & (~dark), y_cf)
        X_full = apply_fleet_features(X_base, raw["dt"], site_mats, weights)
        X_tr = X_full.loc[tr_mask].reset_index(drop=True)
        X_ho = X_full.loc[ho_mask].reset_index(drop=True)
        tr_idx = np.where(tr_mask)[0]
        fold_id = make_folds(raw["dt"], tr_idx)

        for mk in models:
            seeds = (42, 1024) if mk in ("lgb_et_l1",) else (42,)
            t0 = time.monotonic()
            oof_cf, ho_cf = train_predict_model(
                mk, X_tr, y_cf[tr_mask], cap[tr_mask], dark[tr_mask], fold_id, X_ho, seeds=seeds
            )
            oof_mw = np.where(dark[tr_mask], 0.0, np.clip(oof_cf, 0.0, 1.0) * cap[tr_mask])
            ho_mw = np.where(dark[ho_mask], 0.0, np.clip(ho_cf, 0.0, 1.0) * cap[ho_mask])
            oof_mae = float(np.mean(np.abs(oof_mw - y_mw[tr_mask])))
            ho_mae = float(np.mean(np.abs(ho_mw - y_mw[ho_mask])))
            ho_bias = float(np.mean(ho_mw - y_mw[ho_mask]))
            dt_s = time.monotonic() - t0

            np.savez_compressed(fold_dir / f"pred_{mk}.npz", oof_cf=oof_cf, hold_cf=ho_cf)
            rec = dict(model=mk, tag=tag, cols=X_full.shape[1], oof_mae=oof_mae, hold_mae=ho_mae, hold_bias=ho_bias, seconds=dt_s)
            all_records.append(rec)
            print(f"[{mk:11s}] {tag} | OOF: {oof_mae:7.3f} | Hold: {ho_mae:7.3f} (b{ho_bias:+5.1f}) | {dt_s:5.1f}s", flush=True)

    (out_root / "metrics_gbdt.json").write_text(json.dumps(all_records, indent=2))
    df = pd.DataFrame(all_records)
    print("\nSummary by model:")
    print(df.pivot(index="model", columns="tag", values="hold_mae").assign(mean=lambda d: d.mean(axis=1)).to_string(), flush=True)


def run_test(
    models: list[str],
    train_path: str = "data/train.csv",
    test_path: str = "data/test.csv",
    outdir: str = "run/v2_test",
):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    train["dt"] = pd.to_datetime(train["datetime_utc"], utc=True)
    test["dt"] = pd.to_datetime(test["datetime_utc"], utc=True)
    train = train.sort_values("dt").reset_index(drop=True)
    ordered = test.sort_values("dt").reset_index(drop=True)

    # Concatenate train + ordered test for seamless lag/daily features
    both = pd.concat([train.drop(columns=["generation_mw"]), ordered], ignore_index=True)
    X_base_all, dark_all, site_mats_all = build_base_v2_features(both)
    n_tr = len(train)
    tr_mask = np.zeros(len(both), dtype=bool)
    tr_mask[:n_tr] = True

    y_cf = (train["generation_mw"] / train["installed_capacity_mwp"]).to_numpy(dtype=np.float64)
    cap = train["installed_capacity_mwp"].to_numpy(dtype=np.float64)
    y_mw = train["generation_mw"].to_numpy(dtype=np.float64)

    y_cf_pad = np.zeros(len(both), dtype=np.float64)
    y_cf_pad[:n_tr] = y_cf
    weights = fit_fleet_weights(site_mats_all, tr_mask & (~dark_all), y_cf_pad)
    X_all = apply_fleet_features(X_base_all, both["dt"], site_mats_all, weights)

    X_tr = X_all.iloc[:n_tr].reset_index(drop=True)
    X_te = X_all.iloc[n_tr:].reset_index(drop=True)
    dark_tr = dark_all[:n_tr]
    fold_id = make_folds(train["dt"], np.arange(n_tr))

    out_dir = Path(outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for mk in models:
        seeds = (42, 1024) if mk in ("lgb_et_l1", "lgb_huber") else (42,)
        t0 = time.monotonic()
        oof_cf, te_cf = train_predict_model(mk, X_tr, y_cf, cap, dark_tr, fold_id, X_te, seeds=seeds)
        oof_mw = np.where(dark_tr, 0.0, np.clip(oof_cf, 0.0, 1.0) * cap)
        oof_mae = float(np.mean(np.abs(oof_mw - y_mw)))
        np.savez_compressed(out_dir / f"pred_{mk}.npz", oof_cf=oof_cf, test_cf=te_cf)
        print(f"[{mk:11s}] FULL OOF MAE: {oof_mae:.3f} MW | {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["val", "test"], default="val")
    p.add_argument("--models", default="lgb_et_l1,lgb_huber,cat_mae")
    p.add_argument("--train", default="data/train.csv")
    p.add_argument("--test", default="data/test.csv")
    p.add_argument("--outdir", default=None)
    args = p.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.mode == "val":
        run_validation(models, train_path=args.train, outdir=args.outdir or "v2/run/val")
    else:
        run_test(models, train_path=args.train, test_path=args.test, outdir=args.outdir or "v2/run/test")
