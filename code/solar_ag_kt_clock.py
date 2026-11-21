from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from solar_ag_submit import HYPERPARAMETERS
from solar_baseline import SITES, add_neighbor_hours, generation_from_cf, make_features
from solar_phys_try import add_clearsky_dynamics

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "ag_kt_clock_20261110"
STARTS = ("2023-07-01", "2024-07-01")

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def features(raw):
    base = add_neighbor_hours(make_features(raw))
    clear = raw[[f"{n}_clearsky" for n, _, _ in SITES]].mean(axis=1)
    base = add_clearsky_dynamics(base, clear)
    additions = {}
    for n, _, _ in SITES:
        if n == "cardiff":
            continue
        g, c = raw[f"{n}_ghi"], raw[f"{n}_clearsky"]
        k = g.div(c.where(c > 1)).fillna(0)
        additions[f"{n}_raw_kt_prev"] = k.shift(2).bfill()
        additions[f"{n}_raw_kt_next"] = k.shift(-2).ffill()
    additions["half_hour_slot"] = raw.dt.dt.hour * 2 + raw.dt.dt.minute // 30
    result = pd.concat([base, pd.DataFrame(additions)], axis=1)
    assert base.shape[1] == 136 and result.shape[1] == 159
    assert result.columns.is_unique and np.isfinite(result.to_numpy()).all()
    return base, result

def interval(delta, times):
    codes = pd.factorize(times.dt.floor("D"))[0]
    nd = codes.max() + 1
    rng = np.random.default_rng(20261110)
    starts = rng.integers(0, nd, size=(5000, (nd+6)//7))
    draws = ((starts[..., None] + np.arange(7)) % nd).reshape(5000, -1)[:, :nd]
    sums = np.bincount(codes, weights=delta)
    counts = np.bincount(codes)
    bs = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return [float(v) for v in np.quantile(bs, [0.025, 0.975])]

def evaluate(raw, base, x, start):
    cutoff = pd.Timestamp(start, tz="UTC")
    tune_start = cutoff - pd.Timedelta(days=90)
    fit = raw.dt < tune_start
    tune = (raw.dt >= tune_start) & (raw.dt < cutoff)
    hold = (raw.dt >= cutoff) & (raw.dt < cutoff + pd.DateOffset(years=1))
    tag = cutoff.strftime("%Y%m")
    path = ROOT / "ag_models" / f"kt_clock_{tag}"
    cap = raw.installed_capacity_mwp.to_numpy()
    target = raw.generation_mw.to_numpy()
    old = pd.read_csv(ROOT / f"pred_clearsky_{tag}.csv")
    assert raw.loc[hold, "id"].reset_index(drop=True).equals(old.id)
    assert np.allclose(target[hold], old.y_true, rtol=0, atol=1e-8)

    original = TabularPredictor.load(str(ROOT / "ag_models" / f"extra_clearsky_dyn_{tag}"), verbosity=0)
    assert set(original.features()).issubset(base.columns)
    old_check = generation_from_cf(np.asarray(original.predict(base.loc[hold])), raw.loc[hold], base.loc[hold])
    check_gap = float(np.max(np.abs(old_check-old.y_pred.to_numpy())))
    assert check_gap < 1e-6, check_gap
    print(f"BASELINE CHECK {tag} max_saved_prediction_gap={check_gap:.12f}", flush=True)

    frame = x.copy()
    frame["cf"] = target / cap
    frame["weight"] = cap
    started = time.monotonic()
    if (path / "predictor.pkl").exists():
        print(f"LOAD {tag} {path}", flush=True)
        predictor = TabularPredictor.load(str(path), verbosity=1)
        assert set(predictor.features()).issubset(x.columns)
    else:
        print(f"FIT {tag} features={x.shape[1]} train={fit.sum()} tune={tune.sum()} hold={hold.sum()}", flush=True)
        predictor = TabularPredictor(label="cf", problem_type="regression", eval_metric="mean_absolute_error",
                                     path=str(path), sample_weight="weight", weight_evaluation=True,
                                     verbosity=2, log_to_file=True)
        predictor.fit(train_data=frame.loc[fit], tuning_data=frame.loc[tune], time_limit=900,
                      hyperparameters=HYPERPARAMETERS, num_bag_folds=0, num_stack_levels=0,
                      dynamic_stacking=False, auto_stack=False, refit_full="best",
                      set_best_to_refit_full=True, fit_weighted_ensemble=True)
    leaderboard = predictor.leaderboard(silent=True)
    for prefix in ("LightGBM", "CatBoost", "XGBoost"):
        assert leaderboard.model.str.startswith(prefix).any(), f"Model family missing: {prefix}"
    leaderboard.to_csv(OUT / f"leaderboard_{tag}.csv", index=False)
    pred = generation_from_cf(np.asarray(predictor.predict(x.loc[hold])), raw.loc[hold], x.loc[hold])
    assert np.isfinite(pred).all() and (pred >= 0).all()
    y = target[hold]
    old_pred = old.y_pred.to_numpy()
    old_err = np.abs(old_pred-y)
    pred_err = np.abs(pred-y)
    blended = .75 * old_pred + .25 * pred
    blended_err = np.abs(blended-y)
    pd.DataFrame(dict(id=old.id, datetime_utc=old.datetime_utc, y_true=y, old_pred=old_pred,
                      kt_clock_pred=pred, blend25_pred=blended)).to_csv(OUT / f"pred_{tag}.csv", index=False)
    per_model = []
    for model in leaderboard.model:
        if not model.endswith("_FULL"):
            continue
        pmw = generation_from_cf(np.asarray(predictor.predict(x.loc[hold], model=model)), raw.loc[hold], x.loc[hold])
        per_model.append(dict(model=model, holdout_mae=float(np.abs(pmw-y).mean()), bias=float((pmw-y).mean())))
    pd.DataFrame(per_model).to_csv(OUT / f"model_holdout_{tag}.csv", index=False)
    result = dict(year=start, rows=int(hold.sum()), features=x.shape[1], best_model=predictor.model_best,
                  baseline_mae=float(old_err.mean()), kt_clock_mae=float(pred_err.mean()),
                  delta_mae=float((pred_err-old_err).mean()), bias=float((pred-y).mean()),
                  delta_week_ci=interval(pred_err-old_err, raw.loc[hold, "dt"]),
                  blend25_mae=float(blended_err.mean()),
                  blend25_delta=float((blended_err-old_err).mean()),
                  blend25_week_ci=interval(blended_err-old_err, raw.loc[hold, "dt"]),
                  saved_baseline_max_gap=check_gap, seconds=time.monotonic()-started,
                  ensemble_params=predictor._trainer.load_model(predictor.model_best).params)
    (OUT / f"result_{tag}.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print("RESULT " + json.dumps(result, default=str), flush=True)
    return result

def main():
    OUT.mkdir(exist_ok=True)
    config = dict(starts=STARTS, time_limit=900, tune_days=90, hyperparameters=HYPERPARAMETERS,
                  source_sha256={n:sha256(ROOT/n) for n in (
                      "solar_ag_kt_clock.py", "solar_ag_submit.py", "solar_baseline.py", "solar_phys_try.py",
                      "solar-britain-train.csv", "pred_clearsky_202307.csv", "pred_clearsky_202407.csv")})
    text = json.dumps(config, indent=2)
    manifest = OUT / "manifest.json"
    if manifest.exists():
        if manifest.read_text() != text:
            assert not any((ROOT / "ag_models" / f"kt_clock_{pd.Timestamp(s):%Y%m}" / "predictor.pkl").exists() for s in STARTS), "Run inputs or configuration have changed after training"
            manifest.write_text(text)
    else:
        manifest.write_text(text)
    raw = pd.read_csv(ROOT / "solar-britain-train.csv")
    raw["dt"] = pd.to_datetime(raw.datetime_utc, utc=True)
    raw = raw.sort_values("dt").reset_index(drop=True)
    assert raw.dt.is_unique and raw.id.is_unique
    assert (raw.dt.diff().dropna() == pd.Timedelta(minutes=30)).all()
    base, x = features(raw)
    results = [evaluate(raw, base, x, start) for start in STARTS]
    pd.DataFrame(results).to_csv(OUT / "summary.csv", index=False)
    print("FINISHED\n"+pd.DataFrame(results)[["year", "baseline_mae", "kt_clock_mae", "delta_mae", "blend25_mae"]].to_string(index=False), flush=True)

if __name__ == "__main__":
    main()
