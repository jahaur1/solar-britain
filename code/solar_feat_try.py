
from __future__ import annotations

import numpy as np
import pandas as pd

from solar_baseline import (
    TRAIN_PATH,
    add_neighbor_hours,
    fit_lgbm,
    generation_from_cf,
    mae,
    make_features,
)

SEED = 42

def add_halfhour(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    cols = ["ghi_mean", "ghi_south", "ghi_north", "kt_mean", "cloud_mean", "temp_mean", "rh_mean"]
    for col in cols:
        out[f"{col}_m30"] = frame[col].shift(1).bfill()
        out[f"{col}_p30"] = frame[col].shift(-1).ffill()
    return out

def add_interactions(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    ghi = frame["ghi_mean"].to_numpy(dtype=float)
    out["ghi_ns_diff"] = frame["ghi_south"] - frame["ghi_north"]
    out["ghi_x_rh"] = ghi * frame["rh_mean"].to_numpy(dtype=float) / 100.0
    out["ghi_x_cloud"] = ghi * frame["cloud_mean"].to_numpy(dtype=float) / 100.0
    out["log1p_ghi"] = np.log1p(np.clip(ghi, 0.0, None))
    out["ghi_sq"] = (ghi / 1000.0) ** 2
    kt = np.clip(frame["kt_mean"].to_numpy(dtype=float), 0.0, 1.5)
    out["beam"] = ghi * np.clip(kt, 0.0, 1.0)
    out["diffuse"] = ghi * np.clip(1.0 - kt, 0.0, 1.0)
    return out

def score_year(name: str, feat: pd.DataFrame, train: pd.DataFrame, holdout_start: pd.Timestamp):
    hold_end = holdout_start + pd.DateOffset(years=1)
    es_start = holdout_start - pd.Timedelta(days=90)
    fit_mask = (train["dt"] < es_start).to_numpy()
    es_mask = ((train["dt"] >= es_start) & (train["dt"] < holdout_start)).to_numpy()
    hold = ((train["dt"] >= holdout_start) & (train["dt"] < hold_end)).to_numpy()
    y_cf = train["generation_mw"] / train["installed_capacity_mwp"]
    weights = train["installed_capacity_mwp"].to_numpy()
    selector = fit_lgbm(
        feat.loc[fit_mask],
        y_cf.loc[fit_mask],
        weights[fit_mask],
        feat.loc[es_mask],
        y_cf.loc[es_mask],
        weights[es_mask],
        SEED,
    )
    rounds = max(int(selector._predict_rounds), 50)
    seen = fit_mask | es_mask
    model = fit_lgbm(feat.loc[seen], y_cf.loc[seen], weights[seen], None, None, None, SEED, n_estimators=rounds)
    pred = generation_from_cf(model.predict(feat.loc[hold]), train.loc[hold], feat.loc[hold])
    actual = train.loc[hold, "generation_mw"].to_numpy()
    err = pred - actual
    print(
        f"{name:22} {holdout_start.date()}  MAE {mae(actual, pred):7.2f}  "
        f"bias {err.mean():+7.2f}  rounds {rounds}  cols {feat.shape[1]}",
        flush=True,
    )

def main():
    train = pd.read_csv(TRAIN_PATH)
    train["dt"] = pd.to_datetime(train["datetime_utc"], utc=True)
    train = train.sort_values("dt").reset_index(drop=True)
    base = add_neighbor_hours(make_features(train))
    variants = {
        "base": base,
        "plus_30min": add_halfhour(base),
        "plus_interact": add_interactions(base),
        "plus_both": add_interactions(add_halfhour(base)),
    }
    for start in (pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2023-07-01", tz="UTC")):
        for name, feat in variants.items():
            score_year(name, feat, train, start)

if __name__ == "__main__":
    main()
