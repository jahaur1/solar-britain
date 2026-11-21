
from __future__ import annotations

import numpy as np
import pandas as pd

from solar_baseline import NORTH, SITES, SOUTH, TRAIN_PATH, add_neighbor_hours, make_features
from solar_feat_try import score_year

NAMES = [name for name, _, _ in SITES]
EAST = ["london", "norwich"]
WEST = ["bristol", "plymouth", "cardiff", "glasgow", "edinburgh"]

def add_clearsky_dynamics(frame: pd.DataFrame, clearsky_mean: pd.Series) -> pd.DataFrame:
    out = frame.copy()
    c = clearsky_mean.reset_index(drop=True)
    g = frame["ghi_mean"]
    cloud = frame["cloud_mean"]
    out["clearsky_mean"] = c.to_numpy()
    out["clearsky_mean_m1h"] = c.shift(2).bfill().to_numpy()
    out["clearsky_mean_m2h"] = c.shift(4).bfill().to_numpy()
    out["clearsky_ramp_1h"] = (c - c.shift(2).bfill()).to_numpy()
    out["ghi_mean_m2h"] = g.shift(4).bfill().to_numpy()
    out["ghi_roll3h_mean"] = g.rolling(6, min_periods=1).mean().to_numpy()
    out["ghi_roll3h_std"] = g.rolling(6, min_periods=1).std().fillna(0.0).to_numpy()
    out["cloud_roll3h_delta"] = (cloud - cloud.shift(6).bfill()).to_numpy()
    return out

def add_spatial(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    ghi = frame[[f"{n}_ghi_hh" for n in NAMES]]
    kt = frame[[f"{n}_kt" for n in NAMES]]
    cloud = frame[[f"{n}_cloud_pct" for n in NAMES]]
    out["ghi_median"] = ghi.median(axis=1).to_numpy()
    out["ghi_min"] = ghi.min(axis=1).to_numpy()
    out["ghi_range"] = (frame["ghi_max"] - out["ghi_min"]).to_numpy()
    out["east_ghi"] = frame[[f"{n}_ghi_hh" for n in EAST]].mean(axis=1).to_numpy()
    out["west_ghi"] = frame[[f"{n}_ghi_hh" for n in WEST]].mean(axis=1).to_numpy()
    out["ew_diff"] = out["east_ghi"] - out["west_ghi"]
    out["kt_median"] = np.median(kt.to_numpy(), axis=1)
    out["kt_min"] = kt.min(axis=1).to_numpy()
    out["kt_max"] = kt.max(axis=1).to_numpy()
    out["kt_range"] = out["kt_max"] - out["kt_min"]
    out["kt_south"] = frame[[f"{n}_kt" for n in SOUTH]].mean(axis=1).to_numpy()
    out["kt_north"] = frame[[f"{n}_kt" for n in NORTH]].mean(axis=1).to_numpy()
    out["kt_ns_diff"] = out["kt_south"] - out["kt_north"]
    out["cloud_std"] = cloud.std(axis=1).to_numpy()
    return out

def add_temp_wind(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    ghi = frame["ghi_mean"].to_numpy(dtype=float)
    temp = frame["temp_mean"].to_numpy(dtype=float)
    wind = frame["wind_mean"].to_numpy(dtype=float)
    out["ghi_x_temp"] = ghi * temp
    out["ghi_x_wind"] = ghi * wind
    out["ghi_x_temp_above25"] = ghi * np.clip(temp - 25.0, 0.0, None)
    return out

def add_regime(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    ghi = frame["ghi_mean"].to_numpy(dtype=float)
    std = frame["ghi_std"].to_numpy(dtype=float)
    kt = frame["kt_mean"].to_numpy(dtype=float)
    cv = std / (ghi + 1.0)
    out["ghi_cv"] = cv
    out["regime_clear"] = ((kt > 0.6) & (cv < 0.25)).astype(np.float32)
    out["regime_overcast"] = (kt < 0.35).astype(np.float32)
    out["regime_broken"] = (cv > 0.45).astype(np.float32)
    return out

def add_climatology(frame: pd.DataFrame, train: pd.DataFrame, holdout_start: pd.Timestamp) -> pd.DataFrame:
    out = frame.copy()
    past = train.loc[train["dt"] < holdout_start, ["dt", "generation_mw", "installed_capacity_mwp"]].copy()
    past["cf"] = past["generation_mw"] / past["installed_capacity_mwp"]
    past["month"] = past["dt"].dt.month
    past["slot"] = past["dt"].dt.hour * 2 + past["dt"].dt.minute // 30
    table = past.groupby(["month", "slot"])["cf"].mean()
    slot_mean = past.groupby("slot")["cf"].mean()
    month = train["dt"].dt.month.to_numpy()
    slot = (train["dt"].dt.hour * 2 + train["dt"].dt.minute // 30).to_numpy()
    mapped = table.reindex(pd.MultiIndex.from_arrays([month, slot])).to_numpy()
    fallback = pd.Series(slot).map(slot_mean).to_numpy()
    mapped = np.where(np.isnan(mapped), fallback, mapped)
    mapped = np.where(np.isnan(mapped), past["cf"].mean(), mapped)
    out["clim_cf"] = mapped
    return out

def main():
    train = pd.read_csv(TRAIN_PATH)
    train["dt"] = pd.to_datetime(train["datetime_utc"], utc=True)
    train = train.sort_values("dt").reset_index(drop=True)
    base = add_neighbor_hours(make_features(train))
    clearsky_mean = train[[f"{n}_clearsky" for n in NAMES]].mean(axis=1)
    fixed = {
        "base": base,
        "clearsky_dyn": add_clearsky_dynamics(base, clearsky_mean),
        "spatial": add_spatial(base),
        "temp_wind": add_temp_wind(base),
        "regime": add_regime(base),
    }
    for start in (pd.Timestamp("2024-07-01", tz="UTC"), pd.Timestamp("2023-07-01", tz="UTC")):
        for name, feat in fixed.items():
            score_year(name, feat, train, start)
        score_year("climatology", add_climatology(base, train, start), train, start)

if __name__ == "__main__":
    main()
