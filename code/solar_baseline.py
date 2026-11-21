
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TRAIN_PATH = DATA_DIR / "train.csv"
TEST_PATH = DATA_DIR / "test.csv"
SUBMISSION_PATH = DATA_DIR.parent / "run" / "submission.csv"

SITES = [
    ("london", 51.5074, -0.1278),
    ("birmingham", 52.4862, -1.8904),
    ("manchester", 53.4808, -2.2426),
    ("leeds", 53.8008, -1.5491),
    ("bristol", 51.4545, -2.5879),
    ("norwich", 52.6309, 1.2974),
    ("southampton", 50.9097, -1.4044),
    ("plymouth", 50.3755, -4.1427),
    ("cardiff", 51.4816, -3.1791),
    ("newcastle", 54.9783, -1.6178),
    ("glasgow", 55.8642, -4.2518),
    ("edinburgh", 55.9533, -3.1883),
]
SOUTH = ["london", "bristol", "cardiff", "southampton", "plymouth", "birmingham"]
NORTH = ["manchester", "leeds", "norwich", "newcastle", "glasgow", "edinburgh"]

HOLDOUT_START = pd.Timestamp("2024-07-01", tz="UTC")
EARLY_STOP_DAYS = 90

NEIGHBOR_COLS = ["ghi_mean", "ghi_south", "ghi_north", "kt_mean", "cloud_mean", "temp_mean"]
SEEDS = (7, 21, 42, 99)

LGB_PARAMS = dict(
    objective="regression_l1",
    n_estimators=5000,
    learning_rate=0.03,
    num_leaves=255,
    min_child_samples=40,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    reg_alpha=0.05,
    n_jobs=-1,
    verbose=-1,
)

def solar_geometry(times: pd.DatetimeIndex, lat: float, lon: float):
    times = times.tz_convert("UTC")
    doy = times.dayofyear.to_numpy()
    hour = (
        times.hour.to_numpy()
        + times.minute.to_numpy() / 60.0
        + times.second.to_numpy() / 3600.0
    )
    gamma = 2 * np.pi / 365.0 * (doy - 1 + (hour - 12.0) / 24.0)
    eqtime = 229.18 * (
        0.000075
        + 0.001868 * np.cos(gamma)
        - 0.032077 * np.sin(gamma)
        - 0.014615 * np.cos(2 * gamma)
        - 0.040849 * np.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * np.cos(gamma)
        + 0.070257 * np.sin(gamma)
        - 0.006758 * np.cos(2 * gamma)
        + 0.000907 * np.sin(2 * gamma)
        - 0.002697 * np.cos(3 * gamma)
        + 0.00148 * np.sin(3 * gamma)
    )
    ha = np.deg2rad((hour * 60.0 + eqtime + 4.0 * lon) / 4.0 - 180.0)
    lat_r = np.deg2rad(lat)
    cos_z = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha)
    cos_z = np.clip(cos_z, -1.0, 1.0)
    elev = np.rad2deg(np.arcsin(cos_z))
    azimuth = np.rad2deg(
        np.arctan2(
            np.sin(ha),
            np.cos(ha) * np.sin(lat_r) - np.tan(decl) * np.cos(lat_r),
        )
    )
    return elev, cos_z, azimuth

def check_solar_geometry():
    when = pd.DatetimeIndex([pd.Timestamp("2024-06-21 12:00", tz="UTC")])
    elev, _, _ = solar_geometry(when, 51.5074, -0.1278)
    if not 55.0 < float(elev[0]) < 70.0:
        raise RuntimeError(f"unexpected London solstice elevation: {elev[0]:.2f}")

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    start = pd.to_datetime(df["datetime_utc"], utc=True)
    minute = start.dt.minute.to_numpy()
    mid = pd.DatetimeIndex(start + pd.Timedelta(minutes=15))
    shift_min = np.where(minute == 0, 45, -15)
    other = pd.DatetimeIndex(start + pd.to_timedelta(shift_min, unit="m"))

    cols: dict[str, np.ndarray] = {}
    ghi_hh = {}
    kt = {}
    sin_elev = {}

    for name, lat, lon in SITES:
        _, cos_mid, az_mid = solar_geometry(mid, lat, lon)
        _, cos_other, _ = solar_geometry(other, lat, lon)
        up_mid = np.clip(cos_mid, 0.0, None)
        up_other = np.clip(cos_other, 0.0, None)
        denom = up_mid + up_other
        share = np.divide(up_mid, denom, out=np.full(len(df), 0.5), where=denom > 1e-6)

        ghi = df[f"{name}_ghi"].to_numpy(dtype=float)
        clear = df[f"{name}_clearsky"].to_numpy(dtype=float)
        ghi_slot = ghi * share * 2.0
        ghi_hh[name] = ghi_slot
        sin_elev[name] = up_mid
        kt[name] = np.divide(ghi, clear, out=np.zeros(len(df)), where=clear > 1.0)

        temp = df[f"{name}_temp_c"].to_numpy(dtype=float)
        derate = np.clip(1.0 - 0.004 * (temp - 25.0), 0.6, 1.15)
        cols[f"{name}_ghi_hh"] = ghi_slot
        cols[f"{name}_kt"] = kt[name]
        cols[f"{name}_sin_elev"] = up_mid
        cols[f"{name}_ghi_eff"] = ghi_slot * derate
        cols[f"{name}_temp_c"] = temp
        cols[f"{name}_cloud_pct"] = df[f"{name}_cloud_pct"].to_numpy(dtype=float)
        cols[f"{name}_wind_ms"] = df[f"{name}_wind_ms"].to_numpy(dtype=float)
        cols[f"{name}_rh_pct"] = df[f"{name}_rh_pct"].to_numpy(dtype=float)
        if name == "birmingham":
            cols["az_sin"] = np.sin(np.deg2rad(az_mid))
            cols["az_cos"] = np.cos(np.deg2rad(az_mid))

    ghi_mat = np.column_stack([ghi_hh[n] for n, _, _ in SITES])
    kt_mat = np.column_stack([kt[n] for n, _, _ in SITES])
    elev_mat = np.column_stack([sin_elev[n] for n, _, _ in SITES])
    south_idx = [i for i, (n, _, _) in enumerate(SITES) if n in SOUTH]
    north_idx = [i for i, (n, _, _) in enumerate(SITES) if n in NORTH]

    cols["ghi_mean"] = ghi_mat.mean(axis=1)
    cols["ghi_std"] = ghi_mat.std(axis=1)
    cols["ghi_max"] = ghi_mat.max(axis=1)
    cols["ghi_south"] = ghi_mat[:, south_idx].mean(axis=1)
    cols["ghi_north"] = ghi_mat[:, north_idx].mean(axis=1)
    cols["kt_mean"] = kt_mat.mean(axis=1)
    cols["kt_std"] = kt_mat.std(axis=1)
    cols["sin_elev_mean"] = elev_mat.mean(axis=1)
    cols["cloud_mean"] = df[[f"{n}_cloud_pct" for n, _, _ in SITES]].mean(axis=1).to_numpy()
    cols["temp_mean"] = df[[f"{n}_temp_c" for n, _, _ in SITES]].mean(axis=1).to_numpy()
    cols["wind_mean"] = df[[f"{n}_wind_ms" for n, _, _ in SITES]].mean(axis=1).to_numpy()
    cols["rh_mean"] = df[[f"{n}_rh_pct" for n, _, _ in SITES]].mean(axis=1).to_numpy()
    cols["ghi_eff_mean"] = np.column_stack([cols[f"{n}_ghi_eff"] for n, _, _ in SITES]).mean(axis=1)
    cols["installed_capacity_mwp"] = df["installed_capacity_mwp"].to_numpy(dtype=float)

    doy = mid.dayofyear.to_numpy()
    ang = 2 * np.pi * doy / 365.25
    cols["doy_sin"] = np.sin(ang)
    cols["doy_cos"] = np.cos(ang)
    cols["dark"] = (ghi_mat.sum(axis=1) <= 0.0).astype(np.float32)
    return pd.DataFrame(cols, index=df.index)

def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))

def month_halfhour_prediction(train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    tr = train.copy()
    tr["cf"] = tr["generation_mw"] / tr["installed_capacity_mwp"]
    tr["month"] = tr["dt"].dt.month
    tr["slot"] = tr["dt"].dt.hour * 2 + tr["dt"].dt.minute // 30
    table = tr.groupby(["month", "slot"])["cf"].mean()
    month = target["dt"].dt.month
    slot = target["dt"].dt.hour * 2 + target["dt"].dt.minute // 30
    keys = pd.MultiIndex.from_arrays([month, slot])
    cf = table.reindex(keys).to_numpy()
    cf = np.where(np.isnan(cf), tr["cf"].mean(), cf)
    return cf * target["installed_capacity_mwp"].to_numpy()

def physical_scale_prediction(train: pd.DataFrame, feat_train: pd.DataFrame, feat_target: pd.DataFrame) -> np.ndarray:
    ghi = feat_train["ghi_mean"].to_numpy()
    cap = train["installed_capacity_mwp"].to_numpy()
    gen = train["generation_mw"].to_numpy()
    mask = ghi > 20.0
    scale = np.median(gen[mask] / (cap[mask] * ghi[mask] / 1000.0))
    pred = feat_target["installed_capacity_mwp"].to_numpy() * feat_target["ghi_mean"].to_numpy() / 1000.0 * scale
    return np.clip(pred, 0.0, None)

def generation_from_cf(cf: np.ndarray, frame: pd.DataFrame, features: pd.DataFrame) -> np.ndarray:
    pred = np.clip(cf, 0.0, 1.0) * frame["installed_capacity_mwp"].to_numpy()
    pred = np.where(features["dark"].to_numpy() > 0.5, 0.0, pred)
    return pred

def add_neighbor_hours(ordered: pd.DataFrame, prepend: pd.DataFrame | None = None) -> pd.DataFrame:
    source = ordered if prepend is None else pd.concat([prepend, ordered], ignore_index=True)
    offset = 0 if prepend is None else len(prepend)
    out = ordered.reset_index(drop=True).copy()
    for col in NEIGHBOR_COLS:
        series = source[col]
        out[f"{col}_m1h"] = series.shift(2).bfill().iloc[offset:].to_numpy()
        out[f"{col}_p1h"] = series.shift(-2).ffill().iloc[offset:].to_numpy()
    out["ghi_ramp"] = out["ghi_mean_p1h"] - out["ghi_mean_m1h"]
    return out

def model_matrix(features: pd.DataFrame) -> pd.DataFrame:
    return features

def fit_lgbm(x_fit, y_fit, w_fit, x_eval, y_eval, w_eval, seed: int, n_estimators: int | None = None):
    params = dict(LGB_PARAMS)
    params["random_state"] = seed
    if n_estimators is not None:
        params["n_estimators"] = n_estimators
    model = lgb.LGBMRegressor(**params)
    if x_eval is None:
        model.fit(x_fit, y_fit, sample_weight=w_fit)
        model._predict_rounds = None
    else:
        model.fit(
            x_fit,
            y_fit,
            sample_weight=w_fit,
            eval_X=x_eval,
            eval_y=y_eval,
            eval_sample_weight=[w_eval],
            eval_metric="l1",
            callbacks=[
                lgb.early_stopping(100, verbose=False),
                lgb.log_evaluation(0),
            ],
        )
        model._predict_rounds = int(model.best_iteration_)
    return model

def ensemble_predict(models, frame: pd.DataFrame) -> np.ndarray:
    matrix = model_matrix(frame)
    preds = []
    for model in models:
        rounds = model._predict_rounds
        if rounds:
            preds.append(model.predict(matrix, num_iteration=rounds))
        else:
            preds.append(model.predict(matrix))
    return np.mean(preds, axis=0)

def main():
    check_solar_geometry()
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    train["dt"] = pd.to_datetime(train["datetime_utc"], utc=True)
    test["dt"] = pd.to_datetime(test["datetime_utc"], utc=True)
    train = train.sort_values("dt").reset_index(drop=True)
    test_order = test.copy()

    print("building features...")
    x_train = add_neighbor_hours(make_features(train))
    test_by_time = test_order.sort_values("dt")
    x_test_by_time = add_neighbor_hours(
        make_features(test_by_time),
        prepend=x_train.iloc[-4:],
    )
    x_test = x_test_by_time.copy()
    x_test.index = test_by_time.index.to_numpy()
    x_test = x_test.sort_index()
    if not np.allclose(
        x_test["installed_capacity_mwp"].to_numpy(),
        test_order["installed_capacity_mwp"].to_numpy(),
    ):
        raise RuntimeError("test feature rows are not in submission order")
    y_cf = train["generation_mw"] / train["installed_capacity_mwp"]
    weights = train["installed_capacity_mwp"].to_numpy()

    hold = (train["dt"] >= HOLDOUT_START).to_numpy()
    pre = ~hold
    es_start = HOLDOUT_START - pd.Timedelta(days=EARLY_STOP_DAYS)
    fit_mask = (train["dt"] < es_start).to_numpy()
    es_mask = pre & ~fit_mask

    clim = month_halfhour_prediction(train.loc[pre], train.loc[hold])
    phys = physical_scale_prediction(train.loc[pre], x_train.loc[pre], x_train.loc[hold])
    y_hold = train.loc[hold, "generation_mw"].to_numpy()
    print(f"holdout month-halfhour climatology MAE {mae(y_hold, clim):.2f} MW")
    print(f"holdout single-scale GHI MAE          {mae(y_hold, phys):.2f} MW")

    print(f"holdout refit ensemble, seeds {SEEDS}...")
    hold_preds = []
    matrix = model_matrix(x_train)
    for seed in SEEDS:
        selector = fit_lgbm(
            matrix.loc[fit_mask],
            y_cf.loc[fit_mask],
            weights[fit_mask],
            matrix.loc[es_mask],
            y_cf.loc[es_mask],
            weights[es_mask],
            seed,
        )
        rounds = max(int(selector._predict_rounds), 50)
        seen = fit_mask | es_mask
        refit = fit_lgbm(matrix.loc[seen], y_cf.loc[seen], weights[seen], None, None, None, seed, n_estimators=rounds)
        pred_cf = refit.predict(matrix.loc[hold])
        hold_preds.append(generation_from_cf(pred_cf, train.loc[hold], x_train.loc[hold]))
        print(f"  seed {seed} rounds {rounds}")
    hold_pred = np.mean(hold_preds, axis=0)
    print(f"holdout ensemble MAE                   {mae(y_hold, hold_pred):.2f} MW")
    day = x_train.loc[hold, "dark"].to_numpy() < 0.5
    print(f"  daytime MAE {mae(y_hold[day], hold_pred[day]):.2f}  night MAE {mae(y_hold[~day], hold_pred[~day]):.2f}")

    final_es_start = train["dt"].max() - pd.Timedelta(days=EARLY_STOP_DAYS)
    final_fit = (train["dt"] < final_es_start).to_numpy()
    final_es = ~final_fit
    print("refitting on all train...")
    final_models = []
    matrix = model_matrix(x_train)
    for seed in SEEDS:
        selector = fit_lgbm(
            matrix.loc[final_fit],
            y_cf.loc[final_fit],
            weights[final_fit],
            matrix.loc[final_es],
            y_cf.loc[final_es],
            weights[final_es],
            seed,
        )
        rounds = max(int(selector.best_iteration_), 50)
        final_models.append(
            fit_lgbm(matrix, y_cf, weights, None, None, None, seed, n_estimators=rounds)
        )
        print(f"  seed {seed} rounds {rounds}")
    test_cf = ensemble_predict(final_models, x_test)
    test_pred = generation_from_cf(test_cf, test_order, x_test)

    submission = pd.DataFrame({"id": test_order["id"], "generation_mw": np.round(test_pred, 4)})
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"wrote {SUBMISSION_PATH}  rows {len(submission)}")
    print(
        "test pred MW  "
        f"mean {test_pred.mean():.1f}  max {test_pred.max():.1f}  "
        f"zeros {(test_pred == 0).mean():.3f}"
    )

if __name__ == "__main__":
    main()
