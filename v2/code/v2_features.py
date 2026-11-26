"""v2 Physics-Aligned, Fleet-Weighted, Spatio-Temporal Feature Engineering for Solar Britain.

Key domain improvements over v1 (solar_baseline.py):
1. Correct period-ending timestamp alignment: row t covers [t-30m, t] (midpoint t-15m).
   - :00 rows align to weather hour H-1 ([H-1:30, H:00]); :30 rows align to weather hour H ([H:00, H:30]).
   - Zero-leakage dark mask: both H-1 and H have zero clearsky (0 false-zero rows across all 61,296 train rows).
2. Sub-hourly smooth interpolation for kt, cloud, temp, wind, rh at t_mid.
3. PV Physics: Erbs diffuse-direct separation -> 32 deg South POA + 25 deg East/West POA + Clearsky POA
   + Faiman cell temperature thermal derating.
4. Leak-free NNLS UK solar fleet spatial weighting (learned strictly on training fold daytime rows).
5. Multi-horizon temporal lags/leads (-2h..+2h, 3h rolling mean/std, ramp, curvature) + daily & multi-day synoptic context.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from solar_geometry import SITES, SOUTH, NORTH, solar_geometry

INDEP_SITES = [s for s in SITES if s[0] != "cardiff"]
EAST = ["london", "norwich"]
WEST = ["bristol", "plymouth", "cardiff", "glasgow", "edinburgh"]


def build_base_v2_features(raw: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict[str, np.ndarray]]:
    """Build target-free v2 features, zero-leakage dark mask, and per-site matrices for fleet weighting."""
    n = len(raw)
    dt = raw["dt"]
    is_00 = (dt.dt.minute == 0).to_numpy()
    mid = pd.DatetimeIndex(dt - pd.Timedelta(minutes=15))
    partner_shift = np.where(is_00, -45, 15)
    partner = pd.DatetimeIndex(dt + pd.to_timedelta(partner_shift, unit="m"))

    cols: dict[str, np.ndarray] = {}

    def get_hourly_aligned(s: pd.Series, hour_offset: int = 0) -> np.ndarray:
        s00 = s.shift(2 - 2 * hour_offset).bfill().ffill().to_numpy(dtype=np.float64)
        s30 = s.shift(-2 * hour_offset).bfill().ffill().to_numpy(dtype=np.float64)
        return np.where(is_00, s00, s30)

    def interp_hourly_center(s: pd.Series) -> np.ndarray:
        prev_h = s.shift(2).bfill().to_numpy(dtype=np.float64)
        curr_h = s.to_numpy(dtype=np.float64)
        return np.where(is_00, 0.75 * prev_h + 0.25 * curr_h, 0.25 * prev_h + 0.75 * curr_h)

    def interp_hourly_inst(s: pd.Series) -> np.ndarray:
        prev_h = s.shift(2).bfill().to_numpy(dtype=np.float64)
        curr_h = s.to_numpy(dtype=np.float64)
        next_h = s.shift(-2).ffill().to_numpy(dtype=np.float64)
        return np.where(is_00, 0.25 * prev_h + 0.75 * curr_h, 0.75 * curr_h + 0.25 * next_h)

    ghi_hh_list, poa_list, poa_eff_list, poa_clr_list, kt_list, cosz_list = [], [], [], [], [], []
    poa_east_list, poa_west_list = [], []
    clr_aligned_sum = np.zeros(n, dtype=np.float64)
    clr_curr_sum = np.zeros(n, dtype=np.float64)

    tilt_s = np.deg2rad(32.0)
    cos_ts, sin_ts = np.cos(tilt_s), np.sin(tilt_s)
    tilt_ew = np.deg2rad(25.0)
    cos_tew, sin_tew = np.cos(tilt_ew), np.sin(tilt_ew)

    indep_poa_eff: dict[str, np.ndarray] = {}
    indep_poa_clr: dict[str, np.ndarray] = {}
    indep_ghi_hh: dict[str, np.ndarray] = {}
    indep_kt: dict[str, np.ndarray] = {}
    indep_cloud: dict[str, np.ndarray] = {}
    indep_temp: dict[str, np.ndarray] = {}
    indep_wind: dict[str, np.ndarray] = {}
    indep_kt_raw_list: list[np.ndarray] = []

    for name, lat, lon in SITES:
        elev_mid, cos_mid, az_mid = solar_geometry(mid, lat, lon)
        _, cos_part, _ = solar_geometry(partner, lat, lon)
        up_mid = np.clip(cos_mid, 0.0, None)
        up_part = np.clip(cos_part, 0.0, None)
        denom = up_mid + up_part
        share = np.divide(up_mid, denom, out=np.full(n, 0.5), where=denom > 1e-6)

        ghi_al = get_hourly_aligned(raw[f"{name}_ghi"], 0)
        clr_al = get_hourly_aligned(raw[f"{name}_clearsky"], 0)
        clr_curr = raw[f"{name}_clearsky"].to_numpy(dtype=np.float64)
        clr_aligned_sum += clr_al
        clr_curr_sum += clr_curr

        ghi_slot = ghi_al * share * 2.0
        clr_slot = clr_al * share * 2.0
        kt_al = np.clip(np.divide(ghi_al, clr_al, out=np.zeros(n), where=clr_al > 5.0), 0.0, 1.5)

        kt_raw_s = (
            raw[f"{name}_ghi"]
            .div(raw[f"{name}_clearsky"].where(raw[f"{name}_clearsky"] > 5.0))
            .fillna(0.0)
            .clip(0.0, 1.5)
        )
        kt_interp = interp_hourly_center(kt_raw_s)
        ghi_interp = clr_slot * kt_interp

        # Erbs diffuse fraction decomposition
        kt_e = np.clip(kt_al * 0.75, 0.0, 1.0)
        df_erbs = np.where(
            kt_e <= 0.22,
            1.0 - 0.09 * kt_e,
            np.where(
                kt_e <= 0.80,
                0.9511 - 0.1604 * kt_e + 4.388 * kt_e**2 - 16.638 * kt_e**3 + 12.336 * kt_e**4,
                0.165,
            ),
        )
        df_erbs = np.clip(df_erbs, 0.1, 1.0)
        dhi = ghi_slot * df_erbs
        dni = np.clip(
            np.divide(ghi_slot - dhi, np.maximum(up_mid, 0.08), out=np.zeros(n), where=up_mid > 0.02),
            0.0,
            1100.0,
        )

        az_rad = np.deg2rad(az_mid)
        sin_z = np.sqrt(np.clip(1.0 - up_mid**2, 0.0, 1.0))
        cos_aoi_s = np.clip(up_mid * cos_ts + sin_z * sin_ts * np.cos(az_rad), 0.0, None)
        poa = np.where(
            up_mid > 0.0,
            dni * cos_aoi_s + dhi * (1.0 + cos_ts) * 0.5 + ghi_slot * 0.1 * (1.0 - cos_ts),
            0.0,
        )

        # Clearsky POA (typical clear-sky diffuse fraction ~0.165)
        dhi_c = clr_slot * 0.165
        dni_c = np.clip(
            np.divide(clr_slot - dhi_c, np.maximum(up_mid, 0.08), out=np.zeros(n), where=up_mid > 0.02),
            0.0,
            1100.0,
        )
        poa_clr = np.where(
            up_mid > 0.0,
            dni_c * cos_aoi_s + dhi_c * (1.0 + cos_ts) * 0.5 + clr_slot * 0.1 * (1.0 - cos_ts),
            0.0,
        )

        # East/West 25 deg rooftop POA
        cos_aoi_e = np.clip(up_mid * cos_tew + sin_z * sin_tew * np.cos(az_rad + np.pi / 2), 0.0, None)
        cos_aoi_w = np.clip(up_mid * cos_tew + sin_z * sin_tew * np.cos(az_rad - np.pi / 2), 0.0, None)
        poa_e = np.where(up_mid > 0.0, dni * cos_aoi_e + dhi * (1.0 + cos_tew) * 0.5, 0.0)
        poa_w = np.where(up_mid > 0.0, dni * cos_aoi_w + dhi * (1.0 + cos_tew) * 0.5, 0.0)
        poa_east_list.append(poa_e)
        poa_west_list.append(poa_w)

        temp_i = interp_hourly_inst(raw[f"{name}_temp_c"])
        wind_i = interp_hourly_inst(raw[f"{name}_wind_ms"])
        cloud_i = interp_hourly_inst(raw[f"{name}_cloud_pct"])
        rh_i = interp_hourly_inst(raw[f"{name}_rh_pct"])

        # Faiman cell temperature model & thermal derating
        t_cell = temp_i + poa / (25.0 + 6.84 * np.maximum(wind_i, 0.0))
        derate = np.clip(1.0 - 0.004 * (t_cell - 25.0), 0.65, 1.15)
        poa_eff = poa * derate

        ghi_hh_list.append(ghi_slot)
        poa_list.append(poa)
        poa_eff_list.append(poa_eff)
        poa_clr_list.append(poa_clr)
        kt_list.append(kt_al)
        cosz_list.append(up_mid)

        if name != "cardiff":
            indep_poa_eff[name] = poa_eff
            indep_poa_clr[name] = poa_clr
            indep_ghi_hh[name] = ghi_slot
            indep_kt[name] = kt_interp
            indep_cloud[name] = cloud_i
            indep_temp[name] = temp_i
            indep_wind[name] = wind_i
            indep_kt_raw_list.append(kt_al)

            cols[f"{name}_ghi_hh"] = ghi_slot
            cols[f"{name}_ghi_interp"] = ghi_interp
            cols[f"{name}_poa_eff"] = poa_eff
            cols[f"{name}_kt"] = kt_al
            cols[f"{name}_kt_interp"] = kt_interp
            cols[f"{name}_cloud"] = cloud_i
            cols[f"{name}_ghi_m1h"] = get_hourly_aligned(raw[f"{name}_ghi"], -1)
            cols[f"{name}_ghi_p1h"] = get_hourly_aligned(raw[f"{name}_ghi"], +1)
            cols[f"{name}_kt_m1h"] = get_hourly_aligned(kt_raw_s, -1)
            cols[f"{name}_kt_p1h"] = get_hourly_aligned(kt_raw_s, +1)
            cols[f"{name}_cloud_m1h"] = get_hourly_aligned(raw[f"{name}_cloud_pct"], -1)
            cols[f"{name}_cloud_p1h"] = get_hourly_aligned(raw[f"{name}_cloud_pct"], +1)

        cols[f"{name}_temp"] = temp_i
        cols[f"{name}_wind"] = wind_i
        cols[f"{name}_rh"] = rh_i
        cols[f"{name}_sin_elev"] = up_mid

        if name == "birmingham":
            cols["az_sin"] = np.sin(az_rad)
            cols["az_cos"] = np.cos(az_rad)
            cols["elev_bham"] = elev_mid

    ghi_mat = np.column_stack(ghi_hh_list)
    poa_mat = np.column_stack(poa_list)
    poa_eff_mat = np.column_stack(poa_eff_list)
    poa_clr_mat = np.column_stack(poa_clr_list)
    kt_mat = np.column_stack(kt_list)
    cosz_mat = np.column_stack(cosz_list)

    south_idx = [i for i, (nm, _, _) in enumerate(SITES) if nm in SOUTH]
    north_idx = [i for i, (nm, _, _) in enumerate(SITES) if nm in NORTH]
    east_idx = [i for i, (nm, _, _) in enumerate(SITES) if nm in EAST]
    west_idx = [i for i, (nm, _, _) in enumerate(SITES) if nm in WEST]

    cols["ghi_mean"] = ghi_mat.mean(axis=1)
    cols["ghi_std"] = ghi_mat.std(axis=1)
    cols["ghi_max"] = ghi_mat.max(axis=1)
    cols["ghi_south"] = ghi_mat[:, south_idx].mean(axis=1)
    cols["ghi_north"] = ghi_mat[:, north_idx].mean(axis=1)
    cols["ghi_east"] = ghi_mat[:, east_idx].mean(axis=1)
    cols["ghi_west"] = ghi_mat[:, west_idx].mean(axis=1)
    cols["ghi_ew_diff"] = cols["ghi_east"] - cols["ghi_west"]
    cols["ghi_ns_diff"] = cols["ghi_south"] - cols["ghi_north"]

    cols["poa_mean"] = poa_mat.mean(axis=1)
    cols["poa_clr_mean"] = poa_clr_mat.mean(axis=1)
    cols["poa_eff_mean"] = poa_eff_mat.mean(axis=1)
    cols["poa_eff_south"] = poa_eff_mat[:, south_idx].mean(axis=1)
    cols["poa_eff_north"] = poa_eff_mat[:, north_idx].mean(axis=1)
    cols["poa_eff_std"] = poa_eff_mat.std(axis=1)
    cols["poa_east_mean"] = np.column_stack(poa_east_list).mean(axis=1)
    cols["poa_west_mean"] = np.column_stack(poa_west_list).mean(axis=1)

    cols["kt_mean"] = kt_mat.mean(axis=1)
    cols["kt_std"] = kt_mat.std(axis=1)
    cols["sin_elev_mean"] = cosz_mat.mean(axis=1)
    cols["cloud_mean"] = np.mean([cols[f"{nm}_cloud"] for nm, _, _ in INDEP_SITES], axis=0)
    cols["cloud_std"] = np.std([cols[f"{nm}_cloud"] for nm, _, _ in INDEP_SITES], axis=0)
    cols["temp_mean"] = np.mean([cols[f"{nm}_temp"] for nm, _, _ in SITES], axis=0)
    cols["wind_mean"] = np.mean([cols[f"{nm}_wind"] for nm, _, _ in SITES], axis=0)
    cols["rh_mean"] = np.mean([cols[f"{nm}_rh"] for nm, _, _ in SITES], axis=0)

    # Cross-site kt weather dynamics
    kdf = pd.DataFrame(np.column_stack(indep_kt_raw_list))
    k_prev = kdf.shift(2).bfill()
    k_next = kdf.shift(-2).ffill()
    cols["site_kt_abs_change_mean"] = (kdf - k_prev).abs().mean(axis=1).to_numpy()
    cols["site_kt_curvature_mean"] = (2 * kdf - k_prev - k_next).abs().mean(axis=1).to_numpy()

    # Temporal lags & leads on key national aggregates
    df_tmp = pd.DataFrame({
        "ghi_mean": cols["ghi_mean"],
        "poa_eff_mean": cols["poa_eff_mean"],
        "poa_eff_south": cols["poa_eff_south"],
        "kt_mean": cols["kt_mean"],
        "cloud_mean": cols["cloud_mean"],
    })
    for col in ["ghi_mean", "poa_eff_mean", "poa_eff_south", "kt_mean", "cloud_mean"]:
        s = df_tmp[col]
        for step, tag in [(4, "m2h"), (2, "m1h"), (1, "m30"), (-1, "p30"), (-2, "p1h"), (-4, "p2h")]:
            cols[f"{col}_{tag}"] = s.shift(step).bfill().ffill().to_numpy()
        cols[f"{col}_roll3h_mean"] = s.rolling(7, center=True, min_periods=1).mean().to_numpy()
        cols[f"{col}_roll3h_std"] = s.rolling(7, center=True, min_periods=1).std().fillna(0.0).to_numpy()

    cols["poa_ramp_1h"] = cols["poa_eff_mean_p1h"] - cols["poa_eff_mean_m1h"]

    # Daily context (grouped by UTC date)
    dates = dt.dt.floor("D")
    for cname in ["poa_eff_mean", "kt_mean", "cloud_mean", "temp_mean"]:
        s = pd.Series(cols[cname])
        d_mean = s.groupby(dates).transform("mean").to_numpy()
        d_max = s.groupby(dates).transform("max").to_numpy()
        cols[f"{cname}_day_mean"] = d_mean
        cols[f"{cname}_day_max"] = d_max
    # Prev/next day synoptic weather regime
    cols["kt_day_mean_prev"] = pd.Series(cols["kt_mean_day_mean"]).shift(48).bfill().to_numpy()
    cols["kt_day_mean_next"] = pd.Series(cols["kt_mean_day_mean"]).shift(-48).ffill().to_numpy()

    # Calendar & solar clock
    doy = mid.dayofyear.to_numpy()
    ang = 2 * np.pi * doy / 365.25
    cols["doy_sin"] = np.sin(ang)
    cols["doy_cos"] = np.cos(ang)
    cols["doy_sin2"] = np.sin(2 * ang)
    cols["doy_cos2"] = np.cos(2 * ang)
    cols["half_hour_slot"] = (dt.dt.hour * 2 + dt.dt.minute // 30).to_numpy(dtype=np.float64)
    cols["is_00"] = is_00.astype(np.float64)
    cols["installed_capacity_mwp"] = raw["installed_capacity_mwp"].to_numpy(dtype=np.float64)

    # Zero-leakage dark mask
    dark = (clr_aligned_sum <= 0.0) & (clr_curr_sum <= 0.0)
    cols["dark"] = dark.astype(np.float64)

    feat = pd.DataFrame(cols, index=raw.index)
    site_mats = dict(
        poa_eff=np.column_stack([indep_poa_eff[nm] for nm, _, _ in INDEP_SITES]),
        poa_clr=np.column_stack([indep_poa_clr[nm] for nm, _, _ in INDEP_SITES]),
        ghi_hh=np.column_stack([indep_ghi_hh[nm] for nm, _, _ in INDEP_SITES]),
        kt=np.column_stack([indep_kt[nm] for nm, _, _ in INDEP_SITES]),
        cloud=np.column_stack([indep_cloud[nm] for nm, _, _ in INDEP_SITES]),
        temp=np.column_stack([indep_temp[nm] for nm, _, _ in INDEP_SITES]),
        wind=np.column_stack([indep_wind[nm] for nm, _, _ in INDEP_SITES]),
    )
    return feat, dark, site_mats


def fit_fleet_weights(site_mats: dict[str, np.ndarray], fit_mask: np.ndarray, y_cf: np.ndarray) -> dict[str, np.ndarray]:
    """Fit non-negative UK solar fleet spatial weights strictly on fit_mask (training daytime rows)."""
    w_poa, _ = nnls(site_mats["poa_eff"][fit_mask] / 1000.0, y_cf[fit_mask])
    w_ghi, _ = nnls(site_mats["ghi_hh"][fit_mask] / 1000.0, y_cf[fit_mask])
    w_norm = w_poa / (w_poa.sum() + 1e-12)
    return dict(w_poa=w_poa, w_ghi=w_ghi, w_norm=w_norm)


def apply_fleet_features(
    X: pd.DataFrame,
    dt: pd.Series,
    site_mats: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Append leak-free fleet-weighted physical aggregates, lags, and daily context."""
    w_poa = weights["w_poa"]
    w_ghi = weights["w_ghi"]
    w_norm = weights["w_norm"]

    extra: dict[str, np.ndarray] = {}
    poa_fleet = site_mats["poa_eff"] @ w_norm
    poa_clr_fleet = site_mats["poa_clr"] @ w_norm
    ghi_fleet = site_mats["ghi_hh"] @ w_norm
    kt_fleet = site_mats["kt"] @ w_norm
    cloud_fleet = site_mats["cloud"] @ w_norm
    temp_fleet = site_mats["temp"] @ w_norm
    wind_fleet = site_mats["wind"] @ w_norm

    extra["phys_cf_nnls"] = (site_mats["poa_eff"] / 1000.0) @ w_poa
    extra["phys_cf_ghi"] = (site_mats["ghi_hh"] / 1000.0) @ w_ghi
    extra["poa_fleet"] = poa_fleet
    extra["poa_clr_fleet"] = poa_clr_fleet
    extra["ghi_fleet"] = ghi_fleet
    extra["kt_fleet"] = kt_fleet
    extra["cloud_fleet"] = cloud_fleet
    extra["temp_fleet"] = temp_fleet
    extra["wind_fleet"] = wind_fleet

    for name, arr in [("poa_fleet", poa_fleet), ("kt_fleet", kt_fleet), ("cloud_fleet", cloud_fleet)]:
        s = pd.Series(arr, index=X.index)
        for step, tag in [(4, "m2h"), (2, "m1h"), (1, "m30"), (-1, "p30"), (-2, "p1h"), (-4, "p2h")]:
            extra[f"{name}_{tag}"] = s.shift(step).bfill().ffill().to_numpy()
        extra[f"{name}_roll3h_mean"] = s.rolling(7, center=True, min_periods=1).mean().to_numpy()
        extra[f"{name}_roll3h_std"] = s.rolling(7, center=True, min_periods=1).std().fillna(0.0).to_numpy()

    extra["poa_fleet_ramp"] = extra["poa_fleet_p1h"] - extra["poa_fleet_m1h"]
    extra["poa_fleet_curv"] = 2.0 * poa_fleet - extra["poa_fleet_m1h"] - extra["poa_fleet_p1h"]

    # Daily context on fleet-weighted aggregates
    dates = dt.dt.floor("D")
    for cname, arr in [("poa_fleet", poa_fleet), ("kt_fleet", kt_fleet), ("cloud_fleet", cloud_fleet)]:
        s = pd.Series(arr, index=X.index)
        d_mean = s.groupby(dates).transform("mean").to_numpy()
        d_max = s.groupby(dates).transform("max").to_numpy()
        extra[f"{cname}_day_mean"] = d_mean
        extra[f"{cname}_day_max"] = d_max
    extra["poa_fleet_ratio_daymax"] = np.divide(
        poa_fleet, extra["poa_fleet_day_max"], out=np.zeros_like(poa_fleet), where=extra["poa_fleet_day_max"] > 10.0
    )

    return pd.concat([X, pd.DataFrame(extra, index=X.index)], axis=1)


def build_sequence_tensor(raw: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build compact per-timestep tensor [N, C] for PyTorch 1D-ResNet + BiGRU sequence model.
    Every timestep has aligned per-site (11 indep) physical & weather features + solar geometry + capacity.
    """
    n = len(raw)
    dt = raw["dt"]
    is_00 = (dt.dt.minute == 0).to_numpy()
    mid = pd.DatetimeIndex(dt - pd.Timedelta(minutes=15))
    partner_shift = np.where(is_00, -45, 15)
    partner = pd.DatetimeIndex(dt + pd.to_timedelta(partner_shift, unit="m"))

    def get_al(s: pd.Series) -> np.ndarray:
        return np.where(is_00, s.shift(2).bfill().to_numpy(dtype=np.float32), s.to_numpy(dtype=np.float32))

    def interp_inst(s: pd.Series) -> np.ndarray:
        p = s.shift(2).bfill().to_numpy(dtype=np.float32)
        c = s.to_numpy(dtype=np.float32)
        nx = s.shift(-2).ffill().to_numpy(dtype=np.float32)
        return np.where(is_00, 0.25 * p + 0.75 * c, 0.75 * c + 0.25 * nx)

    feats = []
    clr_al_sum = np.zeros(n, dtype=np.float32)
    clr_cu_sum = np.zeros(n, dtype=np.float32)
    tilt_s = np.deg2rad(32.0)
    cos_ts, sin_ts = np.cos(tilt_s), np.sin(tilt_s)

    for name, lat, lon in SITES:
        _, cos_mid, az_mid = solar_geometry(mid, lat, lon)
        _, cos_part, _ = solar_geometry(partner, lat, lon)
        up_mid = np.clip(cos_mid, 0.0, None).astype(np.float32)
        up_part = np.clip(cos_part, 0.0, None).astype(np.float32)
        denom = up_mid + up_part
        share = np.divide(up_mid, denom, out=np.full(n, 0.5, dtype=np.float32), where=denom > 1e-6)

        ghi_al = get_al(raw[f"{name}_ghi"])
        clr_al = get_al(raw[f"{name}_clearsky"])
        clr_al_sum += clr_al
        clr_cu_sum += raw[f"{name}_clearsky"].to_numpy(dtype=np.float32)

        ghi_slot = ghi_al * share * 2.0
        clr_slot = clr_al * share * 2.0
        kt = np.clip(np.divide(ghi_al, clr_al, out=np.zeros(n, dtype=np.float32), where=clr_al > 5.0), 0.0, 1.5)

        kt_e = np.clip(kt * 0.75, 0.0, 1.0)
        df_erbs = np.clip(
            np.where(
                kt_e <= 0.22,
                1.0 - 0.09 * kt_e,
                np.where(kt_e <= 0.80, 0.9511 - 0.1604 * kt_e + 4.388 * kt_e**2 - 16.638 * kt_e**3 + 12.336 * kt_e**4, 0.165),
            ),
            0.1,
            1.0,
        ).astype(np.float32)
        dhi = ghi_slot * df_erbs
        dni = np.clip(np.divide(ghi_slot - dhi, np.maximum(up_mid, 0.08), out=np.zeros(n, dtype=np.float32), where=up_mid > 0.02), 0.0, 1100.0)
        az_rad = np.deg2rad(az_mid).astype(np.float32)
        sin_z = np.sqrt(np.clip(1.0 - up_mid**2, 0.0, 1.0))
        cos_aoi = np.clip(up_mid * cos_ts + sin_z * sin_ts * np.cos(az_rad), 0.0, None)
        poa = np.where(up_mid > 0.0, dni * cos_aoi + dhi * (1.0 + cos_ts) * 0.5 + ghi_slot * 0.1 * (1.0 - cos_ts), 0.0).astype(np.float32)

        temp_i = interp_inst(raw[f"{name}_temp_c"])
        wind_i = interp_inst(raw[f"{name}_wind_ms"])
        cloud_i = interp_inst(raw[f"{name}_cloud_pct"])
        rh_i = interp_inst(raw[f"{name}_rh_pct"])

        if name != "cardiff":
            feats.extend([
                ghi_slot / 1000.0,
                clr_slot / 1000.0,
                poa / 1000.0,
                kt,
                cloud_i / 100.0,
                up_mid,
            ])
        feats.extend([
            (temp_i - 10.0) / 10.0,
            wind_i / 10.0,
            rh_i / 100.0,
        ])
        if name == "birmingham":
            feats.extend([np.sin(az_rad), np.cos(az_rad)])

    doy = mid.dayofyear.to_numpy(dtype=np.float32)
    ang = 2.0 * np.pi * doy / 365.25
    slot = (dt.dt.hour * 2 + dt.dt.minute // 30).to_numpy(dtype=np.float32)
    slot_ang = 2.0 * np.pi * slot / 48.0
    feats.extend([
        np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang),
        np.sin(slot_ang), np.cos(slot_ang), np.sin(2 * slot_ang), np.cos(2 * slot_ang),
        is_00.astype(np.float32),
    ])

    dark = (clr_al_sum <= 0.0) & (clr_cu_sum <= 0.0)
    X_seq = np.column_stack(feats).astype(np.float32)
    return X_seq, dark
