"""Solar position geometry and UK station coordinates for Solar Britain v2."""
from __future__ import annotations

import numpy as np
import pandas as pd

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


def solar_geometry(times: pd.DatetimeIndex, lat: float, lon: float):
    """Compute solar elevation (deg), cos(zenith), and azimuth (deg, south=0) for UTC timestamps."""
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
