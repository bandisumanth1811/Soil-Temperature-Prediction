# -*- coding: utf-8 -*-
"""Prediction logic of the app (no Streamlit code here, so it can be tested on its own)."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from joblib import load

APP = Path(__file__).resolve().parent
INFO = json.loads((APP / "model_info.json").read_text(encoding="utf-8"))
REGIONS = INFO["regions"]                                   # 'ny', 'tx'
CONFIG_LABEL = {"baseline": "Today's weather only", "7day": "With the past 7 days", "15day": "With the past 15 days"}


# ---------------------------------------------------------------- unit conversion (the models work in °C and mm)
def to_celsius(v, unit): return (v - 32.0) * 5.0 / 9.0 if unit == "°F" else float(v)
def from_celsius(c, unit): return c * 9.0 / 5.0 + 32.0 if unit == "°F" else float(c)
def to_mm(v, unit): return v * 25.4 if unit == "in" else float(v)
def from_mm(mm, unit): return mm / 25.4 if unit == "in" else float(mm)


# ---------------------------------------------------------------- models
@lru_cache(maxsize=None)
def _ny_model(cfg): return load(APP / "models" / REGIONS["ny"]["configs"][cfg]["file"])
@lru_cache(maxsize=None)
def _tx_weights(cfg):
    z = np.load(APP / "models" / REGIONS["tx"]["configs"][cfg]["file"]); return {k: z[k] for k in z.files}


def build_x(cfg, air_c, precip_mm, doy, hist_air_c=None, hist_precip_mm=None):
    """Feature vector in the exact order used for training: air temperature, precipitation, day of year [, mean air temperature, precipitation sum]."""
    x = [air_c, precip_mm, float(doy)]
    if cfg != "baseline":
        if hist_air_c is None or hist_precip_mm is None: raise ValueError("recent-weather inputs are required for the 7-day and 15-day models")
        x += [hist_air_c, hist_precip_mm]
    return np.array([x], dtype=float)


def predict(region, cfg, x):
    """Soil temperature (°C) at the region's depths for one feature row."""
    if region == "ny": return np.asarray(_ny_model(cfg).predict(x))[0]
    w = _tx_weights(cfg); h = np.maximum(((x - w["x_mean"]) / w["x_std"]) @ w["W1"].T + w["b1"], 0); h = np.maximum(h @ w["W2"].T + w["b2"], 0)
    return ((h @ w["W3"].T + w["b3"]) * w["y_std"] + w["y_mean"])[0]


def depths(region): return REGIONS[region]["depths"]
def typical_error(region, cfg): return REGIONS[region]["configs"][cfg]["typical_error"]


# ---------------------------------------------------------------- range check against the training data
def range_warnings(region, cfg, values, air_unit="°C", rain_unit="mm"):
    """values: dict feature -> value in °C / mm / day-of-year.  Returns plain-language warnings for inputs outside the training range."""
    rng = REGIONS[region]["configs"][cfg]["ranges"]; name = REGIONS[region]["name"]; out = []
    label = {"Air_Temp_C": "Today's air temperature", "Precipitation_mm": "Today's rainfall", "Air_Temp_7d_Mean": "The 7-day average air temperature", "Air_Temp_15d_Mean": "The 15-day average air temperature",
             "Precipitation_7d_Sum": "The 7-day rainfall total", "Precipitation_15d_Sum": "The 15-day rainfall total"}
    for k, v in values.items():
        if k not in rng or k == "DOY": continue
        lo, hi = rng[k]
        if v < lo - 1e-9 or v > hi + 1e-9:
            if "Air" in k: a, b, vv, u = from_celsius(lo, air_unit), from_celsius(hi, air_unit), from_celsius(v, air_unit), air_unit; fmt = "{:.1f}"
            else: a, b, vv, u = from_mm(lo, rain_unit), from_mm(hi, rain_unit), from_mm(v, rain_unit), rain_unit; fmt = "{:.1f}" if rain_unit == "mm" else "{:.2f}"
            out.append(f"{label[k]} ({fmt.format(vv)} {u}) is outside the range the {name} model was trained on ({fmt.format(a)} to {fmt.format(b)} {u}). The estimate may be unreliable.")
    return out
