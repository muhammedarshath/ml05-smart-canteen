"""Shared config + helpers for ML-05 Smart Canteen Food Waste Planner."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
SEED = 42

# ---- COST MATRIX (edit these for YOUR team-specific variant) -------------
# unit_cost: cost to make one unit (Rs) | price: selling price (Rs)
# shelf_life_days: 1 = cannot be served next day (full waste if unsold)
# shortage_penalty: extra loss per unmet customer (goodwill) on top of lost margin
# max_prep: hard cap (kitchen capacity / food-safety holding limit)
ITEMS = {
    "I1": dict(name="Veg Thali",   base=95, unit_cost=38, price=60, shelf_life_days=1, shortage_penalty=10, max_prep=220),
    "I2": dict(name="Samosa",      base=140, unit_cost=6,  price=12, shelf_life_days=1, shortage_penalty=3,  max_prep=320),
    "I3": dict(name="Masala Dosa", base=70, unit_cost=22, price=45, shelf_life_days=1, shortage_penalty=8,  max_prep=160),
    "I4": dict(name="Tea",         base=180, unit_cost=4,  price=10, shelf_life_days=1, shortage_penalty=2,  max_prep=400),
    "I5": dict(name="Packed Biscuits", base=50, unit_cost=8, price=12, shelf_life_days=30, shortage_penalty=1, max_prep=120),
}
SALVAGE_FRAC_LONG_SHELF = 0.9   # unsold long-shelf-life items keep 90% of cost value
PRICE_BAND = {"I1": "mid", "I2": "low", "I3": "mid", "I4": "low", "I5": "low"}


def cost_params(item_id, shortage_mult=1.0, shortage_override=None):
    p = ITEMS[item_id]
    pen = p["shortage_penalty"] * shortage_mult if shortage_override is None else shortage_override
    cu = (p["price"] - p["unit_cost"]) + pen           # cost of one unit SHORT
    salvage = SALVAGE_FRAC_LONG_SHELF * p["unit_cost"] if p["shelf_life_days"] > 1 else 0.0
    co = p["unit_cost"] - salvage                        # cost of one unit EXTRA
    return cu, co


def load_clean():
    """Load raw log (never modified) -> cleaned frame with derived columns."""
    df = pd.read_csv(DATA / "canteen_log_raw.csv", parse_dates=["service_date"])
    df = df.copy()
    df["censored"] = ((df["leftover_units"] == 0) & (df["units_sold"] > 0)).astype(int)
    corr = DATA / "manual_corrections.csv"          # NFR-03 manual closure correction
    if corr.exists():
        c = pd.read_csv(corr, parse_dates=["service_date"])
        df = df[~df["service_date"].isin(c.loc[c["action"] == "exclude", "service_date"])]
    return df.sort_values(["service_date", "item_id"]).reset_index(drop=True)


def add_features(df):
    """Features only use information known BEFORE service (no leakage)."""
    df = df.sort_values(["item_id", "service_date"]).copy()
    g = df.groupby("item_id")["units_sold"]
    df["lag7_sold"] = g.shift(6)  # same weekday last week (6-day week)
    df["roll7_mean"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
    df["dow"] = df["service_date"].dt.dayofweek
    df["is_exam"] = (df["day_type"] == "exam").astype(int)
    df["rain_flag"] = df.get("rain_flag", 0)
    df["roll7_mean"] = df["roll7_mean"].fillna(df.groupby("item_id")["units_sold"].transform("mean"))
    df["lag7_sold"] = df["lag7_sold"].fillna(df["roll7_mean"])
    return df.sort_values(["service_date", "item_id"]).reset_index(drop=True)


FEATS_NUM = ["dow", "is_exam", "event_flag", "rain_flag", "roll7_mean", "lag7_sold"]


def design_matrix(df):
    X = df[FEATS_NUM].copy()
    for i in ITEMS:
        X[f"item_{i}"] = (df["item_id"] == i).astype(int)
    return X
