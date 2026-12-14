"""T3 + FR-01 + CP-1: reconcile prepared = sold + leftover, find censored days, EDA plots."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *

raw = pd.read_csv(DATA / "canteen_log_raw.csv", parse_dates=["service_date"])
log = []
# --- FR-01 reconciliation ---
raw["gap"] = raw.units_prepared - raw.units_sold - raw.leftover_units
bad = raw[raw.gap != 0]
log.append(f"FR-01: rows={len(raw)}, reconciliation failures={len(bad)} (prepared != sold + leftover)")
log.append(f"Missing values per column: {raw.drop(columns=["gap"]).isna().sum().to_dict()}")
log.append(f"Duplicate (date,item) rows: {raw.duplicated(['service_date','item_id']).sum()}")
log.append(f"Dates sorted ascending: {raw.service_date.is_monotonic_increasing}")
raw["censored"] = ((raw.leftover_units == 0) & (raw.units_sold > 0)).astype(int)
cen = raw.groupby("item_id").censored.mean().round(2)
log.append(f"Censored share (stock-out days) by item:\n{cen.to_string()}")
log.append("Outliers (sold > mean+3sd per item):\n" + raw.groupby("item_id").apply(
    lambda g: (g.units_sold > g.units_sold.mean() + 3 * g.units_sold.std()).sum()).to_string())
raw[raw.censored == 1][["service_date", "item_id", "units_prepared", "units_sold"]].to_csv(
    OUT / "censored_days.csv", index=False)
raw.drop(columns=["gap"]).to_csv(OUT / "reconciled_item_ledger.csv", index=False)
log.append("LEAKAGE RISKS: units_sold/leftover of the SAME day must not be features; only lagged sales allowed. "
           "Time-ordered split used (no shuffling).")
(OUT / "eda_log.txt").write_text("\n".join(log))
print("\n".join(log))

# --- 3 labelled plots ---
fig, ax = plt.subplots(figsize=(9, 4))
for iid, g in raw.groupby("item_id"):
    ax.plot(g.service_date, g.units_sold, label=ITEMS[iid]["name"], lw=1.3)
ax.set_title("Fig 1. Observed daily units sold per item"); ax.set_ylabel("units sold"); ax.legend(fontsize=7)
fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(OUT / "fig1_sales_timeseries.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
raw.assign(dow=raw.service_date.dt.day_name().str[:3]).groupby(["dow"]).units_sold.sum().reindex(
    ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]).plot.bar(ax=ax, color="#2a9d8f")
ax.set_title("Fig 2. Total units sold by weekday"); ax.set_ylabel("units"); fig.tight_layout()
fig.savefig(OUT / "fig2_weekday_pattern.png", dpi=130); plt.close()

fig, ax = plt.subplots(figsize=(7, 4))
cen.rename(index=lambda i: ITEMS[i]["name"]).plot.bar(ax=ax, color="#e76f51")
ax.set_title("Fig 3. Share of days censored (stock-out) by item"); ax.set_ylabel("share of days")
fig.tight_layout(); fig.savefig(OUT / "fig3_censoring_share.png", dpi=130); plt.close()
