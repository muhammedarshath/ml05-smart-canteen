"""T2: build TRANSPARENT SYNTHETIC canteen log (allowed by SRS sec 05).
Raw file is written once and then never edited. True demand is saved separately
(synthetic_truth.csv) ONLY for evaluating stock-out censoring - never used to train.
"""
import numpy as np, pandas as pd
from common import *

rng = np.random.default_rng(SEED)
dates = pd.bdate_range("2026-10-05", periods=60, freq="C", weekmask="Mon Tue Wed Thu Fri Sat")  # 6-day week
dates = dates[:42]                       # 7 weeks of service days
dow_factor = {0: 1.05, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.1, 5: 0.7}
exam_weeks = {3, 4}                      # week index with exams
event_days = {dates[9]: 1.3, dates[20]: 1.35, dates[31]: 1.3}   # planned events (calendar)
rain_days = set(rng.choice(dates, 8, replace=False))
surprise_day = dates[26]                 # UNPLANNED fest -> documented surprising demand day
closure_day = dates[33]                  # half-day closure (manual correction NFR-03)

rows, truth = [], []
for k, d in enumerate(dates):
    wk = k // 6
    exam = wk in exam_weeks
    ev = d in event_days
    rain = d in rain_days
    day_type = "exam" if exam else "regular"
    for iid, p in ITEMS.items():
        mu = p["base"] * dow_factor[d.dayofweek]
        if exam: mu *= 0.9 if iid in ("I1", "I3") else 1.15      # exam: less sit-down, more snacks/tea
        if ev: mu *= event_days[d]
        if rain and iid in ("I2", "I4"): mu *= 1.25               # rain: tea + samosa
        if d == surprise_day and iid in ("I2", "I4", "I5"): mu *= 2.1
        if d == closure_day: mu *= 0.4
        demand = int(rng.poisson(mu * rng.normal(1, 0.06)))
        # current manager habit: prep ~ recent typical demand, noisy, some days too low
        prep = int(p["base"] * dow_factor[d.dayofweek] * rng.normal(1.08, 0.12))
        prep = min(max(prep, 10), p["max_prep"])
        sold = min(demand, prep)
        rows.append(dict(service_date=d, meal_slot="lunch", item_id=iid, units_prepared=prep,
                         units_sold=sold, leftover_units=prep - sold, price_band=PRICE_BAND[iid],
                         event_flag=int(ev), day_type=day_type, rain_flag=int(rain),
                         closure_flag=int(d == closure_day)))
        truth.append(dict(service_date=d, item_id=iid, true_demand=demand))

raw = pd.DataFrame(rows)
raw.to_csv(DATA / "canteen_log_raw.csv", index=False)
pd.DataFrame(truth).to_csv(DATA / "synthetic_truth.csv", index=False)
pd.DataFrame([dict(service_date=closure_day, action="exclude",
                   reason="unusual half-day closure (synthetic example of NFR-03)")]
             ).to_csv(DATA / "manual_corrections.csv", index=False)
pd.DataFrame([dict(date=surprise_day.date(), item="I2,I4,I5",
                   note="UNPLANNED college fest - demand ~2.1x. event_flag=0 because not on calendar."),
              ]).to_csv(DATA / "surprising_day_note.csv", index=False)
pd.DataFrame(columns=["service_date", "item_id", "spot_count_observed", "observer", "notes"]).to_csv(
    DATA / "spot_counts_TEMPLATE.csv", index=False)
print("rows:", len(raw), "| days:", raw.service_date.nunique(), "| surprise day:", surprise_day.date())
