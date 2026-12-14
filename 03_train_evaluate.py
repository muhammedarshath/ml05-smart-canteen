"""T4 + T5 + FR-02/FR-03: baselines, ML models, censoring strategies, time-ordered holdout."""
import json, hashlib, datetime as dt, joblib, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from modeling import *

df = add_features(load_clean())
truth = pd.read_csv(DATA / "synthetic_truth.csv", parse_dates=["service_date"])
df = df.merge(truth, on=["service_date", "item_id"])          # truth used ONLY for evaluation
days = sorted(df.service_date.unique())
split = int(len(days) * 0.7)
train, hold = df[df.service_date.isin(days[:split])], df[df.service_date.isin(days[split:])]
print(f"train days={split}, holdout days={len(days)-split}, split date={pd.Timestamp(days[split]).date()}")

res, preds, exp_log = [], {}, []
def score(name, p, strategy="-", model="-"):
    unc = hold.censored.values == 0
    r = dict(method=name, MAE_vs_true_demand=mean_absolute_error(hold.true_demand, p),
             bias_vs_true_demand=float(np.mean(p - hold.true_demand)),
             MAE_vs_observed_uncensored=mean_absolute_error(hold.units_sold[unc], p[unc]))
    res.append(r); preds[name] = p
score("Baseline: rolling-7 mean", hold.roll7_mean.values)
score("Baseline: same weekday last week", hold.lag7_sold.values)
for m in ["ridge", "rf"]:
    for s in ["naive", "drop", "impute"]:
        mdl = fit_strategy(train, m, s)
        score(f"{m} / {s}", np.maximum(mdl.predict(design_matrix(hold)), 0), s, m)
        exp_log.append(dict(timestamp=dt.datetime.now().isoformat(timespec="seconds"), model=m, censoring=s,
                            seed=SEED, train_days=split, features=",".join(FEATS_NUM)))
R = pd.DataFrame(res).round(2); R.to_csv(OUT / "results_table.csv", index=False); print(R.to_string(index=False))
pd.DataFrame(exp_log).to_csv(OUT / "experiment_log.csv", index=False)

best = R[R.method.str.contains("impute")].sort_values("MAE_vs_true_demand").iloc[0].method
best_model = best.split(" / ")[0]
print("selected model:", best)

# by-item and by-subset errors (CP-3)
bp = preds[best]
by_item = hold.assign(err=np.abs(bp - hold.true_demand), base_err=np.abs(hold.roll7_mean - hold.true_demand)
                      ).groupby("item_id")[["err", "base_err"]].mean().round(2)
by_item.insert(0, "item", [ITEMS[i]["name"] for i in by_item.index]); by_item.to_csv(OUT / "holdout_errors_by_item.csv")
subset = hold.assign(err=np.abs(bp - hold.true_demand)).groupby(["event_flag"]).err.mean().round(2)
print(by_item); print("MAE by event_flag:\n", subset)
worst = hold.assign(pred=bp.round(1), abs_err=np.abs(bp - hold.true_demand)).sort_values("abs_err", ascending=False).head(3)
worst[["service_date", "item_id", "event_flag", "rain_flag", "units_sold", "true_demand", "pred", "abs_err"]].to_csv(
    OUT / "error_examples.csv", index=False); print(worst[["service_date","item_id","true_demand","pred"]])

# interval calibration on TRAIN only (no peeking at holdout) + interval coverage on holdout
calib_tr = calibrate_ratios(train, best_model)
cov = []
for (i, r), p in zip(hold.iterrows(), bp):
    lo, hi = p * ratio_at(calib_tr[r.item_id], 0.10), p * ratio_at(calib_tr[r.item_id], 0.90)
    cov.append(lo <= r.true_demand <= hi)
print("80% interval coverage of TRUE demand on holdout:", round(float(np.mean(cov)), 2))
(OUT / "interval_coverage.txt").write_text(f"nominal 80%, observed {np.mean(cov):.2f} on holdout (n={len(cov)})")

# plots
fig, ax = plt.subplots(figsize=(8, 4.2))
Rp = R.set_index("method").MAE_vs_true_demand.sort_values()
Rp.plot.barh(ax=ax, color="#264653"); ax.set_xlabel("MAE vs true demand (units)")
ax.set_title("Fig 4. Holdout error: baselines vs ML"); fig.tight_layout(); fig.savefig(OUT / "fig4_model_comparison.png", dpi=130); plt.close()
fig, ax = plt.subplots(figsize=(7, 4)); by_item.set_index("item")[["base_err", "err"]].rename(
    columns={"base_err": "rolling-7 baseline", "err": f"{best}"}).plot.bar(ax=ax)
ax.set_ylabel("MAE vs true demand"); ax.set_title("Fig 5. Holdout MAE by item"); fig.tight_layout()
fig.savefig(OUT / "fig5_error_by_item.png", dpi=130); plt.close()

# deployment: refit on ALL data, save versioned model + calibration
y_all = adjusted_target(df, best_model)
final = make_model(best_model).fit(design_matrix(df), y_all)
calib_all = calibrate_ratios(df, best_model)
ver = "v" + dt.date.today().strftime("%Y%m%d") + "-" + hashlib.md5(best.encode()).hexdigest()[:6]
joblib.dump(dict(model=final, calib=calib_all, version=ver, name=best, trained_through=str(days[-1].date())), ROOT / "model.joblib")
print("saved model", ver)
