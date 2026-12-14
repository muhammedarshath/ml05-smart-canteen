"""FR-04 + NFR-02: simulate waste cost and lost-sales cost on the holdout under 3 policies."""
import joblib
from modeling import *

def build():
    df = add_features(load_clean())
    truth = pd.read_csv(DATA / "synthetic_truth.csv", parse_dates=["service_date"])
    df = df.merge(truth, on=["service_date", "item_id"])
    days = sorted(df.service_date.unique()); split = int(len(days) * 0.7)
    train, hold = df[df.service_date.isin(days[:split])], df[df.service_date.isin(days[split:])].copy()
    name = joblib.load(ROOT / "model.joblib")["name"].split(" / ")[0]
    mdl = fit_strategy(train, name, "impute"); calib = calibrate_ratios(train, name)
    hold["pred"] = np.maximum(mdl.predict(design_matrix(hold)), 1)
    return train, hold, calib

def simulate(hold, calib, shortage_mult=1.0):
    out = []
    for _, r in hold.iterrows():
        cu, co = cost_params(r.item_id, shortage_mult)
        pol = {"P1 current practice (what was actually prepared)": r.units_prepared,
               "P2 forecast mean": min(round(r.pred), ITEMS[r.item_id]["max_prep"]),
               "P3 cost-optimal quantile (safe qty)": safe_quantity(r.pred, r.item_id, calib, shortage_mult)["qty"]}
        for k, q in pol.items():
            short = max(r.true_demand - q, 0); extra = max(q - r.true_demand, 0)
            out.append(dict(policy=k, item_id=r.item_id, qty=q, waste_cost=extra * co, lost_sales_cost=short * cu,
                            stockout=int(short > 0), waste_units=extra))
    o = pd.DataFrame(out)
    s = o.groupby("policy").agg(waste_cost=("waste_cost", "sum"), lost_sales_cost=("lost_sales_cost", "sum"),
                                 stockout_rate=("stockout", "mean"), waste_units=("waste_units", "sum"))
    s["total_cost"] = s.waste_cost + s.lost_sales_cost
    return o, s.round(2)

if __name__ == "__main__":
    train, hold, calib = build()
    o, s = simulate(hold, calib)
    s.to_csv(OUT / "policy_simulation.csv"); print(s.to_string())
    pd.DataFrame([dict(item_id=i, item=p["name"], unit_cost=p["unit_cost"], price=p["price"],
                       shelf_life_days=p["shelf_life_days"], shortage_penalty=p["shortage_penalty"], max_prep=p["max_prep"],
                       cost_of_shortage_Cu=cost_params(i)[0], cost_of_extra_Co=cost_params(i)[1]) for i, p in ITEMS.items()]
                 ).to_csv(OUT / "cost_assumption_sheet.csv", index=False)
    (OUT / "assumptions.txt").write_text(
        "NFR-02 declaration: costs in Rs per unit from cost_assumption_sheet.csv (illustrative, synthetic); "
        f"horizon = {hold.service_date.nunique()} held-out service days, lunch slot only; demand = synthetic true demand; "
        "short-life items (1 day) are fully wasted if unsold, long-life item recovers 90% of cost; "
        "max_prep caps every recommendation (NFR-01). Savings are NOT a forecast of real canteen savings.")
