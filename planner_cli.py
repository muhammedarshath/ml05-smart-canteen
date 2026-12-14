"""T6 prototype: CLI + manager dashboard. FR-05 (uncertainty + manager override), NFR-03 (closure correction).
Examples:
  python src/planner_cli.py --date 2026-12-14 --event 1 --rain 0 --exam 0
  python src/planner_cli.py --date 2026-12-14 --override I2=200 --shortage-mult 2
  python src/planner_cli.py --closure 2026-11-20 --reason "strike"   (marks a day excluded from training data)
  python src/planner_cli.py --dashboard
"""
import argparse, sys, datetime as dt, joblib
from modeling import *

def next_row_features(hist, item, date, event, rain, exam):
    s = hist[hist.item_id == item].sort_values("service_date").units_sold.values
    roll = s[-7:].mean(); lag7 = s[-6] if len(s) >= 6 else roll
    return dict(dow=date.dayofweek, is_exam=exam, event_flag=event, rain_flag=rain, roll7_mean=roll, lag7_sold=lag7, item_id=item)

def recommend(date, event=0, rain=0, exam=0, shortage_mult=1.0, overrides=None):
    bundle = joblib.load(ROOT / "model.joblib")
    hist = load_clean(); overrides = overrides or {}
    rows = []
    for iid, p in ITEMS.items():
        f = next_row_features(hist, iid, date, event, rain, exam)
        X = design_matrix(pd.DataFrame([f])); pred = float(max(bundle["model"].predict(X)[0], 1))
        sq = safe_quantity(pred, iid, bundle["calib"], shortage_mult)
        final, note = sq["qty"], ""
        if iid in overrides:
            final = min(int(overrides[iid]), p["max_prep"]); note = f"manager override (model said {sq['qty']})"
            if int(overrides[iid]) > p["max_prep"]: note += f"; capped at max_prep={p['max_prep']} (food-safety/capacity)"
        rows.append(dict(item_id=iid, item=p["name"], forecast=round(pred), p10=sq["p10"], p90=sq["p90"],
                         recommended=sq["qty"], final_prep=final, critical_ratio=sq["critical_ratio"], note=note))
    return pd.DataFrame(rows), bundle

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date"); ap.add_argument("--event", type=int, default=0); ap.add_argument("--rain", type=int, default=0)
    ap.add_argument("--exam", type=int, default=0); ap.add_argument("--shortage-mult", type=float, default=1.0)
    ap.add_argument("--override", nargs="*", default=[]); ap.add_argument("--closure"); ap.add_argument("--reason", default="manual")
    ap.add_argument("--dashboard", action="store_true")
    a = ap.parse_args()
    try:
        if a.closure:
            d = pd.Timestamp(a.closure); f = DATA / "manual_corrections.csv"
            c = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["service_date", "action", "reason"])
            c.loc[len(c)] = [str(d.date()), "exclude", a.reason]; c.to_csv(f, index=False)
            print(f"Closure day {d.date()} will be excluded from training. Re-run 03_train_evaluate.py to refresh the model."); return
        if a.dashboard:
            return dashboard()
        if not a.date: sys.exit("ERROR: give --date YYYY-MM-DD (or --dashboard / --closure).")
        date = pd.Timestamp(a.date)
        if date.dayofweek == 6: sys.exit("ERROR: Sunday - canteen is closed (Mon-Sat service).")
        if a.shortage_mult <= 0: sys.exit("ERROR: --shortage-mult must be > 0.")
        ov = {}
        for kv in a.override:
            k, v = kv.split("="); k = k.upper()
            if k not in ITEMS: sys.exit(f"ERROR: unknown item {k}. Valid: {list(ITEMS)}")
            if int(v) < 0: sys.exit("ERROR: override must be >= 0")
            ov[k] = int(v)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(f"ERROR: bad input or missing file -> {e}. Did you run 01..03 scripts first?")
    out, b = recommend(date, a.event, a.rain, a.exam, a.shortage_mult, ov)
    print(f"Prep plan for {date.date()} | model {b['version']} ({b['name']}) trained through {b['trained_through']}")
    print(out.drop(columns=["item_id"]).to_string(index=False))
    print("Uncertainty: p10-p90 is an approximate 80% range from past errors; it is under-covering in testing - treat as a guide.")

def dashboard():
    last = load_clean().service_date.max(); nd = last + pd.Timedelta(days=1)
    if nd.dayofweek == 6: nd += pd.Timedelta(days=1)
    out, b = recommend(nd)
    rows = "".join(f"<tr><td>{r.item}</td><td>{r.forecast}</td><td>{r.p10}–{r.p90}</td><td><b>{r.recommended}</b></td></tr>" for r in out.itertuples())
    pol = pd.read_csv(OUT / "policy_simulation.csv").round(0)
    prow = "".join(f"<tr><td>{r.policy}</td><td>{int(r.waste_cost)}</td><td>{int(r.lost_sales_cost)}</td><td>{int(r.total_cost)}</td></tr>" for r in pol.itertuples())
    html = f"""<!doctype html><meta name=viewport content="width=device-width,initial-scale=1"><title>Canteen planner</title>
<style>body{{font-family:sans-serif;max-width:720px;margin:20px auto;padding:0 12px}}table{{border-collapse:collapse;width:100%;margin:8px 0 20px}}
td,th{{border:1px solid #ccc;padding:6px;text-align:left}}th{{background:#264653;color:#fff}}</style>
<h2>Smart Canteen Planner</h2><p>Next service day: <b>{nd.date()}</b> (lunch). Model {b['version']}.</p>
<h3>Recommended prep</h3><table><tr><th>Item</th><th>Forecast</th><th>p10–p90</th><th>Prep</th></tr>{rows}</table>
<h3>Policy comparison (holdout simulation, Rs)</h3><table><tr><th>Policy</th><th>Waste</th><th>Lost sales</th><th>Total</th></tr>{prow}</table>
<p style="color:#555;font-size:13px">Costs/assumptions: see assumptions.txt. Synthetic data; not a real savings claim. No food-safety judgments are made by this tool; managers can override quantities via the CLI.</p>"""
    (OUT / "dashboard.html").write_text(html); print("wrote outputs/dashboard.html")

if __name__ == "__main__":
    main()
