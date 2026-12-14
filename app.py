"""Smart Canteen Planner - manager web app (Streamlit), ML-05.
Run locally: streamlit run app.py     Deploy: Streamlit Community Cloud (main file: app.py)
All numbers come from this project's own synthetic data, model and cost matrix."""
import sys, pathlib, importlib, datetime as dt
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import numpy as np, pandas as pd, streamlit as st
from common import ITEMS, OUT, DATA, cost_params
from modeling import ratio_at
from planner_cli import recommend

st.set_page_config(page_title="Canteen Planner", page_icon="🍽️", layout="wide")

CSS = """<style>
.hero{background:linear-gradient(120deg,#14213d,#2b4570);color:#fff;padding:22px 24px;border-radius:16px;margin-bottom:14px;border-bottom:5px solid #fca311}
.hero h1{margin:0;font-size:1.7rem;color:#fff}
.hero p{margin:6px 0 0;color:#dbe4f5}
.chip{display:inline-block;background:#fca311;color:#14213d;padding:3px 10px;border-radius:999px;font-size:.78rem;font-weight:700;margin-top:10px}
.kpi{background:#fff;border:1px solid #e3e8f2;border-left:6px solid #fca311;border-radius:12px;padding:12px 14px;margin-bottom:10px;color:#14213d}
.kpi .l{font-size:.72rem;letter-spacing:.06em;text-transform:uppercase;color:#6b7893}
.kpi .v{font-size:1.6rem;font-weight:800}
.kpi .s{font-size:.8rem;color:#6b7893}
.note{background:#fff7e6;border:1px solid #fcd58a;border-radius:10px;padding:10px 12px;font-size:.88rem;color:#5a4300;margin-bottom:12px}
.row{display:flex;align-items:center;gap:10px;margin:8px 0}
.row .nm{width:120px;font-size:.85rem}
.track{position:relative;flex:1;height:22px;background:#e6eaf3;border-radius:6px}
.bar{position:absolute;left:0;top:0;height:100%;background:#2b4570;border-radius:6px}
.rng{position:absolute;top:9px;height:4px;background:#fca311;border-radius:2px}
.dot{position:absolute;top:2px;width:4px;height:18px;background:#e63946;border-radius:2px}
.badge{padding:2px 9px;border-radius:999px;font-size:.75rem;font-weight:700}
.low{background:#dff5e3;color:#14612b}.med{background:#fff0cc;color:#7a5600}.high{background:#fde0e0;color:#8a1c1c}
.legend{font-size:.78rem;opacity:.8;margin-top:4px}
</style>"""

PAGES = ["Today's Plan", "Kitchen Sheet & Overrides", "Cost Lab", "Sales Ledger & Closures", "Accuracy & Sold-out Lab"]


# ---------- helpers ----------
def hero(title, sub, chip):
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p><span class="chip">{chip}</span></div>',
                unsafe_allow_html=True)

def kpi(label, value, sub=""):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'

def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)

def risk_stats(pred, qty, calib_item):
    """Approximate chance of selling out, expected leftover and expected shortfall, from past forecast errors."""
    lv = sorted(float(k) for k in calib_item if k != "n")
    dem = np.array([pred * ratio_at(calib_item, q) for q in lv])
    return float(np.mean(dem > qty)), float(np.mean(np.maximum(qty - dem, 0))), float(np.mean(np.maximum(dem - qty, 0)))

def pct(p):
    return "under 5%" if p < 0.05 else f"{p * 100:.0f}%"

def risk_label(p):
    return ("Low", "low") if p < 0.25 else (("Medium", "med") if p < 0.5 else ("High", "high"))

def range_chart(out):
    mx = float(max(out.p90.max(), out.final_prep.max(), 1)) * 1.05
    pc = lambda v: f"{100 * max(v, 0) / mx:.1f}%"
    rows = []
    for r in out.itertuples():
        rows.append(f'<div class="row"><div class="nm">{r.item}</div><div class="track">'
                    f'<div class="bar" style="width:{pc(r.final_prep)}"></div>'
                    f'<div class="rng" style="left:{pc(r.p10)};width:{100 * max(r.p90 - r.p10, 0) / mx:.1f}%"></div>'
                    f'<div class="dot" style="left:{pc(r.forecast)}"></div></div>'
                    f'<div style="width:60px;font-size:.9rem"><b>{r.final_prep}</b></div></div>')
    legend = '<div class="legend">Blue bar = units to cook. Amber line = likely demand range (low to high). Red tick = forecast.</div>'
    st.markdown("".join(rows) + legend, unsafe_allow_html=True)

@st.cache_data
def load_raw():
    return pd.read_csv(DATA / "canteen_log_raw.csv", parse_dates=["service_date"])

@st.cache_resource
def sim_data():
    sim = importlib.import_module("04_simulate_policies")
    train, hold, calib = sim.build()
    return sim, hold, calib

@st.cache_data
def run_sim(mult):
    sim, hold, calib = sim_data()
    o, s = sim.simulate(hold, calib, mult)
    return s.reset_index()

def saving_vs_practice(s):
    p1 = float(s.loc[s.policy.str.startswith("P1"), "total_cost"].iloc[0])
    p3 = float(s.loc[s.policy.str.startswith("P3"), "total_cost"].iloc[0])
    return 100 * (1 - p3 / p1), p1, p3

def apply_override():
    name = st.session_state.get("ov_item")
    iid = next(i for i, p in ITEMS.items() if p["name"] == name)
    qty = int(st.session_state.get("ov_qty", 0))
    st.session_state.ov[iid] = qty
    st.session_state.ov_log.append(dict(time=dt.datetime.now().strftime("%H:%M"), item=name, qty=qty,
                                        reason=st.session_state.get("ov_reason", "")))

def clear_overrides():
    st.session_state.ov = {}
    st.session_state.ov_log = []

def add_closure():
    f = DATA / "manual_corrections.csv"
    c = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["service_date", "action", "reason"])
    c.loc[len(c)] = [st.session_state.get("cl_date"), "exclude", st.session_state.get("cl_reason", "manual")]
    c.to_csv(f, index=False)
    st.session_state.closure_saved = True


# ---------- state + sidebar ----------
st.markdown(CSS, unsafe_allow_html=True)
if "ov" not in st.session_state:
    st.session_state.ov = {}
    st.session_state.ov_log = []

raw = load_raw()
nxt = raw.service_date.max() + pd.Timedelta(days=1)
if nxt.dayofweek == 6:
    nxt += pd.Timedelta(days=1)

st.sidebar.title("🍽️ Canteen Planner")
page = st.sidebar.radio("Go to", PAGES)
st.sidebar.markdown("---")
st.sidebar.subheader("Scenario")
date = st.sidebar.date_input("Service date", value=nxt.date())
event_choice = st.sidebar.radio("Campus event", ["None", "Planned", "Cancelled (was planned)"])
rain = int(st.sidebar.checkbox("Rain expected"))
exam = int(st.sidebar.checkbox("Exam period"))
mult = st.sidebar.slider("Shortage penalty weight", 0.5, 4.0, 1.0, 0.5,
                         help="Higher = running out is costlier, so the kitchen cooks more.")
st.sidebar.caption("Lunch slot, synthetic demo data. No food-safety judgments are made by this tool.")

ts = pd.Timestamp(date)
if ts.dayofweek == 6:
    st.error("Sunday: the canteen is closed (Mon-Sat service). Pick another date in the sidebar.")
    st.stop()

event = 1 if event_choice == "Planned" else 0
out, bundle = recommend(ts, event, rain, exam, mult, st.session_state.ov)
calib = bundle["calib"]
p_out, left_u, short_u, left_rs, short_rs, risks = [], [], [], [], [], []
for r in out.itertuples():
    cu, co = cost_params(r.item_id, mult)
    p, el, es = risk_stats(r.forecast, r.final_prep, calib[r.item_id])
    p_out.append(p); left_u.append(el); short_u.append(es); left_rs.append(el * co); short_rs.append(es * cu)
    risks.append(risk_label(p))
out["p_out"], out["exp_left"], out["exp_short"] = p_out, left_u, short_u
out["risk"] = [x[0] for x in risks]
out["risk_cls"] = [x[1] for x in risks]
chip = f"{ts.date()} | {event_choice} event | {'Rain' if rain else 'Dry'} | {'Exam' if exam else 'Normal'} week"


# ---------- pages ----------
if page == PAGES[0]:
    hero("Today's Plan", f"How much to cook for lunch on {ts.date()} so little is wasted and little runs out.", chip)
    note("<b>Safety guardrail:</b> every quantity is capped at the kitchen's safe maximum, and unsold one-day items are treated as fully wasted. "
         "This tool does not make food-safety decisions.")
    pol = pd.read_csv(OUT / "policy_simulation.csv")
    save, p1, p3 = saving_vs_practice(pol)
    c = st.columns(4)
    c[0].markdown(kpi("Cook in total", f"{int(out.final_prep.sum())} units", f"{len(out)} items, {len(st.session_state.ov)} overridden"), unsafe_allow_html=True)
    c[1].markdown(kpi("Expected leftover", f"{sum(left_u):.0f} units", f"about Rs {sum(left_rs):,.0f} of waste"), unsafe_allow_html=True)
    c[2].markdown(kpi("Items likely to sell out", f"{int((out.p_out >= 0.5).sum())} of {len(out)}", "chance of running out of 50% or more"), unsafe_allow_html=True)
    c[3].markdown(kpi("Simulated saving", f"{save:.0f}%", "vs current practice (holdout test)"), unsafe_allow_html=True)

    if event_choice == "Cancelled (was planned)":
        planned, _ = recommend(ts, 1, rain, exam, mult, st.session_state.ov)
        diff = (out.set_index("item").final_prep - planned.set_index("item").final_prep)
        note("<b>Event cancelled.</b> Change from the planned-event quantities: " +
             ", ".join(f"{k} {int(v):+d}" for k, v in diff.items()))

    st.subheader("Cook plan and demand range")
    range_chart(out)

    st.subheader("Item cards")
    cols = st.columns(len(out))
    for col, r in zip(cols, out.itertuples()):
        col.markdown(f'<div class="kpi"><div class="l">{r.item}</div><div class="v">{r.final_prep}</div>'
                     f'<div class="s">forecast {r.forecast} | range {r.p10}-{r.p90}</div>'
                     f'<div style="margin-top:6px"><span class="badge {r.risk_cls}">{r.risk} sell-out risk ({pct(r.p_out)})</span></div></div>',
                     unsafe_allow_html=True)

    with st.expander("Why these numbers?"):
        for r in out.itertuples():
            cu, co = cost_params(r.item_id, mult)
            st.markdown(f"**{r.item}**: forecast {r.forecast}. Running out costs about Rs {cu:.0f} per unit, a leftover costs Rs {co:.0f}. "
                        f"So the kitchen covers about {r.critical_ratio * 100:.0f}% of likely demand outcomes and cooks **{r.recommended}**.")
    st.caption(f"Model {bundle['version']} ({bundle['name']}), trained through {bundle['trained_through']}. "
               "Risk and leftover figures are approximate and come from past forecast errors.")

elif page == PAGES[1]:
    hero("Kitchen Sheet & Overrides", "The final list for the kitchen. The manager can change any quantity, with a reason.", chip)
    show = out[["item", "forecast", "p10", "p90", "recommended", "final_prep", "risk", "note"]].rename(columns={
        "p10": "low", "p90": "high", "recommended": "model advice", "final_prep": "FINAL cook", "risk": "sell-out risk"})
    st.dataframe(show, hide_index=True)
    st.download_button("Download kitchen sheet (CSV)", show.assign(date=str(ts.date())).to_csv(index=False),
                       file_name=f"kitchen_sheet_{ts.date()}.csv", mime="text/csv")
    st.subheader("Manager override")
    note("Overrides above an item's safe cap are cut down to the cap and noted in the table.")
    with st.form("override_form"):
        st.selectbox("Item", [p["name"] for p in ITEMS.values()], key="ov_item")
        st.number_input("New quantity", min_value=0, max_value=1000, value=100, step=5, key="ov_qty")
        st.text_input("Reason (for the record)", key="ov_reason", placeholder="e.g. hostel exam rush")
        st.form_submit_button("Save override", on_click=apply_override)
    st.button("Clear all overrides", on_click=clear_overrides)
    if st.session_state.ov_log:
        st.caption("Override log (this session)")
        st.dataframe(pd.DataFrame(st.session_state.ov_log), hide_index=True)
    st.caption("Safe caps: " + ", ".join(f"{p['name']} {p['max_prep']}" for p in ITEMS.values()))

elif page == PAGES[2]:
    hero("Cost Lab", "Compare three ways of deciding how much to cook, using the 13-day holdout test.", f"Shortage weight {mult}x")
    s = run_sim(float(mult))
    save, p1, p3 = saving_vs_practice(s)
    c = st.columns(3)
    c[0].markdown(kpi("Current practice", f"Rs {p1:,.0f}", "what the kitchen actually cooked"), unsafe_allow_html=True)
    c[1].markdown(kpi("Our plan", f"Rs {p3:,.0f}", "cost-optimal safe quantity"), unsafe_allow_html=True)
    c[2].markdown(kpi("Difference", f"{save:+.0f}%", "negative means our plan costs more"), unsafe_allow_html=True)
    tbl = s.rename(columns={"policy": "Policy", "waste_cost": "Waste (Rs)", "lost_sales_cost": "Lost sales (Rs)",
                            "stockout_rate": "Stock-out rate", "waste_units": "Wasted units", "total_cost": "Total (Rs)"})
    st.dataframe(tbl.round(2), hide_index=True)
    st.bar_chart(s.set_index("policy")[["waste_cost", "lost_sales_cost"]])
    st.subheader("What if running out costs more? (AT-03)")
    sweep = []
    for m in [0.5, 1.0, 2.0, 4.0]:
        sm = run_sim(float(m))
        row = sm[sm.policy.str.startswith("P3")].iloc[0]
        sweep.append({"Penalty weight": m, "Total cost (Rs)": round(float(row.total_cost), 0), "Stock-out rate": round(float(row.stockout_rate), 2)})
    st.dataframe(pd.DataFrame(sweep), hide_index=True)
    with st.expander("Cost assumptions and horizon (NFR-02)"):
        st.dataframe(pd.read_csv(OUT / "cost_assumption_sheet.csv"), hide_index=True)
        st.text((OUT / "assumptions.txt").read_text())

elif page == PAGES[3]:
    hero("Sales Ledger & Closures", "Check that the numbers add up, find sold-out days, and mark unusual closure days.", "Data check")
    df = raw.copy()
    df["check"] = df.units_prepared - df.units_sold - df.leftover_units
    df["sold_out"] = ((df.leftover_units == 0) & (df.units_sold > 0)).astype(int)
    bad = int((df.check != 0).sum())
    c = st.columns(4)
    c[0].markdown(kpi("Rows in ledger", f"{len(df)}", f"{df.service_date.nunique()} service days"), unsafe_allow_html=True)
    c[1].markdown(kpi("Reconciliation failures", f"{bad}", "prepared = sold + leftover"), unsafe_allow_html=True)
    c[2].markdown(kpi("Sold-out item-days", f"{int(df.sold_out.sum())}", f"{100 * df.sold_out.mean():.0f}% of rows"), unsafe_allow_html=True)
    c[3].markdown(kpi("Closure days flagged", f"{int(df.groupby('service_date').closure_flag.max().sum())}", "in the raw log"), unsafe_allow_html=True)
    view = st.radio("Show", ["All rows", "Sold-out days", "Mismatches", "Closure days"], horizontal=True)
    if view == "Sold-out days":
        df = df[df.sold_out == 1]
    elif view == "Mismatches":
        df = df[df.check != 0]
    elif view == "Closure days":
        df = df[df.closure_flag == 1]
    st.dataframe(df[["service_date", "item_id", "units_prepared", "units_sold", "leftover_units", "sold_out", "event_flag", "day_type", "closure_flag"]],
                 hide_index=True)
    st.subheader("Mark an unusual closure day (NFR-03)")
    note("A closed or half-day should not teach the model that demand was low. Marked days are left out the next time step 03 (training) is run.")
    with st.form("closure_form"):
        st.selectbox("Date", [str(d.date()) for d in sorted(raw.service_date.unique())], key="cl_date")
        st.text_input("Reason", key="cl_reason", placeholder="e.g. power cut")
        st.form_submit_button("Exclude this day", on_click=add_closure)
    if st.session_state.get("closure_saved"):
        st.success("Saved. Re-run python src/03_train_evaluate.py to refresh the model.")
    f = DATA / "manual_corrections.csv"
    if f.exists():
        st.caption("Closure corrections on file")
        st.dataframe(pd.read_csv(f), hide_index=True)

else:
    hero("Accuracy & Sold-out Lab", "How good the forecasts are, and why sold-out days need special care.", "13-day time-ordered holdout")
    res = pd.read_csv(OUT / "results_table.csv")
    best = res[res.method.str.contains("impute")].sort_values("MAE_vs_true_demand").iloc[0]
    base = res.iloc[0]
    c = st.columns(3)
    c[0].markdown(kpi("Best model error", f"{best.MAE_vs_true_demand:.1f} units", best.method), unsafe_allow_html=True)
    c[1].markdown(kpi("Simple average error", f"{base.MAE_vs_true_demand:.1f} units", "rolling 7-day mean"), unsafe_allow_html=True)
    c[2].markdown(kpi("Bias if sold-outs ignored", f"{res[res.method.str.contains('naive')].bias_vs_true_demand.iloc[0]:.1f}", "negative = under-forecasts"), unsafe_allow_html=True)
    st.dataframe(res, hide_index=True)
    st.subheader("Error by item")
    st.dataframe(pd.read_csv(OUT / "holdout_errors_by_item.csv"), hide_index=True)
    st.caption((OUT / "interval_coverage.txt").read_text() + ". The demand range is a guide, not a guarantee.")
    st.subheader("Sold-out lab")
    note("When an item sells out, 'units sold' is only a <b>lower bound</b> of demand. The model estimates the hidden demand on those days instead of trusting sales.")
    sold_out = raw.assign(so=((raw.leftover_units == 0) & (raw.units_sold > 0)).astype(int)).groupby("item_id").so.mean()
    sold_out.index = [ITEMS[i]["name"] for i in sold_out.index]
    st.bar_chart(sold_out.rename("Share of days sold out"))
    with st.expander("Acceptance tests AT-01 to AT-03 (evidence)"):
        st.text((OUT / "acceptance_test_evidence.txt").read_text())
    with st.expander("Known limits"):
        st.markdown("- Demo data is synthetic. Real canteen numbers should replace it.\n"
                    "- The demand range covers the true demand about half the time, not 80%.\n"
                    "- Only 28 training days, so event effects are rough.\n"
                    "- Lunch slot only.")
