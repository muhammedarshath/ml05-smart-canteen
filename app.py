"""Smart Canteen Planner - manager web app (Streamlit), ML-05.
Run locally: streamlit run app.py     Deploy: Streamlit Community Cloud (main file: app.py)
All numbers come from this project's own synthetic data, model and cost matrix.
Files: app.py (pages + logic), theme.py (CSS + HTML parts), charts.py (Plotly charts)."""
import sys, pathlib, importlib, datetime as dt
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import numpy as np, pandas as pd, streamlit as st
from common import ITEMS, OUT, DATA, cost_params
from modeling import ratio_at
from planner_cli import recommend

st.set_page_config(page_title="Canteen Planner", page_icon="🍽️", layout="wide")

try:
    import theme, charts
except ImportError as e:
    st.error(f"Missing a file or package: {e}. Add `plotly` to requirements.txt and keep theme.py and charts.py next to app.py.")
    st.stop()

P_PLAN, P_KITCHEN, P_COST = "Today's Plan", "Kitchen Sheet & Overrides", "Cost Lab"
P_LEDGER, P_INSIGHTS, P_ACC = "Sales Ledger & Closures", "Demand Insights", "Accuracy & Sold-out Lab"
PAGES = [P_PLAN, P_KITCHEN, P_COST, P_LEDGER, P_INSIGHTS, P_ACC]
ICONS = dict(zip(PAGES, ["🍛", "📋", "💰", "🧾", "📈", "🎯"]))
WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


# ---------- helpers ----------
def show(fig):
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", config=cfg)
    except TypeError:          # older Streamlit versions
        st.plotly_chart(fig, use_container_width=True, config=cfg)

def risk_stats(pred, qty, calib_item):
    """Approximate chance of selling out, expected leftover and expected shortfall, from past forecast errors."""
    lv = sorted(float(k) for k in calib_item if k != "n")
    dem = np.array([pred * ratio_at(calib_item, q) for q in lv])
    return float(np.mean(dem > qty)), float(np.mean(np.maximum(qty - dem, 0))), float(np.mean(np.maximum(dem - qty, 0)))

def pct(p):
    return "under 5%" if p < 0.05 else f"{p * 100:.0f}%"

def risk_label(p):
    return ("Low", "low") if p < 0.25 else (("Medium", "med") if p < 0.5 else ("High", "high"))

@st.cache_data
def load_raw():
    return pd.read_csv(DATA / "canteen_log_raw.csv", parse_dates=["service_date"])

@st.cache_data
def ledger():
    df = load_raw().copy()
    df["name"] = df.item_id.map(lambda i: ITEMS.get(i, {}).get("name", i))
    df["sold_out"] = ((df.leftover_units == 0) & (df.units_sold > 0)).astype(int)
    df["weekday"] = df.service_date.dt.day_name()
    df["check"] = df.units_prepared - df.units_sold - df.leftover_units
    return df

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
theme.inject()
if "ov" not in st.session_state:
    st.session_state.ov = {}
    st.session_state.ov_log = []

raw = load_raw()
nxt = raw.service_date.max() + pd.Timedelta(days=1)
if nxt.dayofweek == 6:
    nxt += pd.Timedelta(days=1)

st.sidebar.markdown('<div class="brand">🍽️ Canteen Planner</div>'
                    '<div class="brand-sub">Lunch demand and waste planner</div>', unsafe_allow_html=True)
page = st.sidebar.radio("Go to", PAGES, format_func=lambda p: f"{ICONS[p]}  {p}", label_visibility="collapsed")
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
out["left_rs"], out["short_rs"] = left_rs, short_rs
out["risk"] = [x[0] for x in risks]
out["risk_cls"] = [x[1] for x in risks]

st.sidebar.markdown(theme.model_card(bundle["version"], bundle["name"], bundle["trained_through"]), unsafe_allow_html=True)

event_txt = {"None": "No campus event", "Planned": "Event planned", "Cancelled (was planned)": "Event cancelled"}[event_choice]
chip = f"{ts.strftime('%a, %d %b %Y')} | {event_txt} | {'Rain expected' if rain else 'Dry day'} | {'Exam period' if exam else 'Regular week'}"


# ---------- pages ----------
if page == P_PLAN:
    theme.hero("Today's Plan", f"How much to cook for lunch on {ts.date()} so little is wasted and little runs out.", chip)
    pol = pd.read_csv(OUT / "policy_simulation.csv")
    save, p1, p3 = saving_vs_practice(pol)
    n_risky = int((out.p_out >= 0.5).sum())
    top = out.loc[out.p_out.idxmax()]

    left, right = st.columns([1.35, 1])
    with left:
        lead = (f"Highest chance of selling out: <b>{top['item']}</b> at {pct(top['p_out'])}. "
                f"Expected leftover is about {sum(left_u):.0f} units, roughly Rs {sum(left_rs):,.0f} of waste.")
        status, tone = (f"Watch {n_risky} item{'s' if n_risky != 1 else ''}", "warn") if n_risky else ("On track", "good")
        st.markdown(theme.banner(int(out.final_prep.sum()), len(out), status, tone, lead), unsafe_allow_html=True)
    with right:
        show(charts.mix_donut(out))

    theme.kpi_row([
        ("Cook in total", f"{int(out.final_prep.sum())} units", f"{len(out)} items, {len(st.session_state.ov)} overridden", ""),
        ("Expected leftover", f"{sum(left_u):.0f} units", f"about Rs {sum(left_rs):,.0f} of waste", "warn"),
        ("Items likely to sell out", f"{n_risky} of {len(out)}", "chance of running out of 50% or more", "bad" if n_risky else "good"),
        ("Simulated saving", f"{save:.0f}%", "vs current practice (holdout test)", "good" if save >= 0 else "bad")])

    theme.note("<b>Safety guardrail:</b> every quantity is capped at the kitchen's safe maximum, and unsold one-day items are treated as fully wasted. "
               "This tool does not make food-safety decisions.")
    if event_choice == "Cancelled (was planned)":
        planned, _ = recommend(ts, 1, rain, exam, mult, st.session_state.ov)
        diff = (out.set_index("item").final_prep - planned.set_index("item").final_prep)
        theme.note("<b>Event cancelled.</b> Change from the planned-event quantities: " +
                   ", ".join(f"{k} {int(v):+d}" for k, v in diff.items()))

    t_plan, t_risk, t_cards = st.tabs(["Cook plan", "Risk and cost", "Item cards"])
    with t_plan:
        theme.range_chart(out)
        st.subheader("Forecast and likely demand per item")
        show(charts.plan_chart(out))
    with t_risk:
        a, b = st.columns(2)
        with a:
            st.subheader("Chance of selling out")
            show(charts.risk_chart(out))
        with b:
            st.subheader("Expected waste and lost sales")
            show(charts.cost_split_chart(out))
        st.subheader("Watch list")
        theme.watch_list(out, pct)
    with t_cards:
        cols = st.columns(len(out))
        for col, r in zip(cols, out.itertuples()):
            col.markdown(f'<div class="kpi tb-{r.risk_cls}"><div class="l">{r.item}</div><div class="v">{r.final_prep}</div>'
                         f'<div class="s">forecast {r.forecast}, range {r.p10}-{r.p90}</div>'
                         f'<div style="margin-top:8px"><span class="badge {r.risk_cls}">{r.risk} sell-out risk ({pct(r.p_out)})</span></div></div>',
                         unsafe_allow_html=True)

    with st.expander("Why these numbers?"):
        for r in out.itertuples():
            cu, co = cost_params(r.item_id, mult)
            st.markdown(f"**{r.item}**: forecast {r.forecast}. Running out costs about Rs {cu:.0f} per unit, a leftover costs Rs {co:.0f}. "
                        f"So the kitchen covers about {r.critical_ratio * 100:.0f}% of likely demand outcomes and cooks **{r.recommended}**.")
    st.caption(f"Model {bundle['version']} ({bundle['name']}), trained through {bundle['trained_through']}. "
               "Risk and leftover figures are approximate and come from past forecast errors.")

elif page == P_KITCHEN:
    theme.hero("Kitchen Sheet & Overrides", "The final list for the kitchen. The manager can change any quantity, with a reason.", chip)
    theme.tickets(out)
    show_df = out[["item", "forecast", "p10", "p90", "recommended", "final_prep", "risk", "note"]].rename(columns={
        "p10": "low", "p90": "high", "recommended": "model advice", "final_prep": "FINAL cook", "risk": "sell-out risk"})
    show_df.insert(7, "sell-out chance", (out.p_out * 100).round(0))
    try:
        cfg = {"sell-out chance": st.column_config.ProgressColumn("Sell-out chance", min_value=0, max_value=100, format="%d%%")}
    except Exception:
        cfg = {}
    theme.table(show_df, column_config=cfg)
    st.download_button("Download kitchen sheet (CSV)", show_df.assign(date=str(ts.date())).to_csv(index=False),
                       file_name=f"kitchen_sheet_{ts.date()}.csv", mime="text/csv")
    st.subheader("Manager override")
    theme.note("Overrides above an item's safe cap are cut down to the cap and noted in the table.")
    with st.form("override_form"):
        st.selectbox("Item", [p["name"] for p in ITEMS.values()], key="ov_item")
        st.number_input("New quantity", min_value=0, max_value=1000, value=100, step=5, key="ov_qty")
        st.text_input("Reason (for the record)", key="ov_reason", placeholder="e.g. hostel exam rush")
        st.form_submit_button("Save override", on_click=apply_override)
    st.button("Clear all overrides", on_click=clear_overrides)
    if st.session_state.ov_log:
        st.caption("Override log (this session)")
        theme.table(pd.DataFrame(st.session_state.ov_log))
    st.caption("Safe caps: " + ", ".join(f"{p['name']} {p['max_prep']}" for p in ITEMS.values()))

elif page == P_COST:
    theme.hero("Cost Lab", "Compare three ways of deciding how much to cook, using the 13-day holdout test.", f"Shortage weight {mult}x")
    s = run_sim(float(mult))
    save, p1, p3 = saving_vs_practice(s)
    theme.kpi_row([
        ("Current practice", f"Rs {p1:,.0f}", "what the kitchen actually cooked", ""),
        ("Our plan", f"Rs {p3:,.0f}", "cost-optimal safe quantity", "good" if p3 <= p1 else "warn"),
        ("Difference", f"{save:+.0f}%", "negative means our plan costs more", "good" if save >= 0 else "bad")])
    st.subheader("Total cost by policy")
    show(charts.policy_chart(s))
    theme.table(s.rename(columns={"policy": "Policy", "waste_cost": "Waste (Rs)", "lost_sales_cost": "Lost sales (Rs)",
                                  "stockout_rate": "Stock-out rate", "waste_units": "Wasted units", "total_cost": "Total (Rs)"}).round(2))
    st.subheader("What if running out costs more? (AT-03)")
    sweep = []
    for m in [0.5, 1.0, 2.0, 4.0]:
        row = run_sim(float(m)).pipe(lambda x: x[x.policy.str.startswith("P3")].iloc[0])
        sweep.append({"Penalty weight": m, "Total cost (Rs)": round(float(row.total_cost), 0), "Stock-out rate": round(float(row.stockout_rate), 2)})
    sweep = pd.DataFrame(sweep)
    show(charts.sweep_chart(sweep))
    with st.expander("Sweep table"):
        theme.table(sweep)
    with st.expander("Cost assumptions and horizon (NFR-02)"):
        theme.table(pd.read_csv(OUT / "cost_assumption_sheet.csv"))
        st.text((OUT / "assumptions.txt").read_text())

elif page == P_LEDGER:
    theme.hero("Sales Ledger & Closures", "Check that the numbers add up, find sold-out days, and mark unusual closure days.", "Data check")
    led = ledger()
    bad = int((led.check != 0).sum())
    theme.kpi_row([
        ("Rows in ledger", f"{len(led)}", f"{led.service_date.nunique()} service days", ""),
        ("Reconciliation failures", f"{bad}", "prepared = sold + leftover", "good" if bad == 0 else "bad"),
        ("Sold-out item-days", f"{int(led.sold_out.sum())}", f"{100 * led.sold_out.mean():.0f}% of rows", "warn"),
        ("Closure days flagged", f"{int(led.groupby('service_date').closure_flag.max().sum())}", "in the raw log", "")])
    t1, t2, t3 = st.tabs(["Sold and left over", "Sold-out calendar", "Ledger table"])
    with t1:
        show(charts.timeline_chart(led.groupby("service_date")[["units_sold", "leftover_units"]].sum()))
    with t2:
        st.caption("Amber squares are days when an item sold out. Sales on those days only show a lower bound of demand.")
        show(charts.soldout_calendar(led))
    with t3:
        view = st.radio("Show", ["All rows", "Sold-out days", "Mismatches", "Closure days"], horizontal=True)
        df = led
        if view == "Sold-out days":
            df = led[led.sold_out == 1]
        elif view == "Mismatches":
            df = led[led.check != 0]
        elif view == "Closure days":
            df = led[led.closure_flag == 1]
        theme.table(df[["service_date", "item_id", "units_prepared", "units_sold", "leftover_units", "sold_out", "event_flag", "day_type", "closure_flag"]])
    st.subheader("Mark an unusual closure day (NFR-03)")
    theme.note("A closed or half-day should not teach the model that demand was low. Marked days are left out the next time step 03 (training) is run.")
    with st.form("closure_form"):
        st.selectbox("Date", [str(d.date()) for d in sorted(raw.service_date.unique())], key="cl_date")
        st.text_input("Reason", key="cl_reason", placeholder="e.g. power cut")
        st.form_submit_button("Exclude this day", on_click=add_closure)
    if st.session_state.get("closure_saved"):
        st.success("Saved. Re-run python src/03_train_evaluate.py to refresh the model.")
    f = DATA / "manual_corrections.csv"
    if f.exists():
        st.caption("Closure corrections on file")
        theme.table(pd.read_csv(f))

elif page == P_INSIGHTS:
    theme.hero("Demand Insights", "Patterns in past sales: which days are busy, how events change demand, and how each item trends.", "From the sales ledger")
    led = ledger()
    use = led[led.closure_flag == 0]
    daily = use.groupby("service_date").agg(sold=("units_sold", "sum"), ev=("event_flag", "max"))
    a, b = daily.loc[daily.ev == 1, "sold"].mean(), daily.loc[daily.ev == 0, "sold"].mean()
    uplift = f"{(a / b - 1) * 100:+.0f}%" if pd.notna(a) and pd.notna(b) and b else "n/a"
    by_day = use.groupby(["service_date", "weekday"]).units_sold.sum().groupby("weekday").mean()
    theme.kpi_row([
        ("Average units sold per day", f"{daily.sold.mean():.0f}", f"over {len(daily)} service days", ""),
        ("Busiest weekday", by_day.idxmax(), f"about {by_day.max():.0f} units a day", "good"),
        ("Event day effect", uplift, "vs days with no event", ""),
        ("Sold-out share", f"{100 * use.sold_out.mean():.0f}%", "of item-days ran out", "warn")])
    st.subheader("Average units sold by weekday")
    piv = use.pivot_table(index="name", columns="weekday", values="units_sold", aggfunc="mean")
    show(charts.weekday_heatmap(piv.reindex(columns=[d for d in WEEK if d in piv.columns])))
    st.caption("On sold-out days sales understate demand, so true busy-day demand is a little higher than shown.")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.subheader("Event days vs normal days")
        g = use.groupby(["name", "event_flag"]).units_sold.mean().unstack()
        show(charts.event_chart(g))
    with c2:
        st.subheader("Item trend")
        pick = st.selectbox("Item", list(led.name.unique()), label_visibility="collapsed")
        show(charts.trend_chart(led[led.name == pick]))

else:
    theme.hero("Accuracy & Sold-out Lab", "How good the forecasts are, and why sold-out days need special care.", "13-day time-ordered holdout")
    res = pd.read_csv(OUT / "results_table.csv")
    best = res[res.method.str.contains("impute")].sort_values("MAE_vs_true_demand").iloc[0]
    base = res.iloc[0]
    theme.kpi_row([
        ("Best model error", f"{best.MAE_vs_true_demand:.1f} units", best.method, "good"),
        ("Simple average error", f"{base.MAE_vs_true_demand:.1f} units", "rolling 7-day mean", ""),
        ("Bias if sold-outs ignored", f"{res[res.method.str.contains('naive')].bias_vs_true_demand.iloc[0]:.1f}", "negative = under-forecasts", "warn")])
    a, b = st.columns(2)
    with a:
        st.subheader("Error by method")
        show(charts.method_chart(res))
    with b:
        st.subheader("Error by item")
        err = pd.read_csv(OUT / "holdout_errors_by_item.csv")
        if {"item", "err", "base_err"} <= set(err.columns):
            show(charts.item_error_chart(err))
        else:
            theme.table(err)
    with st.expander("Full results tables"):
        theme.table(res)
        theme.table(err)
    st.caption((OUT / "interval_coverage.txt").read_text() + ". The demand range is a guide, not a guarantee.")
    st.subheader("Sold-out lab")
    theme.note("When an item sells out, 'units sold' is only a <b>lower bound</b> of demand. The model estimates the hidden demand on those days instead of trusting sales.")
    led = ledger()
    show(charts.soldout_share_chart(led.groupby("name").sold_out.mean()))
    with st.expander("Acceptance tests AT-01 to AT-03 (evidence)"):
        st.text((OUT / "acceptance_test_evidence.txt").read_text())
    with st.expander("Known limits"):
        st.markdown("- Demo data is synthetic. Real canteen numbers should replace it.\n"
                    "- The demand range covers the true demand about half the time, not 80%.\n"
                    "- Only 28 training days, so event effects are rough.\n"
                    "- Lunch slot only.")
