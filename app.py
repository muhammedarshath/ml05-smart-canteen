"""Smart Canteen Planner - manager web app (Streamlit), ML-05.
Run locally: streamlit run app.py     Deploy: Streamlit Community Cloud (main file: app.py)
All numbers come from this project's own synthetic data, model and cost matrix.
Single file: section 1 = theme (CSS + HTML parts), section 2 = charts (Plotly), section 3 = the app pages.
Needs `plotly` in requirements.txt."""
import sys, pathlib, importlib, datetime as dt
sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))
import numpy as np, pandas as pd, streamlit as st
from common import ITEMS, OUT, DATA, cost_params
from modeling import ratio_at
from planner_cli import recommend

st.set_page_config(page_title="Canteen Planner", page_icon="🍽️", layout="wide")

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
except ImportError:
    st.error("Plotly is missing. Add a line `plotly` to requirements.txt, commit, then reboot the app.")
    st.stop()


# =====================================================================
# 1. THEME: CSS and small HTML components
# =====================================================================
CSS = """<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');
:root{--bg:#0D1218;--surface:#151C25;--raised:#1B2430;--line:#263142;--text:#E6EBF3;--muted:#8E9BB0;--saffron:#F2A93B}

/* font (spans are left alone so icon fonts keep working) */
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp input, .stApp button,
.stApp textarea, .stApp td, .stApp th, .stApp li, .stApp div[data-testid="stMarkdownContainer"]{font-family:'Manrope',system-ui,sans-serif}

/* page frame */
.block-container{padding-top:2.2rem;padding-bottom:4rem;max-width:1220px}
header[data-testid="stHeader"]{background:transparent}
#MainMenu, footer{visibility:hidden}
.stApp h2, .stApp h3{font-weight:700;letter-spacing:-.01em;margin-top:1.2rem}

/* sidebar */
[data-testid="stSidebar"]{background:#0A0F14;border-right:1px solid var(--line)}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:6px 10px;border-radius:10px}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{background:var(--raised)}
.brand{font-size:1.25rem;font-weight:800;letter-spacing:-.01em;margin:4px 0 0}
.brand-sub{font-size:.8rem;color:var(--muted);margin:2px 0 14px}
.model{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:12px 14px;margin-top:14px}
.model .l{font-size:.75rem;color:var(--muted);font-weight:600}
.model .m{font-size:.95rem;font-weight:700;margin-top:2px;word-break:break-all}
.model .s{font-size:.75rem;color:var(--muted);margin-top:2px}

/* hero (the one animated moment: it rises in once on load) */
@keyframes rise{from{opacity:0;transform:translateY(8px)}to{opacity:1;transform:none}}
.hero{background:radial-gradient(120% 140% at 100% 0%,rgba(242,169,59,.16),rgba(242,169,59,0) 45%),linear-gradient(135deg,#1A2432,#121921);
  border:1px solid var(--line);border-radius:20px;padding:26px 28px;margin-bottom:18px;animation:rise .5s ease both}
@media (prefers-reduced-motion:reduce){.hero{animation:none}}
.hero h1{margin:0;font-size:2rem;font-weight:800;letter-spacing:-.02em;color:#fff;padding:0}
.hero p{margin:8px 0 0;color:#AEBBD0;font-size:1rem;max-width:62ch}
.pills{display:flex;flex-wrap:wrap;gap:8px;margin-top:16px}
.pill{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.10);color:#D8E0EE;padding:4px 12px;border-radius:999px;font-size:.8rem;font-weight:600}

/* decision banner */
.decision{background:var(--surface);border:1px solid var(--line);border-radius:20px;padding:24px 26px;min-height:300px}
.decision .big{font-size:3rem;font-weight:800;letter-spacing:-.03em;color:#fff;line-height:1.05;font-variant-numeric:tabular-nums}
.decision .big small{font-size:1.05rem;color:var(--muted);font-weight:600;margin-left:10px;letter-spacing:0}
.decision .lead{margin:14px 0 18px;color:#C3CEE0;font-size:1rem;max-width:54ch;line-height:1.55}
.status{display:inline-block;padding:4px 12px;border-radius:999px;font-size:.8rem;font-weight:700;margin-bottom:14px}
.status.good{background:rgba(92,214,160,.14);color:#5CD6A0}.status.warn{background:rgba(242,169,59,.14);color:#F2A93B}

/* numbers */
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:16px 18px;margin-bottom:12px;color:var(--text)}
.kpi .l{font-size:.82rem;color:var(--muted);font-weight:600}
.kpi .v{font-size:1.9rem;font-weight:800;letter-spacing:-.02em;margin-top:2px;font-variant-numeric:tabular-nums;color:#fff}
.kpi .v.good{color:#5CD6A0}.kpi .v.warn{color:#F2A93B}.kpi .v.bad{color:#FF7A7A}
.kpi .s{font-size:.8rem;color:var(--muted);margin-top:2px}
.tb-low{border-top:3px solid #5CD6A0}.tb-med{border-top:3px solid #F2A93B}.tb-high{border-top:3px solid #FF7A7A}

/* notes and badges */
.note{background:rgba(242,169,59,.09);border:1px solid rgba(242,169,59,.30);border-radius:12px;padding:12px 14px;font-size:.9rem;color:#F3D9A4;margin-bottom:14px}
.badge{padding:3px 10px;border-radius:999px;font-size:.75rem;font-weight:700}
.low{background:rgba(92,214,160,.14);color:#5CD6A0}
.med{background:rgba(242,169,59,.14);color:#F2A93B}
.high{background:rgba(255,122,122,.14);color:#FF7A7A}

/* cook plan bars */
.plan{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:18px 20px}
.row{display:flex;align-items:center;gap:14px;margin:12px 0}
.row .nm{width:130px;min-width:90px;font-size:.9rem;font-weight:600;color:var(--text)}
.track{position:relative;flex:1;height:22px;background:#1C2633;border-radius:7px}
.bar{position:absolute;left:0;top:0;height:100%;background:linear-gradient(90deg,#3B6FD8,#5B8DEF);border-radius:7px}
.rng{position:absolute;top:8px;height:6px;background:#F2A93B;border-radius:3px;box-shadow:0 0 0 2px rgba(13,18,24,.55)}
.dot{position:absolute;top:1px;width:3px;height:20px;background:#fff;border-radius:2px}
.qty{width:54px;text-align:right;font-size:1.05rem;font-weight:800;font-variant-numeric:tabular-nums}
.legend{display:flex;flex-wrap:wrap;gap:18px;font-size:.8rem;color:var(--muted);margin-top:14px}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:6px;vertical-align:-1px}

/* kitchen tickets and watch list */
.tickets{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:12px;margin:6px 0 20px}
.ticket{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:14px 16px}
.ticket.adj{border-color:var(--saffron)}
.ticket .nm{font-weight:700;font-size:.95rem}
.ticket .tq{font-size:2.3rem;font-weight:800;letter-spacing:-.02em;font-variant-numeric:tabular-nums;margin:4px 0}
.ticket .meta{font-size:.78rem;color:var(--muted);margin-bottom:8px}
.watch{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:6px 18px}
.watch .w{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 0;border-bottom:1px solid var(--line)}
.watch .w:last-child{border-bottom:none}
.watch .t{font-weight:700}.watch .d{font-size:.82rem;color:var(--muted)}

/* tabs, inputs, tables, buttons */
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line)}
.stTabs [data-baseweb="tab"]{height:44px;padding:0 14px;color:var(--muted);font-weight:600}
.stTabs [aria-selected="true"]{color:var(--saffron)}
.stTabs [data-baseweb="tab-highlight"]{background:var(--saffron)}
.stTabs [data-baseweb="tab-border"]{display:none}
[data-testid="stForm"]{background:var(--surface);border:1px solid var(--line);border-radius:16px;padding:18px}
[data-testid="stExpander"]{background:var(--surface);border:1px solid var(--line);border-radius:14px}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
.stButton>button, .stDownloadButton>button{border-radius:10px;border:1px solid var(--line);background:var(--raised);color:var(--text);font-weight:600;padding:.5rem 1rem}
.stButton>button:hover, .stDownloadButton>button:hover{border-color:var(--saffron);color:var(--saffron)}
[data-testid="stFormSubmitButton"]>button{background:var(--saffron);border:none;color:#1A1203;font-weight:700;border-radius:10px}
[data-testid="stFormSubmitButton"]>button:hover{background:#FFBE5C;color:#1A1203}

@media (max-width:640px){
  .hero{padding:20px 18px}.hero h1{font-size:1.5rem}
  .decision{padding:20px 18px;min-height:0}.decision .big{font-size:2.3rem}
  .row .nm{width:90px}.kpi .v{font-size:1.6rem}
}
</style>"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)

def hero(title, sub, chip=""):
    pills = "".join(f'<span class="pill">{c.strip()}</span>' for c in chip.split("|") if c.strip())
    st.markdown(f'<div class="hero"><h1>{title}</h1><p>{sub}</p><div class="pills">{pills}</div></div>', unsafe_allow_html=True)

def kpi(label, value, sub="", tone=""):
    return f'<div class="kpi"><div class="l">{label}</div><div class="v {tone}">{value}</div><div class="s">{sub}</div></div>'

def kpi_row(items):
    """items: list of (label, value, sub, tone) tuples, shown side by side."""
    for col, it in zip(st.columns(len(items)), items):
        col.markdown(kpi(*it), unsafe_allow_html=True)

def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)

def table(df, **kw):
    try:
        st.dataframe(df, hide_index=True, width="stretch", **kw)
    except TypeError:          # older Streamlit versions
        st.dataframe(df, hide_index=True, use_container_width=True, **kw)

def banner(total, n_items, status, tone, lead):
    return (f'<div class="decision"><span class="status {tone}">{status}</span>'
            f'<div class="big">{total}<small>units to cook</small></div>'
            f'<div class="lead">Across {n_items} items. {lead}</div></div>')

def model_card(version, name, trained):
    return (f'<div class="model"><div class="l">Model in use</div><div class="m">{version}</div>'
            f'<div class="s">{name}, trained through {trained}</div></div>')

def range_chart(out):
    mx = float(max(out.p90.max(), out.final_prep.max(), 1)) * 1.05
    pc = lambda v: f"{100 * max(v, 0) / mx:.1f}%"
    rows = []
    for r in out.itertuples():
        rows.append(f'<div class="row"><div class="nm">{r.item}</div><div class="track">'
                    f'<div class="bar" style="width:{pc(r.final_prep)}"></div>'
                    f'<div class="rng" style="left:{pc(r.p10)};width:{100 * max(r.p90 - r.p10, 0) / mx:.1f}%"></div>'
                    f'<div class="dot" style="left:{pc(r.forecast)}"></div></div>'
                    f'<div class="qty">{r.final_prep}</div></div>')
    legend = ('<div class="legend"><span><span class="sw" style="background:#5B8DEF"></span>Units to cook</span>'
              '<span><span class="sw" style="background:#F2A93B"></span>Likely demand, low to high</span>'
              '<span><span class="sw" style="background:#fff"></span>Forecast</span></div>')
    st.markdown('<div class="plan">' + "".join(rows) + legend + '</div>', unsafe_allow_html=True)

def tickets(out):
    cards = []
    for r in out.itertuples():
        adj = r.final_prep != r.recommended
        tag = '<span class="badge med">Adjusted by manager or cap</span>' if adj else f'<span class="badge {r.risk_cls}">{r.risk} sell-out risk</span>'
        cards.append(f'<div class="ticket{" adj" if adj else ""}"><div class="nm">{r.item}</div>'
                     f'<div class="tq">{r.final_prep}</div><div class="meta">model advice {r.recommended}, range {r.p10}-{r.p90}</div>{tag}</div>')
    st.markdown('<div class="tickets">' + "".join(cards) + '</div>', unsafe_allow_html=True)

def watch_list(out, pct):
    risky = out[out.risk != "Low"].sort_values("p_out", ascending=False)
    if risky.empty:
        note("No item has a meaningful chance of selling out at these quantities.")
        return
    rows = "".join(f'<div class="w"><div><div class="t">{r.item}</div>'
                   f'<div class="d">cooking {r.final_prep}, demand could reach {r.p90}</div></div>'
                   f'<span class="badge {r.risk_cls}">{r.risk} risk ({pct(r.p_out)})</span></div>' for r in risky.itertuples())
    st.markdown(f'<div class="watch">{rows}</div>', unsafe_allow_html=True)


# =====================================================================
# 2. CHARTS: all Plotly figures, styled to match the theme
# =====================================================================
SAFFRON, SKY, GOOD, BAD, VIOLET, PINK, TEAL = "#F2A93B", "#5B8DEF", "#5CD6A0", "#FF7A7A", "#B58CFF", "#FF8FA3", "#4FD1D9"
SEQ = [SKY, SAFFRON, GOOD, VIOLET, PINK, TEAL]
GRID, TRACK = "#243041", "#1C2633"
RISK = {"low": GOOD, "med": SAFFRON, "high": BAD}


def _style(fig, h=340, legend=True):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Manrope, sans-serif", color="#C9D3E3", size=13), height=h,
                      margin=dict(l=8, r=8, t=8, b=8), showlegend=legend,
                      legend=dict(orientation="h", y=1.14, x=0, title_text=""),
                      hoverlabel=dict(bgcolor="#1B2430", font_size=13))
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def mix_donut(out):
    total = int(out.final_prep.sum())
    fig = go.Figure(go.Pie(
        labels=out["item"], values=out.final_prep, hole=.66, sort=False, textinfo="none",
        marker=dict(colors=[SEQ[i % len(SEQ)] for i in range(len(out))], line=dict(color="#0D1218", width=3)),
        hovertemplate="%{label}: %{value} units (%{percent})<extra></extra>"))
    fig.add_annotation(text=f"<b>{total}</b><br><span style='font-size:12px;color:#8E9BB0'>units</span>",
                       showarrow=False, font=dict(size=30, color="#fff"))
    _style(fig, 300)
    fig.update_layout(legend=dict(orientation="v", x=1.02, y=.5))
    return fig


def plan_chart(out):
    fig = go.Figure()
    fig.add_bar(x=out["item"], y=out.final_prep, name="Cook", marker_color=SKY, width=.5)
    fig.add_trace(go.Scatter(
        x=out["item"], y=out.forecast, mode="markers", name="Forecast, with likely range",
        marker=dict(color="#fff", size=11, symbol="diamond"),
        error_y=dict(type="data", symmetric=False, color=SAFFRON, thickness=3, width=9,
                     array=(out.p90 - out.forecast).clip(lower=0).to_numpy(),
                     arrayminus=(out.forecast - out.p10).clip(lower=0).to_numpy())))
    fig.update_yaxes(title_text="Units")
    return _style(fig, 360)


def risk_chart(out):
    d = out.sort_values("p_out")
    fig = go.Figure(go.Bar(
        x=d.p_out * 100, y=d["item"], orientation="h", marker_color=[RISK[c] for c in d.risk_cls],
        text=[f"{v * 100:.0f}%" for v in d.p_out], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.0f}% chance of selling out<extra></extra>"))
    for x in (25, 50):
        fig.add_vline(x=x, line_dash="dot", line_color="#46556E")
    fig.update_xaxes(range=[0, max(60, float(d.p_out.max() * 100) * 1.2)], ticksuffix="%", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return _style(fig, 300, legend=False)


def cost_split_chart(out):
    fig = go.Figure()
    fig.add_bar(x=out["item"], y=out.left_rs, name="Leftover waste", marker_color=SAFFRON)
    fig.add_bar(x=out["item"], y=out.short_rs, name="Lost sales", marker_color=SKY)
    fig.update_layout(barmode="group", yaxis_title="Expected cost (Rs)")
    return _style(fig, 300)


def policy_chart(s):
    names = s.policy.str.split("(").str[0].str.strip()
    fig = go.Figure()
    fig.add_bar(x=names, y=s.waste_cost, name="Waste", marker_color=SAFFRON)
    fig.add_bar(x=names, y=s.lost_sales_cost, name="Lost sales", marker_color=SKY)
    fig.add_trace(go.Scatter(x=names, y=s.total_cost, mode="text", showlegend=False, textposition="top center",
                             text=[f"Rs {t:,.0f}" for t in s.total_cost], textfont=dict(color="#fff", size=14)))
    fig.update_layout(barmode="stack", yaxis_title="Cost (Rs)")
    return _style(fig, 360)


def sweep_chart(sweep):
    xs = [f"{w}x" for w in sweep["Penalty weight"]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=xs, y=sweep["Total cost (Rs)"], name="Total cost (Rs)", marker_color=SKY, width=.45, secondary_y=False)
    fig.add_trace(go.Scatter(x=xs, y=sweep["Stock-out rate"], name="Stock-out rate", mode="lines+markers",
                             line=dict(color=SAFFRON, width=3), marker=dict(size=9)), secondary_y=True)
    fig.update_yaxes(title_text="Total cost (Rs)", secondary_y=False, gridcolor=GRID)
    fig.update_yaxes(title_text="Stock-out rate", secondary_y=True, showgrid=False, rangemode="tozero")
    fig.update_xaxes(title_text="Shortage penalty weight")
    return _style(fig, 320)


def timeline_chart(daily):
    fig = go.Figure()
    fig.add_bar(x=daily.index, y=daily.units_sold, name="Sold", marker_color=SKY)
    fig.add_bar(x=daily.index, y=daily.leftover_units, name="Left over", marker_color=SAFFRON)
    fig.update_layout(barmode="stack", yaxis_title="Units")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sun", "mon"])])
    return _style(fig, 340)


def soldout_calendar(led):
    pv = led.pivot_table(index="name", columns="service_date", values="sold_out", aggfunc="max").fillna(0)
    fig = go.Figure(go.Heatmap(
        z=pv.values, x=[d.strftime("%d %b") for d in pv.columns], y=list(pv.index), showscale=False, xgap=2, ygap=2,
        colorscale=[[0, TRACK], [1, SAFFRON]], hovertemplate="%{y}, %{x}: %{z:.0f} (1 = sold out)<extra></extra>"))
    fig.update_xaxes(type="category", showgrid=False, tickangle=-60, nticks=14)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return _style(fig, 280, legend=False)


def weekday_heatmap(piv):
    fig = go.Figure(go.Heatmap(
        z=piv.values, x=list(piv.columns), y=list(piv.index), xgap=3, ygap=3, showscale=False,
        colorscale=[[0, "#17202C"], [1, SKY]], texttemplate="%{z:.0f}", textfont=dict(color="#fff", size=13),
        hovertemplate="%{y} on %{x}: %{z:.0f} units on average<extra></extra>"))
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return _style(fig, 300, legend=False)


def event_chart(g):
    fig = go.Figure()
    for col, color in zip(g.columns, (SKY, SAFFRON)):
        fig.add_bar(x=list(g.index), y=g[col], name="Event day" if col == 1 else "No event", marker_color=color)
    fig.update_layout(barmode="group", yaxis_title="Average units sold")
    return _style(fig, 300)


def trend_chart(d):
    d = d.sort_values("service_date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.service_date, y=d.units_sold, name="Sold", mode="lines+markers",
                             line=dict(color=SKY, width=2), marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=d.service_date, y=d.units_sold.rolling(7, min_periods=3).mean(), name="7-day average",
                             line=dict(color="#fff", width=2, dash="dot")))
    so = d[d.sold_out == 1]
    fig.add_trace(go.Scatter(x=so.service_date, y=so.units_sold, name="Sold out", mode="markers",
                             marker=dict(color=SAFFRON, size=11, symbol="diamond", line=dict(color="#0D1218", width=1))))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sun", "mon"])])
    fig.update_yaxes(title_text="Units sold")
    return _style(fig, 340)


def method_chart(res):
    d = res.sort_values("MAE_vs_true_demand", ascending=False)
    best = d.MAE_vs_true_demand.min()
    fig = go.Figure(go.Bar(
        x=d.MAE_vs_true_demand, y=d.method, orientation="h", marker_color=[SAFFRON if v == best else SKY for v in d.MAE_vs_true_demand],
        text=[f"{v:.1f}" for v in d.MAE_vs_true_demand], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:.1f} units average error<extra></extra>"))
    fig.update_xaxes(title_text="Average error in units (lower is better)", showgrid=True, gridcolor=GRID,
                     range=[0, float(d.MAE_vs_true_demand.max()) * 1.18])
    fig.update_yaxes(showgrid=False)
    return _style(fig, 330, legend=False)


def item_error_chart(err):
    fig = go.Figure()
    fig.add_bar(x=err["item"], y=err["base_err"], name="Simple average", marker_color="#46556E")
    fig.add_bar(x=err["item"], y=err["err"], name="Our model", marker_color=SAFFRON)
    fig.update_layout(barmode="group", yaxis_title="Average error (units)")
    return _style(fig, 330)


def soldout_share_chart(so):
    so = so.sort_values()
    fig = go.Figure(go.Bar(
        x=so.values, y=list(so.index), orientation="h", marker_color=SAFFRON,
        text=[f"{v * 100:.0f}%" for v in so.values], textposition="outside", cliponaxis=False))
    fig.update_xaxes(tickformat=".0%", range=[0, max(float(so.max()), 0.05) * 1.25], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return _style(fig, 300, legend=False)


# =====================================================================
# 3. APP: helpers, sidebar and pages
# =====================================================================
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
inject()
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

st.sidebar.markdown(model_card(bundle["version"], bundle["name"], bundle["trained_through"]), unsafe_allow_html=True)

event_txt = {"None": "No campus event", "Planned": "Event planned", "Cancelled (was planned)": "Event cancelled"}[event_choice]
chip = f"{ts.strftime('%a, %d %b %Y')} | {event_txt} | {'Rain expected' if rain else 'Dry day'} | {'Exam period' if exam else 'Regular week'}"


# ---------- pages ----------
if page == P_PLAN:
    hero("Today's Plan", f"How much to cook for lunch on {ts.date()} so little is wasted and little runs out.", chip)
    pol = pd.read_csv(OUT / "policy_simulation.csv")
    save, p1, p3 = saving_vs_practice(pol)
    n_risky = int((out.p_out >= 0.5).sum())
    top = out.loc[out.p_out.idxmax()]

    left, right = st.columns([1.35, 1])
    with left:
        lead = (f"Highest chance of selling out: <b>{top['item']}</b> at {pct(top['p_out'])}. "
                f"Expected leftover is about {sum(left_u):.0f} units, roughly Rs {sum(left_rs):,.0f} of waste.")
        status, tone = (f"Watch {n_risky} item{'s' if n_risky != 1 else ''}", "warn") if n_risky else ("On track", "good")
        st.markdown(banner(int(out.final_prep.sum()), len(out), status, tone, lead), unsafe_allow_html=True)
    with right:
        show(mix_donut(out))

    kpi_row([
        ("Cook in total", f"{int(out.final_prep.sum())} units", f"{len(out)} items, {len(st.session_state.ov)} overridden", ""),
        ("Expected leftover", f"{sum(left_u):.0f} units", f"about Rs {sum(left_rs):,.0f} of waste", "warn"),
        ("Items likely to sell out", f"{n_risky} of {len(out)}", "chance of running out of 50% or more", "bad" if n_risky else "good"),
        ("Simulated saving", f"{save:.0f}%", "vs current practice (holdout test)", "good" if save >= 0 else "bad")])

    note("<b>Safety guardrail:</b> every quantity is capped at the kitchen's safe maximum, and unsold one-day items are treated as fully wasted. "
         "This tool does not make food-safety decisions.")
    if event_choice == "Cancelled (was planned)":
        planned, _ = recommend(ts, 1, rain, exam, mult, st.session_state.ov)
        diff = (out.set_index("item").final_prep - planned.set_index("item").final_prep)
        note("<b>Event cancelled.</b> Change from the planned-event quantities: " +
             ", ".join(f"{k} {int(v):+d}" for k, v in diff.items()))

    t_plan, t_risk, t_cards = st.tabs(["Cook plan", "Risk and cost", "Item cards"])
    with t_plan:
        range_chart(out)
        st.subheader("Forecast and likely demand per item")
        show(plan_chart(out))
    with t_risk:
        a, b = st.columns(2)
        with a:
            st.subheader("Chance of selling out")
            show(risk_chart(out))
        with b:
            st.subheader("Expected waste and lost sales")
            show(cost_split_chart(out))
        st.subheader("Watch list")
        watch_list(out, pct)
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
    hero("Kitchen Sheet & Overrides", "The final list for the kitchen. The manager can change any quantity, with a reason.", chip)
    tickets(out)
    show_df = out[["item", "forecast", "p10", "p90", "recommended", "final_prep", "risk", "note"]].rename(columns={
        "p10": "low", "p90": "high", "recommended": "model advice", "final_prep": "FINAL cook", "risk": "sell-out risk"})
    show_df.insert(7, "sell-out chance", (out.p_out * 100).round(0))
    try:
        cfg = {"sell-out chance": st.column_config.ProgressColumn("Sell-out chance", min_value=0, max_value=100, format="%d%%")}
    except Exception:
        cfg = {}
    table(show_df, column_config=cfg)
    st.download_button("Download kitchen sheet (CSV)", show_df.assign(date=str(ts.date())).to_csv(index=False),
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
        table(pd.DataFrame(st.session_state.ov_log))
    st.caption("Safe caps: " + ", ".join(f"{p['name']} {p['max_prep']}" for p in ITEMS.values()))

elif page == P_COST:
    hero("Cost Lab", "Compare three ways of deciding how much to cook, using the 13-day holdout test.", f"Shortage weight {mult}x")
    s = run_sim(float(mult))
    save, p1, p3 = saving_vs_practice(s)
    kpi_row([
        ("Current practice", f"Rs {p1:,.0f}", "what the kitchen actually cooked", ""),
        ("Our plan", f"Rs {p3:,.0f}", "cost-optimal safe quantity", "good" if p3 <= p1 else "warn"),
        ("Difference", f"{save:+.0f}%", "negative means our plan costs more", "good" if save >= 0 else "bad")])
    st.subheader("Total cost by policy")
    show(policy_chart(s))
    table(s.rename(columns={"policy": "Policy", "waste_cost": "Waste (Rs)", "lost_sales_cost": "Lost sales (Rs)",
                            "stockout_rate": "Stock-out rate", "waste_units": "Wasted units", "total_cost": "Total (Rs)"}).round(2))
    st.subheader("What if running out costs more? (AT-03)")
    sweep = []
    for m in [0.5, 1.0, 2.0, 4.0]:
        row = run_sim(float(m)).pipe(lambda x: x[x.policy.str.startswith("P3")].iloc[0])
        sweep.append({"Penalty weight": m, "Total cost (Rs)": round(float(row.total_cost), 0), "Stock-out rate": round(float(row.stockout_rate), 2)})
    sweep = pd.DataFrame(sweep)
    show(sweep_chart(sweep))
    with st.expander("Sweep table"):
        table(sweep)
    with st.expander("Cost assumptions and horizon (NFR-02)"):
        table(pd.read_csv(OUT / "cost_assumption_sheet.csv"))
        st.text((OUT / "assumptions.txt").read_text())

elif page == P_LEDGER:
    hero("Sales Ledger & Closures", "Check that the numbers add up, find sold-out days, and mark unusual closure days.", "Data check")
    led = ledger()
    bad = int((led.check != 0).sum())
    kpi_row([
        ("Rows in ledger", f"{len(led)}", f"{led.service_date.nunique()} service days", ""),
        ("Reconciliation failures", f"{bad}", "prepared = sold + leftover", "good" if bad == 0 else "bad"),
        ("Sold-out item-days", f"{int(led.sold_out.sum())}", f"{100 * led.sold_out.mean():.0f}% of rows", "warn"),
        ("Closure days flagged", f"{int(led.groupby('service_date').closure_flag.max().sum())}", "in the raw log", "")])
    t1, t2, t3 = st.tabs(["Sold and left over", "Sold-out calendar", "Ledger table"])
    with t1:
        show(timeline_chart(led.groupby("service_date")[["units_sold", "leftover_units"]].sum()))
    with t2:
        st.caption("Amber squares are days when an item sold out. Sales on those days only show a lower bound of demand.")
        show(soldout_calendar(led))
    with t3:
        view = st.radio("Show", ["All rows", "Sold-out days", "Mismatches", "Closure days"], horizontal=True)
        df = led
        if view == "Sold-out days":
            df = led[led.sold_out == 1]
        elif view == "Mismatches":
            df = led[led.check != 0]
        elif view == "Closure days":
            df = led[led.closure_flag == 1]
        table(df[["service_date", "item_id", "units_prepared", "units_sold", "leftover_units", "sold_out", "event_flag", "day_type", "closure_flag"]])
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
        table(pd.read_csv(f))

elif page == P_INSIGHTS:
    hero("Demand Insights", "Patterns in past sales: which days are busy, how events change demand, and how each item trends.", "From the sales ledger")
    led = ledger()
    use = led[led.closure_flag == 0]
    daily = use.groupby("service_date").agg(sold=("units_sold", "sum"), ev=("event_flag", "max"))
    a, b = daily.loc[daily.ev == 1, "sold"].mean(), daily.loc[daily.ev == 0, "sold"].mean()
    uplift = f"{(a / b - 1) * 100:+.0f}%" if pd.notna(a) and pd.notna(b) and b else "n/a"
    by_day = use.groupby(["service_date", "weekday"]).units_sold.sum().groupby("weekday").mean()
    kpi_row([
        ("Average units sold per day", f"{daily.sold.mean():.0f}", f"over {len(daily)} service days", ""),
        ("Busiest weekday", by_day.idxmax(), f"about {by_day.max():.0f} units a day", "good"),
        ("Event day effect", uplift, "vs days with no event", ""),
        ("Sold-out share", f"{100 * use.sold_out.mean():.0f}%", "of item-days ran out", "warn")])
    st.subheader("Average units sold by weekday")
    piv = use.pivot_table(index="name", columns="weekday", values="units_sold", aggfunc="mean")
    show(weekday_heatmap(piv.reindex(columns=[d for d in WEEK if d in piv.columns])))
    st.caption("On sold-out days sales understate demand, so true busy-day demand is a little higher than shown.")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        st.subheader("Event days vs normal days")
        g = use.groupby(["name", "event_flag"]).units_sold.mean().unstack()
        show(event_chart(g))
    with c2:
        st.subheader("Item trend")
        pick = st.selectbox("Item", list(led.name.unique()), label_visibility="collapsed")
        show(trend_chart(led[led.name == pick]))

else:
    hero("Accuracy & Sold-out Lab", "How good the forecasts are, and why sold-out days need special care.", "13-day time-ordered holdout")
    res = pd.read_csv(OUT / "results_table.csv")
    best = res[res.method.str.contains("impute")].sort_values("MAE_vs_true_demand").iloc[0]
    base = res.iloc[0]
    kpi_row([
        ("Best model error", f"{best.MAE_vs_true_demand:.1f} units", best.method, "good"),
        ("Simple average error", f"{base.MAE_vs_true_demand:.1f} units", "rolling 7-day mean", ""),
        ("Bias if sold-outs ignored", f"{res[res.method.str.contains('naive')].bias_vs_true_demand.iloc[0]:.1f}", "negative = under-forecasts", "warn")])
    a, b = st.columns(2)
    with a:
        st.subheader("Error by method")
        show(method_chart(res))
    with b:
        st.subheader("Error by item")
        err = pd.read_csv(OUT / "holdout_errors_by_item.csv")
        if {"item", "err", "base_err"} <= set(err.columns):
            show(item_error_chart(err))
        else:
            table(err)
    with st.expander("Full results tables"):
        table(res)
        table(err)
    st.caption((OUT / "interval_coverage.txt").read_text() + ". The demand range is a guide, not a guarantee.")
    st.subheader("Sold-out lab")
    note("When an item sells out, 'units sold' is only a <b>lower bound</b> of demand. The model estimates the hidden demand on those days instead of trusting sales.")
    led = ledger()
    show(soldout_share_chart(led.groupby("name").sold_out.mean()))
    with st.expander("Acceptance tests AT-01 to AT-03 (evidence)"):
        st.text((OUT / "acceptance_test_evidence.txt").read_text())
    with st.expander("Known limits"):
        st.markdown("- Demo data is synthetic. Real canteen numbers should replace it.\n"
                    "- The demand range covers the true demand about half the time, not 80%.\n"
                    "- Only 28 training days, so event effects are rough.\n"
                    "- Lunch slot only.")
