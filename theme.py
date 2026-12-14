"""Look and feel for the Canteen Planner: CSS plus small HTML components."""
import streamlit as st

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
