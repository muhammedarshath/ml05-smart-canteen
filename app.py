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
    return f'<div class="kpi"><div class="l">{label}</div><div class="v
