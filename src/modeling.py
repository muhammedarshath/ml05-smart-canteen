"""Models, censoring handling, intervals and safe-quantity rule (FR-02, FR-03)."""
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from common import *

QLEVELS = np.round(np.arange(0.05, 0.96, 0.05), 2)


def make_model(name):
    if name == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    if name == "rf":
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=SEED, n_jobs=1)
    raise ValueError(name)


def adjusted_target(train, name):
    """Stock-out censoring: where leftover==0, observed sold is only a LOWER BOUND of demand.
    Step 1 fit on uncensored rows; step 2 target = max(sold, model estimate) for censored rows."""
    unc = train[train.censored == 0]
    m = make_model(name).fit(design_matrix(unc), unc.units_sold)
    est = m.predict(design_matrix(train))
    return np.where(train.censored == 1, np.maximum(train.units_sold, est), train.units_sold)


def fit_strategy(train, name, strategy):
    if strategy == "naive":      # treats sold as demand (WRONG under stock-outs) - kept to show AT-01
        y, X = train.units_sold, design_matrix(train)
    elif strategy == "drop":     # only uncensored rows
        u = train[train.censored == 0]; y, X = u.units_sold, design_matrix(u)
    elif strategy == "impute":   # censoring-aware
        y, X = adjusted_target(train, name), design_matrix(train)
    else:
        raise ValueError(strategy)
    return make_model(name).fit(X, y)


def calibrate_ratios(df, name, first_day_idx=14):
    """Expanding-window out-of-fold ratios target/prediction per item -> prediction intervals."""
    days = sorted(df.service_date.unique())
    rows = []
    for k in range(first_day_idx, len(days)):
        tr = df[df.service_date < days[k]]; te = df[df.service_date == days[k]]
        y_adj = adjusted_target(tr, name)
        m = make_model(name).fit(design_matrix(tr), y_adj)
        p = np.maximum(m.predict(design_matrix(te)), 1)
        # target for the test day: observed sold, but censored rows only a lower bound -> keep only as "at least"
        for (i, r), pp in zip(te.iterrows(), p):
            rows.append(dict(item_id=r.item_id, ratio=r.units_sold / pp, censored=r.censored))
    r = pd.DataFrame(rows)
    out = {}
    for iid, g in r.groupby("item_id"):
        # censored actuals are only LOWER bounds (right-censored) -> Kaplan-Meier quantiles
        out[iid] = {str(q): km_quantile(g.ratio.values, 1 - g.censored.values, q) for q in QLEVELS}
        out[iid]["n"] = int(len(g))
    return out


def km_quantile(x, event, q):
    """Quantile of a right-censored sample (event=1 observed demand ratio, 0 = lower bound only)."""
    o = np.argsort(x); x, event = x[o], event[o]
    n, surv, cdf_pts = len(x), 1.0, []
    for i, (xi, ei) in enumerate(zip(x, event)):
        if ei == 1:
            surv *= 1 - 1 / (n - i)
            cdf_pts.append((xi, 1 - surv))
    for xi, c in cdf_pts:
        if c >= q:
            return float(xi)
    return float(x.max() * 1.15)      # quantile not reachable under heavy censoring -> conservative extrapolation


def ratio_at(calib_item, q):
    lv = np.array([float(k) for k in calib_item if k != "n"])
    vals = np.array([calib_item[str(k)] if str(k) in calib_item else calib_item[str(float(k))] for k in lv])
    order = np.argsort(lv)
    return float(np.interp(q, lv[order], vals[order]))


def safe_quantity(pred, iid, calib, shortage_mult=1.0, shortage_override=None, max_ratio=1.8):
    """Newsvendor rule: prepare the q* quantile, q* = Cu/(Cu+Co); capped by max_prep (food-safety/capacity)."""
    cu, co = cost_params(iid, shortage_mult, shortage_override)
    q = cu / (cu + co)
    ratio = min(max(ratio_at(calib[iid], min(max(q, 0.05), 0.95)), 0.5), max_ratio)
    qty = int(round(min(pred * ratio, ITEMS[iid]["max_prep"])))
    lo = int(round(pred * ratio_at(calib[iid], 0.10))); hi = int(round(pred * ratio_at(calib[iid], 0.90)))
    return dict(qty=qty, critical_ratio=round(q, 3), p10=lo, p90=hi)
