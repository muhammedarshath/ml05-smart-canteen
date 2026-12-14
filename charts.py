"""All Plotly charts for the Canteen Planner, styled to match theme.py."""
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

SAFFRON, SKY, GOOD, BAD, VIOLET, PINK, TEAL = "#F2A93B", "#5B8DEF", "#5CD6A0", "#FF7A7A", "#B58CFF", "#FF8FA3", "#4FD1D9"
SEQ = [SKY, SAFFRON, GOOD, VIOLET, PINK, TEAL]
GRID, TRACK = "#243041", "#1C2633"
RISK = {"low": GOOD, "med": SAFFRON, "high": BAD}


def base(fig, h=340, legend=True):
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
    base(fig, 300)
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
    return base(fig, 360)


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
    return base(fig, 300, legend=False)


def cost_split_chart(out):
    fig = go.Figure()
    fig.add_bar(x=out["item"], y=out.left_rs, name="Leftover waste", marker_color=SAFFRON)
    fig.add_bar(x=out["item"], y=out.short_rs, name="Lost sales", marker_color=SKY)
    fig.update_layout(barmode="group", yaxis_title="Expected cost (Rs)")
    return base(fig, 300)


def policy_chart(s):
    names = s.policy.str.split("(").str[0].str.strip()
    fig = go.Figure()
    fig.add_bar(x=names, y=s.waste_cost, name="Waste", marker_color=SAFFRON)
    fig.add_bar(x=names, y=s.lost_sales_cost, name="Lost sales", marker_color=SKY)
    fig.add_trace(go.Scatter(x=names, y=s.total_cost, mode="text", showlegend=False, textposition="top center",
                             text=[f"Rs {t:,.0f}" for t in s.total_cost], textfont=dict(color="#fff", size=14)))
    fig.update_layout(barmode="stack", yaxis_title="Cost (Rs)")
    return base(fig, 360)


def sweep_chart(sweep):
    xs = [f"{w}x" for w in sweep["Penalty weight"]]
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=xs, y=sweep["Total cost (Rs)"], name="Total cost (Rs)", marker_color=SKY, width=.45, secondary_y=False)
    fig.add_trace(go.Scatter(x=xs, y=sweep["Stock-out rate"], name="Stock-out rate", mode="lines+markers",
                             line=dict(color=SAFFRON, width=3), marker=dict(size=9)), secondary_y=True)
    fig.update_yaxes(title_text="Total cost (Rs)", secondary_y=False, gridcolor=GRID)
    fig.update_yaxes(title_text="Stock-out rate", secondary_y=True, showgrid=False, rangemode="tozero")
    fig.update_xaxes(title_text="Shortage penalty weight")
    return base(fig, 320)


def timeline_chart(daily):
    fig = go.Figure()
    fig.add_bar(x=daily.index, y=daily.units_sold, name="Sold", marker_color=SKY)
    fig.add_bar(x=daily.index, y=daily.leftover_units, name="Left over", marker_color=SAFFRON)
    fig.update_layout(barmode="stack", yaxis_title="Units")
    fig.update_xaxes(rangebreaks=[dict(bounds=["sun", "mon"])])
    return base(fig, 340)


def soldout_calendar(led):
    pv = led.pivot_table(index="name", columns="service_date", values="sold_out", aggfunc="max").fillna(0)
    fig = go.Figure(go.Heatmap(
        z=pv.values, x=[d.strftime("%d %b") for d in pv.columns], y=list(pv.index), showscale=False, xgap=2, ygap=2,
        colorscale=[[0, TRACK], [1, SAFFRON]], hovertemplate="%{y}, %{x}: %{z:.0f} (1 = sold out)<extra></extra>"))
    fig.update_xaxes(type="category", showgrid=False, tickangle=-60, nticks=14)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return base(fig, 280, legend=False)


def weekday_heatmap(piv):
    fig = go.Figure(go.Heatmap(
        z=piv.values, x=list(piv.columns), y=list(piv.index), xgap=3, ygap=3, showscale=False,
        colorscale=[[0, "#17202C"], [1, SKY]], texttemplate="%{z:.0f}", textfont=dict(color="#fff", size=13),
        hovertemplate="%{y} on %{x}: %{z:.0f} units on average<extra></extra>"))
    fig.update_yaxes(showgrid=False, autorange="reversed")
    return base(fig, 300, legend=False)


def event_chart(g):
    fig = go.Figure()
    for col, color in zip(g.columns, (SKY, SAFFRON)):
        fig.add_bar(x=list(g.index), y=g[col], name="Event day" if col == 1 else "No event", marker_color=color)
    fig.update_layout(barmode="group", yaxis_title="Average units sold")
    return base(fig, 300)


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
    return base(fig, 340)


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
    return base(fig, 330, legend=False)


def item_error_chart(err):
    fig = go.Figure()
    fig.add_bar(x=err["item"], y=err["base_err"], name="Simple average", marker_color="#46556E")
    fig.add_bar(x=err["item"], y=err["err"], name="Our model", marker_color=SAFFRON)
    fig.update_layout(barmode="group", yaxis_title="Average error (units)")
    return base(fig, 330)


def soldout_share_chart(so):
    so = so.sort_values()
    fig = go.Figure(go.Bar(
        x=so.values, y=list(so.index), orientation="h", marker_color=SAFFRON,
        text=[f"{v * 100:.0f}%" for v in so.values], textposition="outside", cliponaxis=False))
    fig.update_xaxes(tickformat=".0%", range=[0, max(float(so.max()), 0.05) * 1.25], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(showgrid=False)
    return base(fig, 300, legend=False)
