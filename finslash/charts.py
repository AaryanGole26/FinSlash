"""Charts. One place for colours and axes so every page looks the same."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"
GOOD, WARN, BAD = "#0aac23", "#fbb315", "#dc3c3d"
INK, INK2, GRID = "#14213a", "#5b6577", "#e7eaf0"
FONT = "Public Sans, sans-serif"


def _style(c, height=240):
    return (c.properties(height=height, background="#ffffff").configure_view(stroke=None)
            .configure_axis(gridColor=GRID, domainColor=GRID, tickColor=GRID, labelColor=INK2, titleColor=INK2, labelFont=FONT, titleFont=FONT,
                            titleFontWeight="normal", labelFontSize=12, titleFontSize=12)
            .configure_legend(labelColor=INK, labelFont=FONT, labelFontSize=12, title=None, orient="top")
            .configure_text(font=FONT, fontSize=12, color=INK))


def risk_curve(curve: np.ndarray):
    d = pd.DataFrame({"month": np.arange(1, len(curve) + 1), "chance": 100 * curve})
    top = max(5.0, float(d["chance"].max()) * 1.2)
    base = alt.Chart(d).encode(x=alt.X("month:Q", title="Months after payout", axis=alt.Axis(grid=False, values=list(range(0, 61, 12)))),
                               y=alt.Y("chance:Q", title="Futures in default, %", scale=alt.Scale(domain=[0, top])),
                               tooltip=[alt.Tooltip("month", title="Month"), alt.Tooltip("chance", title="In default, %", format=".1f")])
    end = base.transform_filter(alt.datum.month == len(curve))
    return _style(base.mark_area(color=BLUE, opacity=0.1) + base.mark_line(color=BLUE, strokeWidth=2) + end.mark_circle(size=80, color=BLUE)
                  + end.mark_text(align="right", dx=-8, dy=-12, fontWeight=600).encode(text=alt.Text("chance:Q", format=".1f"))
                  + base.mark_point(size=300, opacity=0))


def buffer_fan(fan: np.ndarray):
    d = pd.DataFrame(fan, columns=["low", "mid", "high"]).assign(month=np.arange(1, len(fan) + 1))
    x = alt.X("month:Q", title="Months after payout", axis=alt.Axis(grid=False, values=list(range(0, 61, 12))))
    tip = [alt.Tooltip("month", title="Month"), alt.Tooltip("high", title="Lucky (1 in 10)", format=".1f"),
           alt.Tooltip("mid", title="Middle", format=".1f"), alt.Tooltip("low", title="Unlucky (1 in 10)", format=".1f")]
    b = alt.Chart(d)
    band = b.mark_area(color=BLUE, opacity=0.13).encode(x=x, y=alt.Y("low:Q", title="Savings, in months of outgoings"), y2="high:Q")
    mid = b.mark_line(color=BLUE, strokeWidth=2).encode(x=x, y="mid:Q")
    zero = alt.Chart(pd.DataFrame({"y": [0]})).mark_rule(color=INK2, strokeDash=[6, 4], strokeWidth=1.5).encode(y="y:Q")
    return _style(band + zero + mid + b.mark_point(size=300, opacity=0).encode(x=x, y="mid:Q", tooltip=tip))


def repayment(s: pd.DataFrame, currency: str):
    y = s.assign(year=(s["month"] - 1) // 12 + 1).groupby("year")[["interest", "principal"]].sum().reset_index()
    d = y.melt("year", var_name="part", value_name="paid")
    d["part"] = d["part"].map({"interest": "Interest", "principal": "Principal"})
    c = alt.Chart(d).mark_bar(size=min(24, 420 / len(y)), stroke="#ffffff", strokeWidth=1).encode(
        x=alt.X("year:Q", title="Year", scale=alt.Scale(domain=[0.4, len(y) + 0.6]), axis=alt.Axis(grid=False, tickMinStep=1)),
        y=alt.Y("paid:Q", title=f"Paid in the year, {currency}", axis=alt.Axis(format="~s")),
        color=alt.Color("part:N", scale=alt.Scale(domain=["Principal", "Interest"], range=[BLUE, ORANGE])),
        order=alt.Order("part:N", sort="descending"),
        tooltip=[alt.Tooltip("year", title="Year"), alt.Tooltip("part", title="Part"), alt.Tooltip("paid", title="Paid", format=",.0f")])
    return _style(c)


def contributions(ex: pd.DataFrame):
    d = ex.assign(points=100 * ex["effect"], way=np.where(ex["effect"] >= 0, "Raises the score", "Lowers the score"))
    lim = max(5.0, float(d["points"].abs().max()) * 1.35)
    y = alt.Y("feature:N", title=None, sort=alt.EncodingSortField("effect", order="descending"), axis=alt.Axis(labelLimit=260, grid=False))
    x = alt.X("points:Q", title="Effect on the score, points", scale=alt.Scale(domain=[-lim, lim]))
    b = alt.Chart(d)
    bars = b.mark_bar(size=18, cornerRadiusEnd=4).encode(x=x, y=y, color=alt.Color("way:N", scale=alt.Scale(domain=["Raises the score", "Lowers the score"], range=[BLUE, ORANGE])),
                                                         tooltip=[alt.Tooltip("feature", title="Input"), alt.Tooltip("points", title="Points", format="+.1f")])
    t = lambda q, al, dx: b.transform_filter(q).mark_text(align=al, dx=dx).encode(x=x, y=y, text=alt.Text("points:Q", format="+.1f"))  # noqa: E731
    return _style(bars + t(alt.datum.points >= 0, "left", 5) + t(alt.datum.points < 0, "right", -5), 190)


def loss_curve(losses: np.ndarray, var99: float, currency: str):
    """Chance of losing at least a given amount."""
    hi = max(float(np.quantile(losses, 0.999)), var99 * 1.15, 1.0)
    x = np.linspace(hi / 200, hi, 200)
    s = np.sort(losses)
    d = pd.DataFrame({"loss": x, "chance": 100 * (1 - np.searchsorted(s, x, side="left") / len(s))})
    b = alt.Chart(d).encode(x=alt.X("loss:Q", title=f"Loss over five years, {currency}", axis=alt.Axis(format="~s", grid=False, tickCount=6), scale=alt.Scale(domain=[0, hi], nice=False)),
                            y=alt.Y("chance:Q", title="Futures losing at least this, %"),
                            tooltip=[alt.Tooltip("loss", title="Loss of at least", format=",.0f"), alt.Tooltip("chance", title="Chance, %", format=".1f")])
    ref = pd.DataFrame({"loss": [var99], "y": [float(d["chance"].max()) * 0.9], "t": ["1 in 100"]})
    rule = alt.Chart(ref).mark_rule(color=INK2, strokeDash=[6, 4], strokeWidth=1.5).encode(x="loss:Q")
    label = alt.Chart(ref).mark_text(align="right", dx=-6, fontWeight=600).encode(x="loss:Q", y="y:Q", text="t:N")
    return _style(b.mark_area(color=BLUE, opacity=0.1, interpolate="step-after") + rule + b.mark_line(color=BLUE, strokeWidth=2, interpolate="step-after") + label
                  + b.mark_point(size=200, opacity=0))


def group_dots(g: pd.DataFrame):
    order = g["group"].tolist()
    y = alt.Y("group:N", title=None, sort=order, axis=alt.Axis(grid=False, labelLimit=180))
    x = alt.X("rate:Q", title="Approved, %", scale=alt.Scale(domain=[0, 100]))
    tip = [alt.Tooltip("group", title="Group"), alt.Tooltip("n", title="Applicants"), alt.Tooltip("rate", title="Approved, %", format=".0f"),
           alt.Tooltip("low", title="Low end, %", format=".0f"), alt.Tooltip("high", title="High end, %", format=".0f")]
    b = alt.Chart(g).encode(y=y)
    return _style(b.mark_rule(color=BLUE, strokeWidth=2, opacity=0.45).encode(x=alt.X("low:Q", title="Approved, %"), x2="high:Q")
                  + b.mark_circle(size=110, color=BLUE, opacity=1).encode(x=x, tooltip=tip)
                  + b.mark_text(dy=-13).encode(x=x, text=alt.Text("rate:Q", format=".0f")), 34 * len(g) + 50)


def calibration(cal: list[dict]):
    d = pd.DataFrame(cal).assign(score=lambda t: 100 * t["score"], approved=lambda t: 100 * t["approved"])
    sc = alt.Scale(domain=[0, 100])
    line = alt.Chart(pd.DataFrame({"score": [0, 100], "approved": [0, 100]})).mark_line(color=INK2, strokeDash=[6, 4], strokeWidth=1.5).encode(
        x=alt.X("score:Q", scale=sc), y=alt.Y("approved:Q", scale=sc))
    dots = alt.Chart(d).mark_circle(size=130, color=BLUE, opacity=1, stroke="#ffffff", strokeWidth=2).encode(
        x=alt.X("score:Q", title="Score the model gave", scale=sc, axis=alt.Axis(grid=False)), y=alt.Y("approved:Q", title="Really approved, %", scale=sc),
        tooltip=[alt.Tooltip("score", title="Average score", format=".0f"), alt.Tooltip("approved", title="Really approved, %", format=".0f"), alt.Tooltip("n", title="Applications", format=".0f")])
    return _style(line + dots, 280)
