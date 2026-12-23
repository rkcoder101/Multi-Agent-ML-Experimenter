"""Altair charts for the dashboard (pure functions returning chart specs; no I/O).

Design rules (applied to every chart): one accent hue for the item the chart is about
(the selected or leading trial) and a neutral grey for everything else, so identity never
depends on telling several hues apart; a single y-scale; bars start at zero; thin marks
(bars at most 18 px, 2 px lines, 8 px-plus dots); hairline solid gridlines; text in text
inks, never in the data colour; a tooltip on every mark; and every chart has a table
next to it on the page. The accent was checked with the palette validator (contrast
against the white surface >= 3:1). The dashboard uses Streamlit's light theme only.
"""

from __future__ import annotations

import altair as alt
import pandas as pd

ACCENT = "#1b64be"  # validated: lightness band, chroma floor, >= 3:1 on #ffffff
MUTED = "#a3a3a3"  # de-emphasised marks (identity is carried by labels and tooltips)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#ececec"
SEQ = ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # one-hue sequential ramp


FONT = "Source Sans, Source Sans Pro, Helvetica Neue, Arial, sans-serif"


def _base(chart: alt.Chart, height: int) -> alt.Chart:
    return (
        chart.properties(height=height, width="container")
        .configure(font=FONT)
        .configure_view(stroke=None)
        .configure_axis(
            gridColor=GRID,
            gridWidth=1,
            domainColor=GRID,
            tickColor=GRID,
            labelColor=TEXT_2,
            titleColor=TEXT_2,
            labelFontSize=11,
            titleFontSize=11,
            titleFontWeight="normal",
        )
        .configure_legend(labelColor=TEXT_2, titleColor=TEXT_2)
    )


def _emphasis(df: pd.DataFrame, focus: str | None) -> pd.DataFrame:
    df = df.copy()
    df["role"] = ["focus" if t == focus else "other" for t in df["trial"]]
    return df


def _color(focus_label: str):
    return alt.Color(
        "role:N",
        scale=alt.Scale(domain=["focus", "other"], range=[ACCENT, MUTED]),
        legend=None,
        title=focus_label,
    )


def cv_bars(trials: pd.DataFrame, focus: str | None) -> alt.Chart:
    """Mean development-CV macro F1 per trial, with a +/- 1 fold-sd whisker."""
    df = trials[trials["status"] == "completed"].dropna(subset=["mean_cv_macro_f1"])
    df = _emphasis(df, focus)
    df["lo"] = (df["mean_cv_macro_f1"] - df["fold_sd"].fillna(0)).clip(lower=0)
    df["hi"] = (df["mean_cv_macro_f1"] + df["fold_sd"].fillna(0)).clip(upper=1)
    df["label"] = df["trial"] + "  " + df["configuration"].str.slice(0, 48)
    order = df.sort_values("mean_cv_macro_f1", ascending=False)["label"].tolist()
    y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=360))
    tip = [
        alt.Tooltip("trial:N"),
        alt.Tooltip("configuration:N"),
        alt.Tooltip("mean_cv_macro_f1:Q", title="mean CV macro F1", format=".4f"),
        alt.Tooltip("fold_sd:Q", title="fold sd", format=".4f"),
        alt.Tooltip("kind:N"),
    ]
    bars = (
        alt.Chart(df)
        .mark_bar(size=16, cornerRadiusEnd=4)
        .encode(
            x=alt.X(
                "mean_cv_macro_f1:Q",
                title="mean development-CV macro F1",
                scale=alt.Scale(domain=[0, 1]),
            ),
            y=y,
            color=_color("trial"),
            tooltip=tip,
        )
    )
    whisker = (
        alt.Chart(df)
        .mark_rule(color=TEXT, strokeWidth=1.5)
        .encode(x="lo:Q", x2="hi:Q", y=y, tooltip=tip)
    )
    value = (
        alt.Chart(df[df["role"] == "focus"])
        .mark_text(align="left", dx=6, color=TEXT, fontSize=11)
        .encode(x="hi:Q", y=y, text=alt.Text("mean_cv_macro_f1:Q", format=".3f"))
    )
    return _base(bars + whisker + value, height=max(140, 40 * len(df)))


def fold_dots(folds: pd.DataFrame, trials: pd.DataFrame, focus: str | None) -> alt.Chart:
    """Each fold's macro F1 per trial (dots) and the trial mean (tick): fold variability."""
    df = _emphasis(folds, focus)
    means = _emphasis(
        trials.dropna(subset=["mean_cv_macro_f1"])[["trial", "mean_cv_macro_f1"]], focus
    )
    y = alt.Y("trial:N", title=None, sort=sorted(df["trial"].unique().tolist()))
    dots = (
        alt.Chart(df)
        .mark_circle(size=80, opacity=1, stroke="#ffffff", strokeWidth=2)
        .encode(
            x=alt.X("macro_f1:Q", title="fold macro F1", scale=alt.Scale(zero=False)),
            y=y,
            color=_color("trial"),
            tooltip=[
                alt.Tooltip("trial:N"),
                alt.Tooltip("fold:O"),
                alt.Tooltip("macro_f1:Q", format=".4f"),
            ],
        )
    )
    ticks = (
        alt.Chart(means)
        .mark_tick(thickness=2, size=18, color=TEXT)
        .encode(
            x="mean_cv_macro_f1:Q",
            y=y,
            tooltip=[alt.Tooltip("mean_cv_macro_f1:Q", title="mean", format=".4f")],
        )
    )
    return _base(dots + ticks, height=max(140, 40 * df["trial"].nunique()))


def best_so_far(progress: pd.DataFrame) -> alt.Chart:
    """Best mean CV macro F1 after each completed trial (line) and each trial (dots)."""
    x = alt.X(
        "trial:O", title="trial (in order of completion)", sort=None, axis=alt.Axis(labelAngle=0)
    )
    line = (
        alt.Chart(progress)
        .mark_line(color=ACCENT, strokeWidth=2, interpolate="step-after")
        .encode(x=x, y=alt.Y("best:Q", title="mean CV macro F1", scale=alt.Scale(zero=False)))
    )
    dots = (
        alt.Chart(progress)
        .mark_circle(size=70, color=MUTED, opacity=1, stroke="#ffffff", strokeWidth=2)
        .encode(
            x=x,
            y="this:Q",
            tooltip=[
                alt.Tooltip("trial:N"),
                alt.Tooltip("this:Q", title="this trial", format=".4f"),
                alt.Tooltip("best:Q", title="best so far", format=".4f"),
            ],
        )
    )
    end = progress.tail(1)
    label = (
        alt.Chart(end)
        .mark_text(align="left", dx=8, dy=-8, color=TEXT, fontSize=11)
        .encode(x=x, y="best:Q", text=alt.Text("best:Q", format=".3f"))
    )
    return _base(line + dots + label, height=220)


def time_vs_score(trials: pd.DataFrame, focus: str | None) -> alt.Chart:
    """Training time (all folds) against mean CV macro F1."""
    df = trials[trials["status"] == "completed"].dropna(subset=["mean_cv_macro_f1"])
    df = _emphasis(df, focus)
    pts = (
        alt.Chart(df)
        .mark_circle(size=90, opacity=1, stroke="#ffffff", strokeWidth=2)
        .encode(
            x=alt.X("fit_seconds:Q", title="training time, all folds (s)"),
            y=alt.Y("mean_cv_macro_f1:Q", title="mean CV macro F1", scale=alt.Scale(zero=False)),
            color=_color("trial"),
            tooltip=[
                alt.Tooltip("trial:N"),
                alt.Tooltip("configuration:N"),
                alt.Tooltip("fit_seconds:Q", format=".3f"),
                alt.Tooltip("mean_cv_macro_f1:Q", format=".4f"),
            ],
        )
    )
    labels = (  # selective: only the highlighted trial; the rest are in the tooltip and table
        alt.Chart(df[df["role"] == "focus"])
        .mark_text(align="left", dx=9, color=TEXT, fontSize=11)
        .encode(x="fit_seconds:Q", y="mean_cv_macro_f1:Q", text="trial:N")
    )
    return _base(pts + labels, height=240)


def handoff_lanes(df: pd.DataFrame, lanes: list[str]) -> alt.Chart:
    """Swimlane: one row per participant; each message is a dot in its sender's lane and
    a thin connector to the recipient's lane, in event order."""
    y = alt.Y(
        "from:N",
        sort=lanes,
        title=None,
        scale=alt.Scale(domain=lanes),
        axis=alt.Axis(labelLimit=200),
    )
    tip = [
        alt.Tooltip("seq:Q", title="event"),
        alt.Tooltip("time:N"),
        alt.Tooltip("from:N"),
        alt.Tooltip("to:N"),
        alt.Tooltip("kind:N"),
        alt.Tooltip("summary:N"),
    ]
    links = df[df["to"].isin(lanes) & (df["to"] != df["from"])]
    rules = (
        alt.Chart(links)
        .mark_rule(color=MUTED, strokeWidth=1)
        .encode(
            x=alt.X("seq:Q", title="event sequence", axis=alt.Axis(format="d", tickMinStep=1)),
            y=alt.Y("from:N", sort=lanes, scale=alt.Scale(domain=lanes), title=None),
            y2="to:N",
            tooltip=tip,
        )
    )
    df = df.assign(role=["other" if f == "Engine (tools)" else "focus" for f in df["from"]])
    dots = (
        alt.Chart(df)
        .mark_circle(size=70, opacity=1, stroke="#ffffff", strokeWidth=2)
        .encode(x="seq:Q", y=y, color=_color("sender"), tooltip=tip)
    )
    return _base(rules + dots, height=40 * len(lanes) + 40)


def confusion(cm: dict) -> alt.Chart:
    """2x2 confusion matrix (rows: true class, columns: predicted class)."""
    labels = [str(x) for x in cm["labels"]]
    rows = []
    total = sum(sum(r) for r in cm["matrix"]) or 1
    for i, t in enumerate(labels):
        for j, p in enumerate(labels):
            n = cm["matrix"][i][j]
            # field names avoid "true"/"false": Vega parses those as boolean literals
            rows.append({"actual": t, "predicted": p, "n": n, "share": n / total})
    df = pd.DataFrame(rows)
    dark_from = (df["n"].max() or 1) * 0.7  # cells dark enough for white text
    base = alt.Chart(df).encode(
        x=alt.X("predicted:N", sort=labels, title="predicted class", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("actual:N", sort=labels, title="true class"),
    )
    cells = base.mark_rect(stroke="#ffffff", strokeWidth=2).encode(
        color=alt.Color("n:Q", scale=alt.Scale(range=SEQ[:4]), legend=None),
        tooltip=[
            alt.Tooltip("actual:N", title="true class"),
            alt.Tooltip("predicted:N", title="predicted class"),
            alt.Tooltip("n:Q", title="rows"),
            alt.Tooltip("share:Q", format=".1%"),
        ],
    )
    text = base.mark_text(fontSize=14).encode(  # a value condition: no second colour scale
        text="n:Q",
        color=alt.condition(alt.datum.n > dark_from, alt.value("#ffffff"), alt.value(TEXT)),
    )
    return _base(cells + text, height=200)
