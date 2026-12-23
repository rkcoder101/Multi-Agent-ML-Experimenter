"""Static SVG charts of the benchmark, built only from persisted raw rows (no extra
dependency; SVG renders on GitHub and in Markdown viewers).

Encoding rules: one fixed colour *and* one marker shape per strategy, in the same order in
every chart (validated categorical slots 1-4; colours below 3:1 contrast are relieved by
the shape, the legend, axis labels and the tables in the report). Thin marks, recessive
grid, a single y-axis per chart, text in text colours only. Charts with no data say so
instead of drawing an empty frame.
"""

from __future__ import annotations

import math
import statistics
from html import escape

from experimentlab.benchmark.protocol import STRATEGIES, STRATEGY_LABELS

COLOR = dict(zip(STRATEGIES, ("#257de0", "#f47230", "#00b894", "#f2a600"), strict=True))
SHAPE = dict(zip(STRATEGIES, ("circle", "square", "diamond", "triangle"), strict=True))
TEXT, TEXT2, GRID, SURFACE = "#191919", "#5f5f5f", "#e3e5e8", "#ffffff"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"
RAMP = ("#1b64be", "#6aabf1", "#cce3fd")  # ordinal blue (time components)


class Svg:
    def __init__(self, width: int, height: int, title: str, subtitle: str = ""):
        self.w, self.h = width, height
        self.parts: list[str] = [
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="{SURFACE}"/>',
            self._text(16, 24, title, size=15, weight=600),
        ]
        if subtitle:
            self.parts.append(self._text(16, 43, subtitle, size=12, color=TEXT2))

    @staticmethod
    def _text(x, y, s, *, size=11, color=TEXT, anchor="start", weight=400, rotate=None):
        rot = f' transform="rotate({rotate} {x:.1f} {y:.1f})"' if rotate else ""
        return (
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'font-weight="{weight}" text-anchor="{anchor}"{rot}>{escape(str(s))}</text>'
        )

    def text(self, *a, **k):
        self.parts.append(self._text(*a, **k))

    def line(self, x1, y1, x2, y2, color=GRID, width=1.0, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" '
            f'stroke-width="{width}"{d}/>'
        )

    def rect(self, x, y, w, h, color, rx=2):
        self.parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{color}"/>'
        )

    def polyline(self, pts, color, width=2.0):
        p = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
        self.parts.append(
            f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="{width}" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )

    def marker(self, x, y, strategy, *, r=4.5, hollow=False):
        c = COLOR[strategy]
        fill, stroke = (SURFACE, c) if hollow else (c, SURFACE)
        sw = 1.6 if hollow else 1.5
        shape = SHAPE[strategy]
        if shape == "circle":
            el = f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}"'
        elif shape == "square":
            el = f'<rect x="{x - r:.1f}" y="{y - r:.1f}" width="{2 * r}" height="{2 * r}"'
        elif shape == "diamond":
            q = r * 1.3
            el = f'<polygon points="{x},{y - q} {x + q},{y} {x},{y + q} {x - q},{y}"'
        else:
            q = r * 1.25
            el = f'<polygon points="{x},{y - q} {x + q},{y + q * 0.8} {x - q},{y + q * 0.8}"'
        self.parts.append(f'{el} fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def legend(self, strategies, y, x=16):
        for s in strategies:
            self.marker(x + 5, y - 4, s)
            label = STRATEGY_LABELS[s]
            self.text(x + 15, y, label, size=11, color=TEXT)
            x += 24 + 6.3 * len(label)

    def render(self) -> str:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}" role="img">'
            + "".join(self.parts)
            + "</svg>\n"
        )


def _present(rows) -> list[str]:
    return [s for s in STRATEGIES if any(r["strategy"] == s for r in rows)]


def _nice(lo: float, hi: float, n: int = 5) -> list[float]:
    span = max(hi - lo, 1e-9)
    step = 10 ** math.floor(math.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (step * m) <= n:
            step *= m
            break
    start = math.floor(lo / step) * step
    ticks = []
    v = start
    while v <= hi + step * 0.5:
        ticks.append(round(v, 10))
        v += step
    return ticks


def _empty(title: str, why: str) -> str:
    s = Svg(640, 120, title)
    s.text(16, 80, why, size=12, color=TEXT2)
    return s.render()


# ----------------------------------------------------------------------------- charts


def metric_by_task(rows, metric="holdout_macro_f1", label="Holdout macro F1") -> str:
    """Dot plot: one panel per task; each seed a hollow marker, the mean a filled one."""
    tasks = sorted({r["task_id"] for r in rows})
    strat = _present(rows)
    vals = [r[metric] for r in rows if r.get(metric) is not None]
    title = f"{label} by task and strategy"
    if not vals:
        return _empty(title, f"No {label.lower()} recorded yet.")
    lo, hi = min(vals), max(vals)
    ticks = _nice(max(0.0, lo - 0.02), min(1.0, hi + 0.02), 4)
    lo, hi = ticks[0], ticks[-1]
    pw, gap, left, top, rowh = 230, 44, 170, 78, 26
    width = max(640, left + len(tasks) * (pw + gap))
    height = top + len(strat) * rowh + 70
    s = Svg(width, height, title, "hollow = one seed; filled = mean over seeds; one panel per task")
    for i, task in enumerate(tasks):
        x0 = left + i * (pw + gap)
        s.text(x0, top - 12, task, size=12, weight=600)

        def X(v, x0=x0):
            return x0 + (v - lo) / (hi - lo) * pw

        for t in ticks:
            s.line(X(t), top - 4, X(t), top + len(strat) * rowh, GRID)
            s.text(
                X(t),
                top + len(strat) * rowh + 14,
                f"{t:.2f}",
                size=10,
                color=TEXT2,
                anchor="middle",
            )
        for j, st in enumerate(strat):
            y = top + j * rowh + rowh / 2
            if i == 0:
                s.text(left - 10, y + 4, STRATEGY_LABELS[st], anchor="end")
            pts = [
                r[metric]
                for r in rows
                if r["task_id"] == task and r["strategy"] == st and r.get(metric) is not None
            ]
            for v in pts:
                s.marker(X(v), y, st, r=4, hollow=True)
            if pts:
                s.marker(X(statistics.fmean(pts)), y, st, r=5)
            else:
                s.text(x0 + 4, y + 4, "no completed run", size=10, color=TEXT2)
    s.text(
        left + (width - left) / 2 - gap, height - 26, label, size=11, color=TEXT2, anchor="middle"
    )
    s.legend(strat, height - 8)
    return s.render()


def quality_vs_time(rows, metric="holdout_macro_f1", label="Holdout macro F1") -> str:
    pts = [r for r in rows if r.get(metric) is not None and r.get("wall_seconds")]
    title = f"{label} versus wall-clock time per run"
    if not pts:
        return _empty(title, "No runs with both a score and a wall time yet.")
    strat = _present(pts)
    W, H, L, T, R, B = 720, 420, 64, 60, 24, 70
    xs = [math.log10(r["wall_seconds"]) for r in pts]
    ys = [r[metric] for r in pts]
    xlo, xhi = (
        math.floor(min(xs) * 2) / 2,
        math.ceil(max(xs) * 2) / 2 + (0.5 if min(xs) == max(xs) else 0),
    )
    yt = _nice(max(0.0, min(ys) - 0.02), min(1.0, max(ys) + 0.02), 5)
    s = Svg(W, H, title, "x axis is logarithmic; one marker per run (task x seed)")
    pw, ph = W - L - R, H - T - B

    def X(v):
        return L + (v - xlo) / (xhi - xlo) * pw

    def Y(v):
        return T + ph - (v - yt[0]) / (yt[-1] - yt[0]) * ph

    for t in yt:
        s.line(L, Y(t), L + pw, Y(t))
        s.text(L - 8, Y(t) + 4, f"{t:.2f}", size=10, color=TEXT2, anchor="end")
    e = xlo
    while e <= xhi + 1e-9:
        s.line(X(e), T, X(e), T + ph)
        sec = 10**e
        s.text(
            X(e),
            T + ph + 15,
            f"{sec:.0f} s" if sec >= 1 else f"{sec:.1f} s",
            size=10,
            color=TEXT2,
            anchor="middle",
        )
        e += 0.5
    for r in pts:
        s.marker(X(math.log10(r["wall_seconds"])), Y(r[metric]), r["strategy"])
    s.text(
        L + pw / 2,
        H - 30,
        "wall-clock seconds per run (log scale)",
        size=11,
        color=TEXT2,
        anchor="middle",
    )
    s.text(18, T + ph / 2, label, size=11, color=TEXT2, anchor="middle", rotate=-90)
    s.legend(strat, H - 8)
    return s.render()


def tokens_by_architecture(rows) -> str:
    llm = [r for r in rows if r["strategy"] in ("llm_single_agent", "llm_multi_agent")]
    title = "Reported tokens per run: single agent vs multi-agent"
    vals = [r for r in llm if r.get("total_tokens") is not None]
    if not vals:
        return _empty(title, "No LLM runs with reported token counts yet.")
    tasks = sorted({r["task_id"] for r in vals})
    strat = _present(vals)
    left, top, barh, pw, head = 170, 64, 16, 470, 20
    height = top + len(tasks) * (len(strat) * (barh + 6) + 18 + head) + 60
    s = Svg(
        left + pw + 90,
        height,
        title,
        "bar = mean over seeds; markers = individual runs; prompt + generated tokens",
    )
    hi = max(r["total_tokens"] for r in vals)
    ticks = _nice(0, hi, 4)

    def X(v):
        return left + v / ticks[-1] * pw

    y = top
    bottom = top + len(tasks) * (len(strat) * (barh + 6) + 18 + head)
    for t in ticks:
        s.line(X(t), top - 4, X(t), bottom - 14)
        s.text(X(t), bottom, f"{t / 1000:.0f}k", size=10, color=TEXT2, anchor="middle")
    for task in tasks:
        s.text(16, y + 12, task, size=12, weight=600)
        y += head
        for st in strat:
            rs = [r["total_tokens"] for r in vals if r["task_id"] == task and r["strategy"] == st]
            if rs:
                m = statistics.fmean(rs)
                s.rect(left, y, X(m) - left, barh, COLOR[st])
                s.text(X(max(rs)) + 10, y + 12, f"mean {m / 1000:.1f}k", size=10, color=TEXT)
                for v in rs:
                    s.marker(X(v), y + barh / 2, st, r=3.5, hollow=True)
            s.text(left - 8, y + 12, STRATEGY_LABELS[st], anchor="end", size=10, color=TEXT2)
            y += barh + 6
        y += 18
    s.legend(strat, height - 10)
    return s.render()


def time_breakdown(rows) -> str:
    strat = _present(rows)
    title = "Where the wall-clock time goes (mean per run)"
    have = [r for r in rows if r.get("wall_seconds")]
    if not have:
        return _empty(title, "No completed runs yet.")
    left, top, barh, pw = 190, 70, 20, 450
    height = top + len(strat) * (barh + 14) + 70
    s = Svg(
        left + pw + 120,
        height,
        title,
        "training = CV fits + predictions; model inference = LLM calls; other = the rest",
    )
    comps = []
    for st in strat:
        rs = [r for r in have if r["strategy"] == st]
        wall = statistics.fmean(r["wall_seconds"] for r in rs)
        tr = statistics.fmean(r.get("training_seconds") or 0 for r in rs)
        inf = statistics.fmean(r.get("inference_seconds") or 0 for r in rs)
        comps.append((st, tr, inf, max(0.0, wall - tr - inf), wall))
    hi = max(c[4] for c in comps)
    ticks = _nice(0, hi, 4)

    def X(v):
        return left + v / ticks[-1] * pw

    bottom = top + len(strat) * (barh + 14)
    for t in ticks:
        s.line(X(t), top - 6, X(t), bottom - 8)
        s.text(X(t), bottom + 6, f"{t:.0f} s", size=10, color=TEXT2, anchor="middle")
    for i, (st, tr, inf, other, wall) in enumerate(comps):
        y = top + i * (barh + 14)
        s.marker(left - 12, y + barh / 2, st)
        s.text(left - 24, y + 14, STRATEGY_LABELS[st], anchor="end")
        x = left
        for v, c in zip((tr, inf, other), RAMP, strict=True):
            seg = X(v) - left
            if seg > 0:
                s.rect(x, y, seg - 2 if seg > 3 else seg, barh, c, rx=1)  # 2px surface gap
                x += seg
        s.text(X(wall) + 6, y + 14, f"{wall:.0f} s", size=10)
    lx = 16
    for name, c in zip(
        ("training", "model inference", "other (setup, audit, I/O)"), RAMP, strict=True
    ):
        s.rect(lx, height - 20, 12, 12, c, rx=1)
        s.text(lx + 16, height - 10, name)
        lx += 30 + 6.3 * len(name)
    return s.render()


def best_so_far(rows) -> str:
    title = "Best development-CV macro F1 so far, by candidate attempt"
    have = [r for r in rows if r.get("cv_trajectory")]
    if not have:
        return _empty(title, "No trajectories recorded yet.")
    tasks = sorted({r["task_id"] for r in have})
    strat = _present(have)
    n = max(len(r["cv_trajectory"]) for r in have)
    vals = [v for r in have for v in r["cv_trajectory"] if v is not None]
    yt = _nice(max(0.0, min(vals) - 0.02), min(1.0, max(vals) + 0.02), 4)
    pw, ph, gap, L, T = 230, 190, 40, 60, 78
    W = max(640, L + len(tasks) * (pw + gap))
    H = T + ph + 70
    s = Svg(W, H, title, "mean over seeds; attempt 0 = fixed baselines; development CV only")
    for i, task in enumerate(tasks):
        x0 = L + i * (pw + gap)
        s.text(x0, T - 12, task, size=12, weight=600)

        def X(k, x0=x0):
            return x0 + k / max(n - 1, 1) * pw

        def Y(v):
            return T + ph - (v - yt[0]) / (yt[-1] - yt[0]) * ph

        for t in yt:
            s.line(x0, Y(t), x0 + pw, Y(t))
            if i == 0:
                s.text(x0 - 6, Y(t) + 4, f"{t:.2f}", size=10, color=TEXT2, anchor="end")
        for k in range(n):
            s.text(X(k), T + ph + 15, str(k), size=10, color=TEXT2, anchor="middle")
        for st in strat:
            trajs = [
                r["cv_trajectory"] for r in have if r["task_id"] == task and r["strategy"] == st
            ]
            pts = []
            # carry a seed's last best forward, but never past the strategy's own last attempt
            last = max((len(t) for t in trajs), default=0)
            for k in range(last):
                col = [t[k] if k < len(t) else t[-1] for t in trajs if t and t[0] is not None]
                col = [v for v in col if v is not None]
                if col:
                    pts.append((X(k), Y(statistics.fmean(col))))
            if len(pts) > 1:
                s.polyline(pts, COLOR[st])
            if pts:
                s.marker(*pts[-1], st, r=4)
    s.text(
        L + (W - L) / 2 - gap, H - 28, "candidate attempt", size=11, color=TEXT2, anchor="middle"
    )
    s.legend(strat, H - 8)
    return s.render()


def completion(rows) -> str:
    strat = _present(rows)
    title = "Run outcomes per strategy"
    if not rows:
        return _empty(title, "No cells.")
    left, top, barh, pw = 190, 70, 20, 360
    height = top + len(strat) * (barh + 14) + 60
    s = Svg(
        left + pw + 330,
        height,
        title,
        "bar = share of planned runs that completed (engine status COMPLETED)",
    )

    def X(v):
        return left + v * pw

    bottom = top + len(strat) * (barh + 14)
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        s.line(X(t), top - 6, X(t), bottom - 8)
        s.text(X(t), bottom + 6, f"{t:.0%}", size=10, color=TEXT2, anchor="middle")
    for i, st in enumerate(strat):
        rs = [r for r in rows if r["strategy"] == st]
        done = sum(bool(r.get("completed")) for r in rs)
        nosel = sum(not r.get("selection_locked") for r in rs)
        fallback = sum(not r.get("completed") and bool(r.get("selection_locked")) for r in rs)
        y = top + i * (barh + 14)
        s.marker(left - 12, y + barh / 2, st)
        s.text(left - 24, y + 14, STRATEGY_LABELS[st], anchor="end")
        s.rect(left, y, pw, barh, "#f1f2f4", rx=2)
        if done:
            s.rect(left, y, X(done / len(rs)) - left, barh, COLOR[st])
        s.text(
            left + pw + 8,
            y + 14,
            f"{done}/{len(rs)} completed · {len(rs) - done} failed ({fallback} with a fallback "
            f"selection, {nosel} without)",
            size=10,
        )
    return s.render()


CHARTS = {
    "holdout_by_task.svg": metric_by_task,
    "quality_vs_time.svg": quality_vs_time,
    "tokens_by_architecture.svg": tokens_by_architecture,
    "time_breakdown.svg": time_breakdown,
    "best_so_far_cv.svg": best_so_far,
    "completion.svg": completion,
}
