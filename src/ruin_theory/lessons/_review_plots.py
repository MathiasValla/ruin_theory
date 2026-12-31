"""Responsive charts for the last two Foundations experiments."""

from math import ceil

import numpy as np

from ._portfolio_plots import cash, point, scale
from ._svg import figure, line, text


def limits(row, reference, *, compact=False):
    """Two intervals on the same axis. No model line on a hypothetical sample."""
    left, right, base = (19, 327, 244) if compact else (33, 743, 282)
    upper = next(
        v
        for v in (0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.5, 1.0)
        if v >= max(row.wilson[1], row.exact[1], reference or 0)
    )

    def x(v):
        return round(left + (right - left) * v / upper, 2)

    elements = []
    for value in np.linspace(0, upper, 6):
        elements += [
            line(x(value), 32, x(value), base, "grid"),
            text(x(value), base + 21, f"{value * 100:g}%"),
        ]
    elements.append(text(left, 14, "Ruin by year 10 · 95% limits", "axis-title", "start"))
    if reference is not None:
        elements.append(line(x(reference), 32, x(reference), base, "expect"))
    desc = []
    for offset, (name, bounds, style) in enumerate(
        [("Wilson", row.wilson, "score"), ("Clopper–Pearson", row.exact, "exact")]
    ):
        y = (102 if compact else 112) + offset * (106 if compact else 124)
        a, b = map(x, bounds)
        label = f"{bounds[0]:.2%} – {bounds[1]:.2%}"
        elements += [
            text(left, y - 38, name, "axis-title", "start"),
            text(right, y - 38, label, "finish", "end"),
            line(a, y, b, y, style),
            line(a, y - 10, a, y + 10, style + " cap"),
            line(b, y - 10, b, y + 10, style + " cap"),
            point(x(row.fraction), y, "balance", 6),
        ]
        desc.append(f"{name} {label}")
    return figure(elements, f"{row.failures} of {row.size} histories. " + ". ".join(desc), compact)


def repetitions(rows, index, reference, *, compact=False):
    """One vertical Wilson interval per independent batch of 100 paths."""
    left, right, base = (36, 340, 236) if compact else (46, 760, 271)
    high = max(0.5, ceil(10 * max(row.wilson[1] for row in rows)) / 10)
    step = (right - left) / len(rows)

    def y(v):
        return round(base - (base - 36) * v / high, 2)

    elements = [
        text(left, 15, "Wilson limits · 100 histories per batch", "axis-title", "start"),
        f'<rect x="{left + index * step}" y="29" width="{step}" height="{base - 27}" rx="5" fill="#e1e9ff"/>',
    ]
    for tick in range(round(10 * high) + 1):
        cy = y(tick / 10)
        elements += [
            line(left, cy, right, cy),
            text(left - 5, cy + 4, f"{tick * 10}%", "tick", "end"),
        ]
    elements.append(line(left, y(reference), right, y(reference), "expect"))
    for j, row in enumerate(rows):
        a, b = row.wilson
        cx = left + (j + 0.5) * step
        hit = a <= reference <= b
        elements += [
            line(cx, y(a), cx, y(b), "score" if hit else "miss"),
            point(cx, y(row.fraction), "balance" if hit else "after", 4 if compact else 6),
        ]
        if not compact or j == 0 or (j + 1) % 5 == 0 or j == index and j % 5 not in (0, 3):
            elements.append(text(cx, base + 19, j + 1))
    elements.append(text((left + right) / 2, base + 42, "Batch number", "axis-title"))
    return figure(elements, f"Twenty Wilson intervals. Selected batch {index + 1}.", compact)


def inspection_chart(path, obs, year, *, compact=False):
    """Draw the unchanged account behind the retained observations."""
    left, right, base = (35, 336, 239) if compact else (49, 761, 278)
    top = 35
    lo, hi = (year - 1, year) if year else (0, 10)
    keep = (path.times > lo) & (path.times <= hi)
    # The selected window starts at a year-end. Include the reserve there.
    i = np.searchsorted(path.times, lo, side="right") - 1
    j = np.searchsorted(path.times, hi, side="right") - 1

    def balance(k, t):
        return path.reserves[k] + path.premium_rate * (t - path.times[k])

    dates = np.r_[lo, path.times[keep], hi]
    amounts = np.r_[balance(i, lo), path.reserves[keep], balance(j, hi)]
    ticks = scale(min(-1, min(amounts)), max(1, max(amounts)))
    if year and min(amounts) > -0.2 and max(amounts) <= 1:
        ticks = [j / 5 for j in range(-1, 6)]

    def x(t):
        return round(left + (t - lo) * (right - left) / (hi - lo), 2)

    def y(r):
        return round(base - (r - ticks[0]) * (base - top) / (ticks[-1] - ticks[0]), 2)

    elements = [
        text(left, 14, "Reserve (€1,000)", "axis-title", "start"),
        f'<rect x="{left}" y="{y(0)}" width="{right - left}" height="{base - y(0)}" fill="#fff2f6"/>',
    ]
    for tick in ticks:
        elements.extend(
            [
                line(left, y(tick), right, y(tick), "grid" if tick else "axis-zero"),
                text(left - 8, y(tick) + 4, tick, "tick", "end"),
            ]
        )
    for k in range(0, 13 if year else 11, 2 if year and compact else 1):
        elements.append(text(x(lo + k / 12 if year else k), base + 19, k))
    elements.append(
        text(
            (left + right) / 2,
            base + 41,
            f"Months since year {lo}" if year else "Time (years)",
            "axis-title",
        )
    )
    coords = " ".join(f"{x(t)},{y(r)}" for t, r in zip(dates, amounts))
    elements.append(f'<polyline points="{coords}" class="underlying"/>')
    if year and amounts.min() < 0:
        k = int(np.argmin(amounts))
        anchor = "start" if dates[k] < lo + 0.5 else "end"
        elements.append(text(x(dates[k]), y(amounts[k]) + 19, cash(amounts[k]), "loss", anchor))
    for t, r in zip(obs.dates, obs.balances):
        if not lo <= t <= hi:
            continue
        cx, cy = x(t), y(r)
        if t == obs.first:
            elements.append(point(cx, cy, "halo", 11))
        radius = (2.1 if compact else 3.2) if len(obs.dates) > 20 and not year else 5
        elements.append(point(cx, cy, "after" if r < 0 else "finish-dot", radius))
        if year or len(obs.dates) < 20:
            label = f"Year {t:.3f} · {cash(r)}"
            elements.extend(
                [
                    f'<g class="inspect" role="group" tabindex="0" aria-label="{label}">',
                    point(cx, cy, "hit", 9),
                    '<g class="math">',
                    point(cx, cy, "focus-dot", 8),
                    text(right, 14, label, "finish", "end"),
                    "</g></g>",
                ]
            )
    desc = "No negative check." if obs.first is None else f"First negative at year {obs.first:.3f}."
    return figure(
        elements, f"Years {lo} to {hi}. Full record. {desc} Minimum {cash(obs.minimum)}.", compact
    )
