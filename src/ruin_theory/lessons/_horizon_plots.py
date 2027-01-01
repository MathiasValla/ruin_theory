"""Event plots. Keep both sides of every payment at the same time."""

import numpy as np
from ._horizons import history
from ._svg import figure, line, text
from ._comparisons import COLORS


def ledger_plot(u, end, compact, *, freeze=False, area=False):
    p = history(u, end)
    left, right, top, bottom = (44, 332, 30, 235) if compact else (68, 750, 36, 274)
    lo = min(-0.5, p.minimum_reserve)
    hi = max(1, p.reserves.max())

    def x(t):
        return left + (right - left) * t / end

    def y(r):
        return bottom - (bottom - top) * (r - lo) / (hi - lo)

    title = "Reserve (€1,000)"
    parts = [
        text(left, 16, title, "axis-title", "start"),
        text((left + right) / 2, bottom + 42, "Time (years)", "axis-title"),
    ]
    for t in np.linspace(0, end, 5):
        parts.append(text(x(t), bottom + 19, f"{t:.3g}"))
    for v in [lo, 0, hi]:
        parts.extend(
            [line(left, y(v), right, y(v)), text(left - 5, y(v) + 4, f"{v:.2f}", anchor="end")]
        )
    for a, b, r, s in zip(p.times[:-1], p.times[1:], p.reserves[:-1], p.reserves[1:], strict=True):
        if b > a and r < 0:
            stop = min(b, a - r / 1.25)
            bottom1 = y(r) if area else bottom
            bottom2 = y(min(0, s)) if area else bottom
            parts.append(
                f'<polygon points="{x(a)},{y(0)} {x(a)},{bottom1} {x(stop)},{bottom2} {x(stop)},{y(0)}" fill="#ec6995" opacity=".36"/>'
            )
        color = COLORS[2] if a == b and s < r else COLORS[0]
        parts.append(
            f'<path d="M{x(a)} {y(r)} L{x(b)} {y(s)}" stroke="{color}" stroke-width="2.7"/>'
        )
    parts.append(line(left, y(0), right, y(0), "axis-zero"))
    if freeze:
        for v in (p.surplus_before_ruin, -p.deficit_at_ruin):
            parts.append(f'<circle cx="{x(1)}" cy="{y(v)}" r="5" fill="{COLORS[2]}"/>')
    return figure(parts, f"Initial reserve {u:g}. End time {end:g}. Minimum {lo:g}.", compact)


def histogram(g, i, compact):
    left, right, top, bottom = (50, 332, 30, 235) if compact else (68, 750, 36, 274)
    width = (right - left) / 20

    # Keep the censored category separate so its large mass cannot flatten the bins.
    def y(v):
        return bottom - (bottom - top) * v / 0.07

    parts = [text(left, 16, "First failure · all accounts", "axis-title", "start")]
    for v in (0, 0.02, 0.04, 0.06):
        parts.extend(
            [line(left, y(v), right, y(v)), text(left - 6, y(v) + 4, f"{v:.0%}", anchor="end")]
        )
    for j, (obs, exact) in enumerate(g.values.T):
        x = left + (j + 0.5) * width
        parts.append(
            f'<rect x="{x - 0.4 * width}" y="{y(obs)}" width="{0.8 * width}" height="{bottom - y(obs)}" fill="{COLORS[0]}" opacity="{1 if j == i else 0.48}"/>'
        )
        parts.append(f'<circle cx="{x}" cy="{y(exact)}" r="3" fill="{COLORS[1]}"/>')
        if j in (0, 4, 9, 14, 19):
            parts.append(text(x, bottom + 18, str(j + 1)))
    parts.append(
        text(
            (left + right) / 2,
            bottom + 41,
            f"Year · still safe at 20: {1 - g.values[0].sum():.3%}",
            "axis-title",
        )
    )
    return figure(
        parts, "Yearly first failures in the original cohort. Survivors reported below.", compact
    )
