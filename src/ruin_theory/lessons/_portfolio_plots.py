"""Linked classroom displays for F06–F08. Amounts in the model are in €1,000."""

from math import ceil, floor

import numpy as np

from ._svg import figure, line, text


def cash(amount):
    """Report a model amount in euros, preserving cents for simulated values."""
    value = abs(amount) * 1000
    return ("−" if amount < 0 else "") + (
        f"€{value:,.0f}" if abs(value - round(value)) < 1e-8 else f"€{value:,.2f}"
    )


def point(x, y, kind="balance", r=5):
    return f'<circle cx="{x}" cy="{y}" r="{r}" class="{kind}"/>'


def scale(low, high):
    spacing = next(h for h in (1, 2, 3, 5, 10, 20, 50, 100) if (high - low) / h <= 6)
    return range(floor(low / spacing) * spacing, ceil(high / spacing) * spacing + 1, spacing)


def trajectory(path, *, compact=False, mean=None, walk=None, closing=False, extra=0):
    """Use both sides of each claim in continuous time, only single dots in claim time."""
    width, height, left, right = (350, 286, 35, 17) if compact else (780, 330, 51, 25)
    top, base = 38, height - 48
    end = width - right
    is_walk = walk is not None
    xs = np.arange(len(walk.levels)) if is_walk else path.times
    ys = walk.levels if is_walk else path.reserves
    limit = path.initial_capital if is_walk else 0
    ref = [] if mean is None else list(mean)
    ticks = scale(min(-1, min(ys), *ref), max(4, max(ys) + extra, *ref))

    def x(v):
        return round(left + (end - left) * v / max(xs[-1], 1), 2)

    def y(v):
        return round(base - (base - top) * (v - ticks[0]) / (ticks[-1] - ticks[0]), 2)

    level = y(limit)
    danger_top = top if is_walk else level
    name = "Net loss" if is_walk else "Reserve"
    axis = "Claim number" if is_walk else "Time (years)"
    items = [
        text(left, 15, name + " (€1,000)", "axis-title", "start"),
        text((left + end) / 2, height - 3, axis, "axis-title"),
        f'<rect x="{left}" y="{danger_top}" width="{end - left}" height="{abs(level - (top if is_walk else base)):.2f}" fill="#fff2f6"/>',
    ]
    for tick in ticks:
        items.extend(
            [
                line(left, y(tick), end, y(tick)),
                text(left - 9, y(tick) + 4, str(tick).replace("-", "−"), "tick", "end"),
            ]
        )
    stride = max(1, ceil(xs[-1] / (10 if compact else 16)))
    for k in range(int(xs[-1]) + 1):
        if k % stride == 0 or k == xs[-1]:
            items.append(text(x(k), base + 20, k))
    items.append(line(left, level, end, level, "boundary-line"))
    if ref:
        items.append(line(left, y(ref[0]), x(xs[-1]), y(ref[1]), "expect"))
    coords = " ".join(f"{x(a)},{y(b)}" for a, b in zip(xs, ys))
    style = "walk-series" if is_walk else "reserve-series"
    items.append(f'<polyline points="{coords}" class="{style}"/>')
    items.append(point(left, y(ys[0])))
    if extra:
        other = " ".join(f"{x(a)},{y(b + extra)}" for a, b in zip(xs, ys))
        items.extend(
            [
                f'<polyline points="{other}" class="other-series"/>',
                point(left, y(ys[0] + extra), "finish-dot"),
            ]
        )
        summary_extra = f" The second path adds {cash(extra)} at every instant."
    if closing:
        items.append(point(end, y(ys[-1]), "finish-dot", 7))
        offset = 19 if y(ys[-1]) < top + 25 else -13
        items.append(text(end - 3, y(ys[-1]) + offset, cash(ys[-1]), "finish", "end"))
    for i, t in enumerate(path.claim_times, 1):
        value = ys[i] if is_walk else ys[2 * i]
        a, b = x(i if is_walk else t), y(value)
        label = f"Claim {i} · {cash(value)}"
        if path.ruin_time == t:
            items.extend([point(a, b, "halo", 11), point(a, b, "after", 6)])
        else:
            items.append(point(a, b, "balance", 4.4))
        items.extend(
            [
                f'<g class="inspect" role="group" tabindex="0" aria-label="Claim {i}, time {t:.3f}, {name} {cash(value)}">',
                point(a, b, "hit", 10),
                '<g class="math">',
                point(a, b, "focus-dot", 8),
                text(end, 15, label, "finish", "end"),
                "</g></g>",
            ]
        )
    if not len(path.claim_times):
        items.append(text(end, 15, "No claims", "finish", "end"))
    summary = f"{name} by {axis.lower()}. {len(path.claim_times)} payments. "
    summary += (
        "No crossing." if not path.ruined else f"First crossing at time {path.ruin_time:.3f}."
    )
    return figure(items, summary + (summary_extra if extra else ""), compact)


def scatter(sample, u, *, compact=False):
    """Plot all pairs (minimum reserve, closing reserve), marking the recovered cases."""
    width, height, left, right = (350, 286, 37, 14) if compact else (780, 330, 55, 26)
    top, base = 36, height - 48
    end = width - right
    minima = u - sample.peak
    final = u - sample.final_loss
    xt = scale(min(-1, min(minima)), max(u, 1))
    yt = scale(min(-1, min(final)), max(1, max(final)))

    def x(v):
        return round(left + (end - left) * (v - xt[0]) / (xt[-1] - xt[0]), 2)

    def y(v):
        return round(base - (base - top) * (v - yt[0]) / (yt[-1] - yt[0]), 2)

    items = [
        text(left, 15, "Closing reserve (€1,000)", "axis-title", "start"),
        text((left + end) / 2, height - 3, "Lowest reserve (€1,000)", "axis-title"),
        f'<rect x="{x(0)}" y="{y(0)}" width="{end - x(0)}" height="{base - y(0)}" fill="#eceff5"/>',
    ]
    for k in xt:
        items.extend(
            [line(x(k), top, x(k), base, "grid" if k else "axis-zero"), text(x(k), base + 20, k)]
        )
    for k in yt:
        items.extend(
            [
                line(left, y(k), end, y(k), "grid" if k else "axis-zero"),
                text(left - 9, y(k) + 4, k, "tick", "end"),
            ]
        )
    # Combine the points of each category into a path for responsive redraws.
    a, b = sample.events(u)
    for mask, style in [(~a, "safe"), (a & ~b, "recovered"), (b, "negative")]:
        dots = " ".join(f"M{x(v)},{y(w)}h0.01" for v, w in zip(minima[mask], final[mask]))
        if dots:
            items.append(f'<path class="dots {style}" d="{dots}"/>')
    items.append(text((x(0) + end) / 2, (y(0) + base) / 2 + 4, "0", "zero-label"))
    return figure(
        items,
        f"Paired reserves. {sum(b)} end negative, {sum(a & ~b)} cross and recover, {sum(~a)} never cross. No point can lie in the shaded quadrant.",
        compact,
    )
