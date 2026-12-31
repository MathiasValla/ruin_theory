"""One loss history on the calendar and at successive claim numbers."""

from math import ceil, floor

from ruin_theory.lessons._history import euros
from ruin_theory.lessons._svg import line, text
from ruin_theory.lessons._walk import LossWalk

CAPITAL_LIMIT = 4000


def dot(x, y, style, radius=5):
    return f'<circle cx="{x}" cy="{y}" r="{radius}" class="{style}"/>'


def money(value):
    """Show cents only if needed. The CSV retains full precision."""
    if float(value).is_integer():
        return euros(value)
    return ("−" if value < 0 else "") + f"€{abs(value):,.2f}"


def paired_chart(walk: LossWalk, selected: int | None, *, compact=False) -> str:
    """Compare u − R(t) with Y_n using identical vertical scales.

    The upper line is read independently from the reserve path. Lower dots
    are partial sums of the increments. Match the same claim in both panels
    on pointer hover or keyboard focus. The graph includes time zero.
    """
    p = walk.path
    n = len(walk.waits)
    width, height, left, right = (350, 358, 46, 16) if compact else (780, 388, 62, 26)
    span = width - left - right
    depth = height / 2 - 60
    losses = p.initial_capital - p.reserves
    # Hold the axis limits still during the capital experiment.
    lo = min(-1000, float(losses.min()))
    hi = max(CAPITAL_LIMIT, float(losses.max()))
    unit = ceil((hi - lo) / 5000) * 1000
    low, high = floor(lo / unit) * unit, ceil(hi / unit) * unit

    def x(value, end):
        return round(left + span * value / max(1, end), 2)

    def y(value, lower=False):
        return round(33 + lower * height / 2 + depth * (high - value) / (high - low), 2)

    suffix = "small" if compact else "wide"
    summary = (
        f"Net loss in euros over {p.horizon:g} years and after each of {n} claims. "
        f"Opening capital {euros(p.initial_capital)}. "
        "Tab through the points to match each claim across the two charts."
    )
    items = [
        f'<svg role="group" aria-label="{summary}" class="plot {suffix}" '
        f'viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
    ]
    for lower, end, title in (
        (False, int(p.horizon), "Time in years"),
        (True, n, "Claim number"),
    ):
        head = 14 + lower * height / 2
        items.append(text(left, head, title, "axis-title", "start"))
        for tick in range(low, high + 1, unit):
            items.append(
                line(
                    left,
                    y(tick, lower),
                    left + span,
                    y(tick, lower),
                    "grid" if tick else "baseline",
                )
            )
            items.append(
                text(
                    left - 9,
                    y(tick, lower) + 4,
                    f"{tick:,}".replace("-", "−"),
                    "tick" if tick else "zero-label",
                    "end",
                )
            )
        stride = max(1, ceil(end / (9 if compact else 15)))
        for k in range(end + 1):
            if k % stride and k != end:
                continue
            items.append(text(x(k, end), y(low, lower) + 20, k))
        cut = y(p.initial_capital, lower)
        items.append(line(left, cut, left + span, cut, "threshold"))
    for j in range(len(p.times) - 1):
        items.append(
            line(
                x(p.times[j], p.horizon),
                y(losses[j]),
                x(p.times[j + 1], p.horizon),
                y(losses[j + 1]),
                "calendar",
            )
        )
    for i, (start, stop) in enumerate(zip(walk.levels, walk.levels[1:])):
        items.append(line(x(i, n), y(start, True), x(i + 1, n), y(stop, True), "guide"))
    items.extend([dot(left, y(0), "instant"), dot(left, y(0, True), "step")])
    # Labels on the simple teaching history stay clear of both line segments.
    fixed = selected is not None
    if n == 0:
        items.append(text(left + span / 2, y(2000, True) - 11, "No steps in this period", "finish"))
    focus = selected if fixed else walk.first
    for i, (t, value) in enumerate(zip(p.claim_times, walk.levels[1:]), 1):
        xx, yy = x(t, p.horizon), y(value)
        bx, by = x(i, n), y(value, True)
        if i == focus:
            items.extend([dot(xx, yy, "ring", 10), dot(bx, by, "ring", 10)])
        items.extend([dot(xx, yy, "instant"), dot(bx, by, "step")])
        if fixed:
            anchor = "end" if i == n else "middle"
            label_y = by + 23 if i == n else by - 14
            items.append(text(bx, label_y, money(value), "value", anchor))
    # A single focus target per claim. The readout lives outside the data area.
    for i, (t, value) in enumerate(zip(p.claim_times, walk.levels[1:]), 1):
        xx, yy = x(t, p.horizon), y(value)
        bx, by = x(i, n), y(value, True)
        info = f"Claim {i}, year {t:.3f}, net loss {money(value)}"
        items.extend(
            [
                f'<g class="inspect" role="group" tabindex="0" aria-label="{info}">',
                dot(xx, yy, "hit", 11),
                dot(bx, by, "hit", min(12, span / (2 * n))),
                '<g class="math">',
                dot(xx, yy, "match", 10),
                dot(bx, by, "match", 10),
                text(left + span, 14, f"Year {t:.3f} · {money(value)}", "readout", "end"),
                text(left + span, height / 2 + 14, f"Claim {i} · {money(value)}", "readout", "end"),
                "</g></g>",
            ]
        )
    return "".join(items) + "</svg>"
