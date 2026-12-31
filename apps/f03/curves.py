"""Read a survival curve vertically for a probability or horizontally for a quantile."""

from math import log10

import numpy as np

from ruin_theory.lessons._svg import figure, line, text

from severity import LAWS, SCALE, probability_above, quantiles

# Include the exact lower endpoint of the Pareto support in the drawing.
GRID = np.sort(np.append(np.linspace(0, 8000, 321), SCALE))
TAILS = [law.survival(GRID) for law in LAWS]


def survival_chart(threshold, percentile, *, inverse=False, compact=False):
    """Use one fixed log scale to preserve the ordering even at small probabilities."""
    left, right, base = (43, 337, 236) if compact else (59, 757, 274)
    top = 36

    def x(euros):
        return round(left + (right - left) * euros / 8000, 2)

    def y(p):
        return round(top - (base - top) * log10(p) / 3.6, 2)

    items = [
        text(left, 14, "Chance of exceeding x", "axis-title", "start"),
        text(right, 14, "Log scale", "inspect-hint", "end"),
        text((left + right) / 2, base + 46, "Claim threshold x (€)", "axis-title"),
    ]
    for pct in [100, 30, 10, 3, 1, 0.3, 0.1, 0.03]:
        py = y(pct / 100)
        items += [
            line(left, py, right, py, "grid" if pct in (100, 10, 1, 0.1) else "grid minor"),
            text(left - 8, py + 4, f"{pct}%", anchor="end"),
        ]
    for amount in range(0, 8001, 2000 if compact else 1000):
        px = x(amount)
        items += [
            line(px, top, px, base, "grid vertical"),
            text(px, base + 20, f"{amount:,}"),
        ]
    if inverse:
        tail = (100 - percentile) / 100
        amounts = quantiles(percentile / 100)
        items.append(line(left, y(tail), right, y(tail), "guide"))
        points = [(x(amount), y(tail)) for amount in amounts]
        for px, py in points:
            items.append(line(px, py, px, base, "guide projection"))
        summary = (
            f"At {100 - percentile}% above, exponential €{amounts[0]:,.0f}, "
            f"Pareto €{amounts[1]:,.0f}."
        )
    else:
        probs = probability_above(threshold)
        items.append(line(x(threshold), top, x(threshold), base, "guide"))
        points = [(x(threshold), y(p)) for p in probs]
        for px, py in points:
            items.append(line(left, py, px, py, "guide projection"))
        summary = f"Above €{threshold:,}, exponential {probs[0]:.2%}, Pareto {probs[1]:.2%}."
    for i, values in enumerate(TAILS):
        path = " ".join(f"{x(a)},{y(b)}" for a, b in zip(GRID, values))
        items.append(f'<polyline points="{path}" class="curve law{i}"/>')
    # A circle and a diamond stay distinguishable where the two curves approach.
    (ax, ay), (bx, by) = points
    items += [
        f'<circle class="marker law0" cx="{ax}" cy="{ay}" r="6"/>',
        f'<path class="marker law1" d="M{bx} {by - 6}l6 6 -6 6 -6 -6z"/>',
    ]
    return figure(items, "Model probabilities on a log scale. " + summary, compact)
