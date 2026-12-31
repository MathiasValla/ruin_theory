"""Responsive SVG views of one Poisson clock and the annual count distribution."""

from math import ceil

from ruin_theory.lessons._svg import figure, line, text

from counts import REPEATS, TAIL, YEARS


def timeline(record, *, compact=False):
    """Right-continuous N(t), expected count and five disjoint annual increments."""
    left, right, base = (26, 337, 211) if compact else (40, 762, 244)
    top = 33
    peak = max(len(record.times), YEARS * record.rate)
    increment = max(1, ceil(peak / 5))
    high = ceil(peak / increment) * increment
    span = (right - left) / YEARS

    def x(t):
        return round(left + t * span, 2)

    def y(k):
        return round(base - (base - top) * k / high, 2)

    items = [
        text(left, 14, "Total claims", "axis-title", "start"),
        text(right, 14, "Select a year to inspect", "inspect-hint", "end"),
    ]
    for k in range(0, high + 1, increment):
        items.extend([line(left, y(k), right, y(k)), text(left - 9, y(k) + 4, k, anchor="end")])
    for t in range(YEARS + 1):
        items.extend([line(x(t), top, x(t), base, "grid vertical"), text(x(t), base + 19, t)])
    # Vertical segments show the unit increments. Dots mark the values after payment.
    previous = left
    steps, dots = [], []
    for k, time in enumerate(record.times):
        px = x(time)
        steps.extend(
            [line(previous, y(k), px, y(k), "flat"), line(px, y(k), px, y(k + 1), "arrival")]
        )
        dots.append(f'<circle cx="{px}" cy="{y(k + 1)}" r="{3 if compact else 4}" class="event"/>')
        previous = px
    items += [line(left, base, right, y(record.rate * YEARS), "expectation")]
    items += steps + [line(previous, y(len(record.times)), right, y(len(record.times)), "flat")]
    items += dots

    total = 0
    for j, number in enumerate(record.counts):
        total += number
        label = f"{number} claim" + ("" if number == 1 else "s")
        desc = f"Year {j + 1}, {label}, {total} in total"
        mid = x(j + 0.5)
        height = 41 if compact else 50
        items += [
            f'<g class="inspect" role="group" tabindex="0" aria-label="{desc}">',
            f'<rect x="{x(j) + 2}" y="{base + 29}" width="{span - 4}" height="{height}" '
            f'rx="6" class="year-box {"quiet" if not number else ""}"/>',
            text(mid, base + (44 if compact else 48), f"Year {j + 1}", "year-name"),
            text(mid, base + (61 if compact else 69), label, "year-number"),
            f'<rect class="hit" x="{x(j)}" y="{top}" width="{span}" '
            f'height="{base + 29 + height - top}"/>',
            '<g class="math">',
            f'<rect x="{right - 180}" y="-5" width="180" height="27" rx="6" fill="#043b5e"/>',
            text(
                right - 90, 13, f"Year {j + 1}     {total} − {total - number} = {number}", "amounts"
            ),
            "</g></g>",
        ]
    summary = (
        f"Annual counts {record.counts.tolist()}. Total {total}. Expected {YEARS * record.rate:g}."
    )
    return figure(items, summary, compact)


def distribution(record, *, compact=False):
    """Compare empirical proportions with the model, including the upper tail."""
    observed, probabilities = record.histogram()
    shares = observed / REPEATS
    left, right, base = (37, 345, 231) if compact else (51, 767, 273)
    top = 34
    step = (right - left) / (TAIL + 1)
    peak = max(max(shares), max(probabilities))
    unit = ceil(peak * 100 / 5)
    high = ceil(peak * 100 / unit) * unit

    def y(p):
        return round(base - (base - top) * p * 100 / high, 2)

    items = [
        text(left, 14, "Share of years", "axis-title", "start"),
        text(right, 14, "Select a bar to inspect", "inspect-hint", "end"),
        text((left + right) / 2, base + 48, "Claims in one year", "axis-title"),
    ]
    for pct in range(0, high + 1, unit):
        items += [
            line(left, y(pct / 100), right, y(pct / 100)),
            text(left - 7, y(pct / 100) + 4, f"{pct}%", anchor="end"),
        ]
    for j, (share, p) in enumerate(zip(shares, probabilities)):
        mid = left + (j + 0.5) * step
        value = f"{j}+" if j == TAIL else str(j)
        desc = f"{value} claims, sample {share:.2%}, model {p:.2%}"
        items += [
            f'<g class="inspect" role="group" tabindex="0" aria-label="{desc}">',
            f'<rect class="bin" x="{mid - step * 0.32}" y="{y(share)}" width="{step * 0.64}" '
            f'height="{base - y(share)}" rx="3"/>',
            line(mid - step * 0.36, y(p), mid + step * 0.36, y(p), "law"),
            text(mid, base + 20, value),
            f'<rect class="hit" x="{mid - step / 2}" y="{top}" width="{step}" height="{base - top + 23}"/>',
            '<g class="math">',
            f'<rect x="{right - 207}" y="-5" width="207" height="27" rx="6" fill="#043b5e"/>',
            text(right - 103, 13, f"{value}     {share:.2%} vs {p:.2%}", "amounts"),
            "</g></g>",
        ]
    return figure(
        items, "Annual claims in 10,000 independent years with Poisson probabilities.", compact
    )
