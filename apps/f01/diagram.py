"""Responsive line drawing for one deterministic reserve path."""

from math import ceil, floor

from reserve import CLAIMS, HORIZON, euros


def diagram(path, count: int, checked: bool, *, compact: bool = False) -> str:
    """Draw jumps at coincident dates. Only show information already revealed."""
    width, height, left, right = (350, 302, 50, 15) if compact else (780, 330, 66, 26)
    top, bottom = 36, height - 52
    # Keep a common scale for the key €2,000 vs €3,000 comparison and every step.
    low = min(-1, floor(path.minimum_reserve / 1000))
    high = max(4, ceil(max(path.reserves) / 1000))

    def x(year):
        return round(left + (width - left - right) * year / HORIZON, 2)

    def y(balance):
        return round(top + (bottom - top) * (high - balance / 1000) / (high - low), 2)

    def line(x1, y1, x2, y2, style):
        return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" class="{style}"/>'

    def label(x1, y1, text, style="tick", anchor="middle"):
        return f'<text x="{x1}" y="{y1}" text-anchor="{anchor}" class="{style}">{text}</text>'

    def dot(px, py, style, radius=5):
        return f'<circle cx="{px}" cy="{py}" r="{radius}" class="{style}"/>'

    last = len(path.times) - 1 if checked else 2 * count + int(count < len(CLAIMS))
    points = [(x(t), y(r)) for t, r in zip(path.times[: last + 1], path.reserves[: last + 1])]
    description = [f"Opening reserve {euros(path.initial_capital)}."]
    for j, (date, amount) in enumerate(CLAIMS[:count]):
        description.append(
            f"Year {date}, {euros(path.reserves[2 * j + 1])} before paying {euros(amount)}, "
            f"{euros(path.reserves[2 * j + 2])} afterwards."
        )
    if checked:
        description.append(f"Year {HORIZON} ends at {euros(path.terminal_reserve)}.")
    elif count < len(CLAIMS):
        description.append(
            f"Before the next claim the reserve reaches {euros(path.reserves[last])}."
        )
    suffix = "small" if compact else "wide"
    zero = y(0)
    parts = [
        f'<svg role="group" aria-label="{" ".join(description)}" class="plot {suffix}" '
        f'viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">',
        f'<defs><linearGradient id="tint-{suffix}" x1="0" x2="0" y1="0" y2="1">'
        '<stop offset="0" stop-color="#3e69d2" stop-opacity=".16"/>'
        '<stop offset="1" stop-color="#3e69d2" stop-opacity=".025"/></linearGradient></defs>',
        f'<rect x="{left}" y="{zero}" width="{x(HORIZON) - left}" height="{bottom - zero}" '
        'fill="#fff3f6"/>',
        label(left, 13, "Reserve (€)", "axis-title", "start"),
        label((left + x(HORIZON)) / 2, height - 2, "Time (years)", "axis-title"),
    ]
    for year in range(HORIZON + 1):
        parts.append(line(x(year), top, x(year), bottom, "grid vertical"))
        parts.append(label(x(year), bottom + 27, year))
    for tick in range(low, high + 1):
        baseline = y(tick * 1000)
        if tick:
            parts.append(line(left, baseline, x(HORIZON), baseline, "grid"))
        parts.append(
            label(
                left - 10,
                baseline + 4,
                f"{tick * 1000:,}".replace("-", "−"),
                "tick" if tick else "zero-label",
                "end",
            )
        )
    if not checked and count == len(CLAIMS):
        mid = x(4.5)
        parts += [
            f'<rect x="{x(4)}" y="{top}" width="{x(5) - x(4)}" height="{bottom - top}" '
            'fill="#f3f6fb" opacity=".8"/>',
            f'<g transform="translate({mid}, {top + 22})" class="lock">'
            '<rect x="-7" y="-2" width="14" height="11" rx="2"/>'
            '<path d="M-4-2v-4a4 4 0 0 1 8 0v4"/></g>',
            label(mid, top + 48, "Year 5" if compact else "Year 5 hidden", "locked"),
        ]
    area = " ".join(f"{px},{py}" for px, py in points)
    parts += [
        f'<polygon points="{left},{zero} {area} {points[-1][0]},{zero}" '
        f'fill="url(#tint-{suffix})"/>',
        line(left, zero, x(HORIZON), zero, "threshold"),
    ]
    for j, ((ax, ay), (bx, by)) in enumerate(zip(points, points[1:])):
        parts.append(line(ax, ay, bx, by, "increase" if j % 2 == 0 else "drop"))
    parts.append(dot(*points[0], "balance"))
    for j, (year, amount) in enumerate(CLAIMS[:count]):
        px, start = points[2 * j + 1]
        _, end = points[2 * j + 2]
        middle = (start + end) / 2
        if end - start > 35:
            parts.append(f'<path d="M{px - 5} {middle - 4}l5 6 5-6" class="arrowhead"/>')
        # A small jump needs clearance from both slopes, especially on narrow screens.
        if amount == 500:
            parts.append(label(px - 9, start - 14, euros(-amount), "loss"))
        else:
            parts.append(label(px - 9, middle + 4, euros(-amount), "loss", "end"))
        parts.append(dot(px, start, "before"))
        if checked and year == path.ruin_time:
            parts.append(dot(px, end, "halo", 12))
        parts.append(dot(px, end, "after"))
    if count < len(CLAIMS):
        parts.append(dot(*points[-1], "before"))
    if checked:
        px, py = points[-1]
        parts.append(dot(px, py, "balance"))
        parts.append(label(px + 4, py - 13, euros(path.terminal_reserve), "finish", "end"))
    # Keep the readout above the grid. It must never cover the jump being explored.
    if count:
        parts.append(label(x(5), 13, "Select a jump for details", "inspect-hint", "end"))
    for j, (year, amount) in enumerate(CLAIMS[:count]):
        px, start = points[2 * j + 1]
        _, end = points[2 * j + 2]
        before, after = path.reserves[2 * j + 1 : 2 * j + 3]
        equation = f"Year {year}     {euros(before)} − {euros(amount)} = {euros(after)}"
        hit_width = 56 if compact else 85
        label_width = 202 if compact else 288
        parts += [
            f'<g class="inspect" role="group" tabindex="0" aria-label="{description[j + 1]}">',
            f'<rect x="{px - hit_width + 16}" width="{hit_width}" y="{start - 22}" '
            f'height="{end - start + 35}" rx="7" class="hit"/>',
            '<g class="math">',
            f'<rect x="{x(5) - label_width}" y="-5" width="{label_width}" '
            'height="28" rx="6" fill="#043b5e"/>',
            label(x(5) - label_width / 2, 14, equation, "amounts"),
            "</g></g>",
        ]
    parts.append("</svg>")
    return "".join(parts)
