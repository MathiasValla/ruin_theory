"""Accessible diagrams for conditional, mixed and simulated total payments."""

from math import ceil

from ruin_theory.lessons._svg import figure, line, text


def _frame(compact, high, ticks, label):
    left, right, base = (35, 346, 218) if compact else (49, 774, 260)
    top = 43

    def y(p):
        return round(base - (base - top) * p / high, 2)

    items = [text(left, 14, label, "axis-title", "start")]
    for j in range(ticks + 1):
        p = high * j / ticks
        items += [line(left, y(p), right, y(p)), text(left - 7, y(p) + 4, f"{p:.0%}", anchor="end")]
    return items, left, right, base, y


def fixed_chart(count, masses, step, *, compact=False):
    """Show only attainable totals, with the number of ordered outcomes below."""
    support = [j for j, p in enumerate(masses) if p]
    high, ticks = (0.6, 6) if count else (1, 5)
    items, left, right, base, y = _frame(compact, high, ticks, "Conditional probability")
    span = (right - left) / len(support)
    width = min(span * 0.58, 76 if compact else 140)
    summary = []
    for i, index in enumerate(support):
        p = masses[index]
        mid = left + (i + 0.5) * span
        orders = round(2**count * p)
        amount = f"€{step * index:,}"
        label = "Empty sum" if count == 0 else f"{orders} of {2**count}"
        kind = (
            "empty-sum"
            if not count
            else ("small-only" if i == 0 else "large-only" if i == count else "mixed")
        )
        items += [
            f'<rect x="{mid - width / 2}" y="{y(p)}" width="{width}" height="{base - y(p)}" '
            f'rx="5" class="{kind}"/>',
            text(mid, y(p) - 9, f"{100 * p:g}%", "probability"),
            text(mid, base + 20, amount, "axis-title"),
            text(mid, base + 39, label, "orders"),
        ]
        summary.append(f"{amount} with probability {p:.1%}")
    items.append(
        text(
            (left + right) / 2,
            base + 62,
            "Total paid · share of possible sequences" if count else "Total paid with no claims",
            "axis-title",
        )
    )
    return figure(items, f"Given {count} claims. " + ". ".join(summary), compact)


def aggregate_chart(step, exact, *, layers=None, selected=None, observed=None, compact=False):
    """Stack count contributions or overlay exact marks on simulated bars."""
    mixture = layers is not None
    peak = max(exact) if mixture else max(max(exact), max(observed))
    high = ceil(peak * 10) / 10
    ticks = 4 if high in (0.2, 0.4) else 5
    items, left, right, base, y = _frame(
        compact, high, ticks, "Probability" if mixture else "Share of periods"
    )
    span = (right - left) / len(exact)
    width = span * 0.68
    items.append(text(right, 14, "Inspect a bar", "inspect-hint", "end"))
    for j, p in enumerate(exact):
        mid = left + (j + 0.5) * span
        end = j == len(exact) - 1
        label = f"{j * step:,}" if not end else f"&gt;{(j - 1) * step:,}"
        amount = f"€{label}" if not end else f"Above €{(j - 1) * step:,}"
        values = f"{p:.2%}" if mixture else f"{observed[j]:.2%} vs {p:.2%}"
        info = f"{amount}    {values}"
        items.append(f'<g class="inspect" role="group" tabindex="0" aria-label="{info}">')
        if j == selected:
            items.append(
                f'<rect class="selected" x="{mid - span / 2 + 1}" y="34" width="{span - 2}" '
                f'height="{base - 29}" rx="5"/>'
            )
        if mixture:
            bottom = 0.0
            for n, value in enumerate(layers[:, j]):
                if value:
                    top = bottom + value
                    items.append(
                        f'<rect class="layer{n}" x="{mid - width / 2}" y="{y(top)}" '
                        f'width="{width}" height="{y(bottom) - y(top)}"/>'
                    )
                    bottom = top
        else:
            py = y(observed[j])
            items += [
                f'<rect class="simulated" x="{mid - width / 2}" y="{py}" '
                f'width="{width}" height="{base - py}" rx="2"/>',
                line(mid - width * 0.6, y(p), mid + width * 0.6, y(p), "reference"),
            ]
        label_y = base + (32 if compact and j % 2 else 18)
        if compact and end:
            label = "More"
        items.append(text(mid, label_y, label, "chosen" if j == selected else "tick"))
        box = 213 if compact else 278
        items += [
            f'<rect class="hit" x="{mid - span / 2}" y="32" width="{span}" height="{base + 3}"/>',
            '<g class="math">',
            f'<rect x="{right - box}" y="-5" width="{box}" height="27" rx="6" fill="#043b5e"/>',
            text(right - box / 2, 13, info, "amounts"),
            "</g></g>",
        ]
    items.append(
        text(
            (left + right) / 2,
            base + 61,
            "Total paid (€) · More = above €4,500" if compact else "Total paid (€)",
            "axis-title",
        )
    )
    summary = "Annual probabilities by claim count" if mixture else "Panjer vs simulated shares"
    return figure(items, summary + ". Last bar includes every payment total above €4,500.", compact)
