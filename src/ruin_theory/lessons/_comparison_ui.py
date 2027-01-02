"""One independent B lesson per Shiny session, with full-precision exports."""

import csv
from html import escape
from io import StringIO

import numpy as np
from shiny import App, reactive, render, ui
from ._comparison_cases import CASES, assessment, bind_case
from ._comparisons import COLORS, DASH, grid, coefficient
from ._comparison_text import COMPARISONS, READING, VIEWS, PROMPT, position
from ._portfolio_ui import STYLE, drawings, ledger as table, lesson_notes, note
from ._practice import lesson_page, practice
from ._svg import figure, line, text
from ._ultimate_text import ACCOUNT, RULE


def draw(g, i, compact, *, vertical=None):
    left, right, top, bottom = (54, 332, 30, 239) if compact else (72, 755, 34, 281)
    low = min(0.0, g.values.min())
    high = max(g.values.max(), g.limits[1].max() if g.limits else 0)
    if g.unit == "ratio":
        low, high = 0.9, 1.005
    if g.reference is not None and g.x_label == "Histories (thousands)":
        low = min(0.15, g.limits[0].min())

    if vertical is not None:
        low, high = vertical

    def x(v):
        return round(left + (right - left) * (v - g.x[0]) / (g.x[-1] - g.x[0]), 2)

    def y(v):
        return round(bottom - (bottom - top) * (v - low) / (high - low), 2)

    items = [
        text(left, 16, g.y_label, "axis-title", "start"),
        text((left + right) / 2, bottom + 42, g.x_label, "axis-title"),
    ]
    for t in np.linspace(low, high, 5):
        label = f"{t:.1%}" if g.unit == "prob" else f"{t:.3g}"
        items.extend([line(left, y(t), right, y(t)), text(left - 7, y(t) + 4, label, anchor="end")])
    for j in np.linspace(0, len(g.x) - 1, 5, dtype=int):
        a = g.x[j]
        items.extend(
            [line(x(a), top, x(a), bottom, "grid vertical"), text(x(a), bottom + 19, f"{a:g}")]
        )
    items.append(line(x(g.x[i]), top, x(g.x[i]), bottom, "threshold"))

    def dot(a, b, color, r, hollow=False):
        fill = "white" if hollow else color
        return f'<circle cx="{x(a)}" cy="{y(b)}" r="{r}" fill="{fill}" stroke="{color}" stroke-width="1.5"/>'

    for j, s in enumerate(g.values):
        color = COLORS[j]
        points = []
        ends = []
        for k, (a, b) in enumerate(zip(g.x, s, strict=True)):
            if g.kind == "steps" and k and b != s[k - 1]:
                points.append(f"{x(a)},{y(s[k - 1])}")
                ends.extend((dot(a, s[k - 1], color, 3.8, True), dot(a, b, color, 3.4)))
            points.append(f"{x(a)},{y(b)}")
        if g.kind == "dots":
            items.extend(dot(a, b, color, 2.1, j == 1) for a, b in zip(g.x, s, strict=True))
        else:
            items.append(
                f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2.8" stroke-linejoin="round" stroke-dasharray="{DASH[j] or "none"}"/>'
            )
        items.extend(ends)
        if g.limits:
            a = x(g.x[i])
            lo, hi = (y(v[j, i]) for v in g.limits)
            items.append(
                f'<path d="M{a} {lo}V{hi} M{a - 5} {hi}h10 M{a - 5} {lo}h10" stroke="{color}" stroke-width="2"/>'
            )
        items.append(dot(g.x[i], s[i], color, 5 - j * 0.75))
    label = (
        g.title
        + ". "
        + ", ".join(f"{name} {g.display(s[i])}" for name, s in zip(g.labels, g.values, strict=True))
    )
    return figure(items, escape(label), compact)


def detail(mode, g, i):
    a, b = g.values[:2, i]
    if mode in ("root", "poles"):
        gamma = f"{coefficient(mode == 'poles'):.6f}"
        return f"Positive root ≈ {gamma}. Claim term minus premium term is {a - b:+.6f}."
    if mode == "pareto":
        return "At fixed r the lower bound eventually grows without limit. A finite plot illustrates the proof in Notes."
    if mode in ("budget", "blocks"):
        return f"The sufficient reserve adds €{1000 * (b - a):,.2f} at this ceiling."
    if mode == "risk":
        return f"The bound exceeds exact risk by {100 * (b - a):.3f} percentage points."
    if mode in ("mixed", "single"):
        return f"Absolute error {100 * abs(b - a):.6f} percentage points. Relative error {abs(b / a - 1):.5%}."
    if mode == "ratio":
        return f"Mixture shortfall {1 - a:.6%} relative to exact risk. Single rate uses the analytic identity."
    if mode == "excess":
        return f"The spread adds €{1000 * (b - a):,.2f} above this retention."
    if mode == "tails":
        return "At each marked jump use the filled endpoint. The strict tails cross."
    if mode == "order":
        return "Seed 404. The same record count and uniform ranks preserve the order in each pair."
    return f"Exponential benchmark {g.reference[i]:.3%}. Whiskers show pointwise 95% Wilson intervals. Seed 505."


def lesson(code, notebook_path):
    views = VIEWS[code]
    settings = {k: v.slider for k, v in views.items()}
    linked = tuple(k for k in views if settings[k] == next(iter(settings.values())))
    questions = {}
    for key, nxt in zip(views, [*list(views)[1:], next(iter(views))], strict=True):
        v = views[key]
        questions[key] = (
            v.question,
            dict(zip("abcd", v.options, strict=True)),
            "abcd"[v.correct],
            v.answer,
            "Explore " + views[nxt].label,
        )
    title = COMPARISONS[code][0]
    page = lesson_page(
        code,
        title,
        ("M1 · " if code in ("B01", "B02") else "M2 · ") + PROMPT[code],
        STYLE,
        {k: v.label for k, v in views.items()},
        settings,
        questions,
        linked=linked,
        redraw=False,
        after=assessment(code) if code in CASES else None,
    )

    def server(input, output, session):
        if code in CASES:
            bind_case(code, input, output)

        _, selected = practice(
            input, settings, questions, {k: v.hint for k, v in views.items()}, 0, linked=linked
        )

        @reactive.calc
        def data():
            g = grid(input.mode())
            return g, int(np.argmin(abs(g.x - position(input.mode(), selected()))))

        @reactive.effect
        @reactive.event(input.notes)
        def notes():
            sections = [
                ui.p(ACCOUNT),
                ui.p(
                    RULE
                    if code != "B05"
                    else "Count a first strictly negative balance by T. Observe continuously, including deficits that later recover. The common mean is one. The baseline exponential is one of four laws."
                ),
            ]
            for j, v in enumerate(views.values(), 1):
                sections.extend(
                    [
                        ui.h3(f"{j} · {v.label}"),
                        ui.div(v.formula, class_="equation"),
                        ui.p(v.explanation),
                    ]
                )
            ui.modal_show(lesson_notes(f"{code} · {title}", *sections, ui.p(READING[code])))

        @render.text
        def current():
            k = input.mode()
            v = selected()
            if k in ("root", "poles"):
                return f"r = {v / 1000:.3f}"
            if k in ("budget", "blocks"):
                return f"{v}%"
            if k in ("years", "precision"):
                return f"{v:,}"
            return f"€{v:,}"

        @render.ui
        def meaning():
            return ui.p(views[input.mode()].instruction)

        @render.text
        def chart_title():
            return data()[0].title

        @render.ui
        def legend():
            return ui.div(
                *(
                    ui.span(
                        ui.HTML(
                            f'<svg width="26" height="10" aria-hidden="true"><path d="M0 5H26" stroke="{COLORS[j]}" stroke-dasharray="{DASH[j] or "none"}" stroke-width="3"/></svg>'
                        ),
                        label,
                    )
                    for j, label in enumerate(data()[0].labels)
                ),
                class_="legend",
            )

        @render.ui
        def chart():
            return drawings(draw, *data())

        @render.ui
        def caption():
            g, i = data()
            lead = " · ".join(
                f"{label} {g.display(s[i])}" for label, s in zip(g.labels, g.values, strict=True)
            )
            return note(lead + ".", detail(input.mode(), g, i))

        @render.text
        def table_title():
            return "Selected estimates" if data()[0].limits else "Selected values"

        @render.ui
        def ledger():
            g, i = data()
            if g.limits:
                rows = [
                    [label, g.display(s[i]), *(g.display(v[j, i]) for v in g.limits)]
                    for j, (label, s) in enumerate(zip(g.labels, g.values, strict=True))
                ]
                return table(
                    ["Law", "Estimate", "95% low", "95% high"],
                    rows,
                    "Pointwise Wilson intervals. Matched samples require paired differences for a direct comparison.",
                )
            rows = sorted({0, max(0, i - 1), i, min(i + 1, len(g.x) - 1), len(g.x) - 1})
            return table(
                [g.x_label, *g.labels],
                [[f"{g.x[j]:.6g}", *(g.display(s[j]) for s in g.values)] for j in rows],
                "The guide selects a row. The CSV keeps full precision and stores probabilities as fractions.",
                rows.index(i),
            )

        @render.download_button(filename=code.lower() + "_grid.csv")
        def ledger_csv():
            g, i = data()
            stream = StringIO()
            writer = csv.writer(stream)
            columns = g.columns()
            writer.writerow(["view", *columns, "selected"])
            for j, row in enumerate(zip(*columns.values(), strict=True)):
                writer.writerow([input.mode(), *row, int(j == i)])
            yield stream.getvalue()

        @render.download_button(filename=notebook_path.name)
        def notebook():
            return str(notebook_path)

    return App(page, server)
