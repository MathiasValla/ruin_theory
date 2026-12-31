"""One independent Shiny session per lesson. The table and graph share data."""

import csv
from html import escape
from io import StringIO

import numpy as np
from shiny import App, reactive, render, ui

from ._foundations import ULTIMATE
from ._portfolio_ui import STYLE, drawings, keys, ledger as table, lesson_notes, note
from ._practice import lesson_page, practice
from ._svg import figure, line, text
from ._ultimate import EXPERIMENTS, capital
from ._ultimate_text import ACCOUNT, PROMPT, READING, RULE, VIEWS


def chart_svg(plot, *, compact):
    """Mark strict jumps with open and closed endpoints. Keep count data discrete."""
    left, right, top, bottom = (44, 335, 30, 241) if compact else (63, 756, 34, 281)
    log = plot.y_label == "Log probability"
    low, high = (-5, 0) if log else (0, 1)

    def x(v):
        return round(left + (right - left) * v / plot.x[-1], 2)

    def y(v):
        return round(bottom - (bottom - top) * (v - low) / (high - low), 2)

    items = [
        text(left, 16, plot.y_label, "axis-title", "start"),
        text((left + right) / 2, bottom + 40, plot.x_label, "axis-title"),
    ]
    for v in np.linspace(low, high, 6):
        items.extend(
            [
                line(left, y(v), right, y(v)),
                text(left - 8, y(v) + 4, f"{v:g}" if log else f"{v:.0%}", anchor="end"),
            ]
        )
    for v in plot.ticks:
        items.extend([line(x(v), top, x(v), bottom, "grid vertical"), text(x(v), bottom + 19, v)])
    focus = x(plot.focus)
    items.append(line(focus, top, focus, bottom, "threshold"))

    def dot(a, b, style, r=4):
        return f'<circle class="{style}" cx="{x(a)}" cy="{y(b)}" r="{r}"/>'

    for j, series in enumerate(plot.series):
        pairs = list(zip(plot.x, series, strict=True))
        mark = "finish-dot" if j else "balance"
        if plot.kind == "dots" or (plot.kind == "blocks" and not j):
            for a, b in pairs:
                items.append(dot(a, b, mark, 2.2 if len(pairs) > 100 else 3.8))
        elif plot.kind == "steps" and not j:
            start = 0
            for i in [*np.flatnonzero(np.diff(series)) + 1, len(series) - 1]:
                a, b = plot.x[i], series[start]
                items.append(line(x(plot.x[start]), y(b), x(a), y(b), "reserve-series"))
                if i < len(series) - 1:
                    items.extend([dot(a, b, "before"), dot(a, series[i], "balance")])
                start = i
        else:
            style = "expect" if j else "reserve-series"
            path = " ".join(f"{x(a)},{y(b)}" for a, b in pairs)
            items.append(f'<polyline class="{style}" fill="none" points="{path}"/>')
    for s, style, r in zip(plot.series, ("balance", "finish-dot"), (8, 5), strict=True):
        items.append(dot(plot.focus, s[plot.index], style, r))
    return figure(items, escape(plot.title + ". " + reading(plot)), compact)


def reading(plot):
    return " · ".join(
        f"{name} {plot.format(s[plot.index])}"
        for name, s in zip(plot.labels, plot.series, strict=True)
    )


def caption_for(code, mode, v, p):
    detail = reading(p)
    if code == "U04":
        raw = capital(v)
        label = f"About €{1000 * raw:,.2f}" if mode == "free" and raw else f"€{1000 * p.focus:,.0f}"
        return note(
            label + ".",
            detail
            + ". "
            + (
                "Use full precision before rounding."
                if mode == "free"
                else "Only multiples of the selected block qualify."
            ),
        )
    if code == "U05":
        return note(
            f"At €{1000 * p.focus:,.0f} · " + detail + ".",
            (
                f"The mixture exceeds the 10% ceiling by {100 * p.series[1][p.index] - 10:.2f} percentage points."
                if mode == "ruin"
                else f"Group means €500 and €{500 * (1 + 100 / v):,.2f}. The costly group accounts for {(100 + v) / 2:g}% of expected payments by value."
            ),
        )
    extra = {
        "bills": "Open circles exclude equality. H can take values between the two bill sizes.",
        "memory": "The dashed curve follows the solid curve exactly.",
        "pareto": "The equilibrium tail falls more slowly at large thresholds.",
        "count": "The tail includes every count beyond the guide, even beyond 40.",
        "sum": f"The missing contribution is at most {p.series[1][p.index] - p.series[0][p.index]:.5%}.",
        "paths": "The samples are independent. Changing capital keeps each sample fixed.",
        "risk": "Only 80% of accounts ever set a positive record.",
        "log": "The vertical gap is −log(0.8) at every capital.",
        "years": "The gap measures the chance of a first deficit strictly after the deadline and before infinity.",
    }
    return note(detail + ".", extra[mode])


def lesson(code, notebook_path):
    title = ULTIMATE[code][0]
    views = VIEWS[code]
    modes = {k: view.label for k, view in views.items()}
    settings = {k: view.slider for k, view in views.items()}
    linked = tuple(k for k in views if settings[k] == next(iter(settings.values())))
    questions = {}
    for k, next_key in zip(views, [*list(views)[1:], next(iter(views))], strict=True):
        view = views[k]
        options = dict(zip("abcd", view.options, strict=True))
        questions[k] = (
            view.question,
            options,
            "abcd"[view.correct],
            view.answer,
            "Explore " + modes[next_key],
        )
    hints = {k: v.hint for k, v in views.items()}
    context = {
        "U01": "Compare one bill X with a record increment H. Select the threshold in euros.",
        "U02": "Track the largest net loss over all years. The opening record is zero.",
        "U03": "Keep one arrival per year on average, mean claim €1,000 and annual premium €1,250.",
        "U04": "Keep the exponential model. The ceiling applies to a first deficit at any future date.",
        "U05": "Keep the €1,000 mean. Choose a group independently for each new payment.",
    }
    follow_up = None
    if code == "U05":
        follow_up = ui.tags.section(
            ui.h2("Finish the unit in Jupyter"),
            ui.p("Download both notebooks and run them in order with the same Python environment."),
            ui.p(
                ui.download_button("u06", "U06 · Notebook", class_="btn-primary"),
                " A geometric sum by hand. Start a separate three-mass account.",
            ),
            ui.p(
                ui.download_button("u07", "U07 · Notebook", class_="btn-primary"),
                " Simulate lifetime risk. Return to the exponential account and €3,000.",
            ),
            id="practicals",
            class_="panel ledger",
            style="padding: 20px; scroll-margin-top: 85px",
        )
    page = lesson_page(
        code,
        title,
        PROMPT[code] + " " + context[code],
        STYLE,
        modes,
        settings,
        questions,
        linked=linked,
        redraw=False,
        after=follow_up,
    )

    def server(input, output, session):
        _, selected = practice(input, settings, questions, hints, 0, linked=linked)

        @reactive.calc
        def data():
            return EXPERIMENTS[code](input.mode(), selected())

        @reactive.effect
        @reactive.event(input.notes)
        def notes():
            sections = [ui.p(ACCOUNT), ui.p(RULE)]
            for i, view in enumerate(views.values(), 1):
                sections.extend(
                    [
                        ui.h3(f"{i} · {view.label}"),
                        ui.div(view.formula, class_="equation"),
                        ui.p(view.explanation),
                    ]
                )
            ui.modal_show(lesson_notes(f"{code} · {title}", *sections, ui.p(READING[code])))

        @render.text
        def current():
            key = input.mode()
            v = selected()
            if key == "paths":
                return f"€{v * 1000:,}"
            if key == "years":
                return f"{v} yr"
            if code == "U02":
                return f"k = {v}"
            return f"{v}%" if code in ("U04", "U05") else f"€{v:,}"

        @render.ui
        def meaning():
            return ui.p(views[input.mode()].instruction)

        @render.text
        def chart_title():
            return data().title

        @render.ui
        def legend():
            p = data()
            return keys(
                ("disc recovered" if p.kind in ("dots", "blocks") else "earned", p.labels[0]),
                ("disc safe" if p.kind == "dots" else "expected", p.labels[1]),
            )

        @render.ui
        def chart():
            return drawings(chart_svg, data())

        @render.ui
        def caption():
            return caption_for(code, input.mode(), selected(), data())

        @render.text
        def table_title():
            return "Selected values"

        @render.ui
        def ledger():
            p = data()
            return table(
                [p.x_label, *p.labels],
                [(f"{p.x[i]:.8g}", *(p.format(s[i]) for s in p.series)) for i in p.rows],
                "The highlighted row follows the guide. Download the full grid for calculations. Display values are rounded.",
                p.rows.index(p.index),
            )

        @render.download_button(filename=code.lower() + "_grid.csv")
        def ledger_csv():
            p = data()
            stream = StringIO()
            writer = csv.writer(stream)
            writer.writerow(["view", settings[input.mode()][0], p.x_label, *p.labels, "selected"])
            for i, a in enumerate(p.x):
                writer.writerow(
                    [input.mode(), selected(), a, *(s[i] for s in p.series), int(i == p.index)]
                )
            yield stream.getvalue()

        @render.download_button(filename=notebook_path.name)
        def notebook():
            return str(notebook_path)

        if code == "U05":

            @render.download_button(filename="u06_geometric_sum.ipynb")
            def u06():
                return str(notebook_path.with_name("u06_geometric_sum.ipynb"))

            @render.download_button(filename="u07_simulating_ultimate_ruin.ipynb")
            def u07():
                return str(notebook_path.with_name("u07_simulating_ultimate_ruin.ipynb"))

    return App(page, server)
