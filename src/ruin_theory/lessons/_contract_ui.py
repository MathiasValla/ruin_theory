"""L01–L05. A calculation and an oral defence for each selected scenario."""

import csv
from io import StringIO
from math import isfinite

from shiny import App, reactive, render, ui
from ._comparisons import COLORS, DASH
from ._comparison_ui import draw
from ._contract_text import DEFENCE, MODEL, UNIT, VIEWS, READING, target
from ._contracts import grid, annual
from ._portfolio_ui import STYLE, drawings, ledger as table, lesson_notes, note
from ._practice import layout, visual
from ._ui import icon


def check_number(value, expected):
    try:
        number = float(value.strip().replace(",", "."))
    except ValueError:
        return None
    if not isfinite(number):
        return None
    return abs(number - expected) <= 0.000500001


def lesson(code, notebook_path):
    views = VIEWS[code]
    modes = list(views)
    title = UNIT[code][0]
    panel = ui.tags.aside(
        ui.div(
            ui.div(
                ui.h2(ui.output_text("control", inline=True)),
                ui.output_text("current", inline=True),
                class_="control-top",
            ),
            ui.div(
                ui.input_action_button("less", icon("minus"), aria_label="Decrease selected value"),
                *(
                    ui.panel_conditional(
                        f"input.mode === '{key}'",
                        ui.input_slider(
                            key, label, lo, hi, start, step=step, width="100%", sep=","
                        ),
                    )
                    for key, case in views.items()
                    for label, lo, hi, step, start in [case.slider]
                ),
                ui.input_action_button("more", icon("plus"), aria_label="Increase selected value"),
                class_="adjust",
            ),
            ui.output_ui("meaning"),
            class_="setting",
        ),
        ui.div(
            ui.div(icon("target"), "Derive your answer", class_="kicker"),
            ui.output_ui("problem", aria_live="polite"),
            ui.input_text(
                "estimate",
                "Number to three decimals",
                placeholder="Use the units above",
                width="100%",
            ),
            ui.input_action_button("check", "Check calculation", class_="btn-primary"),
            ui.output_ui("feedback", aria_live="polite"),
            ui.div(
                ui.input_action_button("reveal", "Worked solution"),
                ui.input_action_button("advance", "Next case"),
                style="display:flex;flex-wrap:wrap;gap:8px;margin-top:12px",
            ),
            class_="practice",
        ),
        class_="panel controls",
    )
    extra = None
    if code == "L05":
        extra = ui.tags.section(
            ui.h2("L06 · Reinsurance by rank"),
            ui.p(
                "Replace d with the third largest loss. Derive a price and test what happens at ties."
            ),
            ui.download_button("rank_book", "Download L06 notebook", icon=icon("download")),
            class_="panel practice",
            id="practicals",
            style="margin-top:20px",
        )
    page = layout(
        code,
        title,
        MODEL[code] + " Money is in €1,000 unless labelled otherwise.",
        STYLE,
        visual({k: v.label for k, v in views.items()}),
        panel,
        after=extra,
    )

    def server(input, output, session):
        response = reactive.value(None)

        @reactive.calc
        def value():
            return int(input[input.mode()]())

        @reactive.calc
        def data():
            g = grid(input.mode())
            _, low, _, step, _ = views[input.mode()].slider
            return g, (value() - low) // step

        @reactive.effect
        def buttons():
            _, low, high, _, _ = views[input.mode()].slider
            ui.update_action_button("less", disabled=value() == low)
            ui.update_action_button("more", disabled=value() == high)
            ui.update_action_button(
                "advance", label="First case" if input.mode() == modes[-1] else "Next case"
            )

        @reactive.effect
        @reactive.event(input.mode, value, input.reset)
        def clear():
            response.set(None)
            ui.update_text("estimate", value="")

        @reactive.effect
        @reactive.event(input.reset)
        def reset():
            for k, case in views.items():
                ui.update_slider(k, value=case.slider[-1])
            ui.update_radio_buttons("mode", selected=modes[0])

        @reactive.effect
        @reactive.event(input.advance)
        def advance():
            ui.update_radio_buttons(
                "mode", selected=modes[(modes.index(input.mode()) + 1) % len(modes)]
            )

        def adjust(direction):
            _, low, high, step, _ = views[input.mode()].slider
            ui.update_slider(input.mode(), value=max(low, min(high, value() + direction * step)))

        @reactive.effect
        @reactive.event(input.more)
        def more():
            adjust(1)

        @reactive.effect
        @reactive.event(input.less)
        def less():
            adjust(-1)

        @reactive.effect
        @reactive.event(input.check)
        def grade():
            response.set(input.estimate())

        @reactive.effect
        @reactive.event(input.reveal)
        def reveal():
            response.set(True)

        @render.ui
        def problem():
            return ui.p(views[input.mode()].task, style="margin:10px 0;font-weight:600")

        @render.ui
        def feedback():
            case = views[input.mode()]
            attempt = response.get()
            if attempt is None:
                return ui.tags.details(
                    ui.tags.summary("Hint"), ui.p(case.hint), style="margin-top:10px"
                )
            answer = target(input.mode(), value())
            if attempt is not True:
                result = check_number(attempt, answer)
                if result is None:
                    return ui.p(
                        "Enter a finite decimal without a unit or thousands separator.",
                        class_="retry",
                        style="padding:10px;margin-top:10px",
                    )
                if not result:
                    return ui.p(
                        f"Try again. {case.hint}",
                        class_="retry",
                        style="padding:10px;margin-top:10px",
                    )
            return ui.TagList(
                ui.div(
                    ui.strong(
                        ("Solution" if attempt is True else "Correct") + f" · {answer:.6g}. "
                    ),
                    case.solution,
                    class_="result success",
                ),
                ui.tags.details(
                    ui.tags.summary("Check your argument"),
                    ui.p(DEFENCE[input.mode()]),
                    style="margin-top:12px",
                ),
            )

        @reactive.effect
        @reactive.event(input.notes)
        def notes():
            sections = [
                ui.p(MODEL[code]),
                ui.p(
                    "Amounts use thousands of euros. Treat the observed bills as equally weighted where a list is given."
                ),
            ]
            if code in ("L01", "L02", "L05"):
                sections.extend(
                    [
                        ui.h3("Baseline binomial account"),
                        ui.p(
                            "Four independent exposures pay 0, 0.5 or 1.5 with weights 2, 1, 1 out of four. For S = 0, 0.5, …, 6, divide each mass below by 256."
                        ),
                        ui.div(
                            " · ".join(str(round(p * 256)) for p in annual().pmf), class_="equation"
                        ),
                    ]
                )
            for v in views.values():
                sections.extend(
                    [ui.h3(v.label), ui.p(v.instruction), ui.p(v.hint), ui.p(v.defense)]
                )
            ui.modal_show(lesson_notes(f"{code} · {title}", *sections, ui.p(READING[code])))

        @render.text
        def control():
            return views[input.mode()].slider[0]

        @render.text
        def current():
            return f"{value():,}"

        @render.ui
        def meaning():
            return ui.p(views[input.mode()].instruction)

        @render.text
        def chart_title():
            return data()[0].title

        @render.ui
        def legend():
            g, _ = data()
            return ui.div(
                *(
                    ui.span(
                        ui.HTML(
                            f'<svg width="26" height="10" aria-hidden="true"><path d="M0 5H26" stroke="{COLORS[j]}" stroke-dasharray="{DASH[j] or "none"}" stroke-width="3"/></svg>'
                        ),
                        label,
                    )
                    for j, label in enumerate(g.labels)
                ),
                class_="legend",
            )

        @render.ui
        def chart():
            return drawings(draw, *data())

        @render.ui
        def caption():
            g, i = data()
            return note(
                " · ".join(
                    f"{label} {g.display(s[i])}"
                    for label, s in zip(g.labels, g.values, strict=True)
                )
                + ".",
                ui.div(ui.strong("Defend your reasoning. "), views[input.mode()].defense),
            )

        @render.text
        def table_title():
            return "Selected values"

        @render.ui
        def ledger():
            g, i = data()
            rows = sorted({0, max(0, i - 1), i, min(i + 1, len(g.x) - 1), len(g.x) - 1})
            return table(
                [g.x_label, *g.labels],
                [[f"{g.x[j]:g}", *(g.display(s[j]) for s in g.values)] for j in rows],
                f"CSV values use {g.y_label.lower()}. Probabilities are fractions. Use Notes for assumptions.",
                rows.index(i),
            )

        @render.download_button(filename=code.lower() + "_grid.csv")
        def ledger_csv():
            g, i = data()
            stream = StringIO()
            writer = csv.writer(stream)
            writer.writerow(["view", *g.columns(), "selected"])
            for j, row in enumerate(zip(*g.columns().values(), strict=True)):
                writer.writerow([input.mode(), *row, int(i == j)])
            yield stream.getvalue()

        @render.download_button(filename=notebook_path.name)
        def notebook():
            return str(notebook_path)

        if code == "L05":
            rank = notebook_path.with_name("l06_rank_reinsurance.ipynb")

            @render.download_button(filename=rank.name)
            def rank_book():
                return str(rank)

    return App(page, server)
