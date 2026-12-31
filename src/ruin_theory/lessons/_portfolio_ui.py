"""Common ledger, chart and navigation helpers for the ten-year portfolio."""

from pathlib import Path

from shiny import ui

from ._ui import icon

STYLE = Path(__file__).with_name("portfolio.css")
READING = "S. Asmussen and H. Albrecher, Ruin Probabilities, 2nd edition (2010), "


def drawings(plot, *args, **kwargs):
    return ui.TagList(
        *(ui.HTML(plot(*args, compact=compact, **kwargs)) for compact in (False, True))
    )


def keys(*pairs):
    return ui.div(
        *(ui.span(ui.tags.i(class_="key " + key), label) for key, label in pairs), class_="legend"
    )


def note(lead, detail):
    return ui.TagList(icon("info"), ui.div(ui.strong(lead + " "), detail))


def ledger(headers, rows, foot, highlight=None):
    def row(i, cells):
        return ui.tags.tr(
            *(
                (
                    ui.tags.th(value, scope="row", data_label=title)
                    if j == 0
                    else ui.tags.td(value, data_label=title)
                )
                for j, (title, value) in enumerate(zip(headers, cells, strict=True))
            ),
            class_="chosen" if i == highlight else None,
        )

    return ui.TagList(
        ui.tags.table(
            ui.tags.thead(ui.tags.tr(*(ui.tags.th(h, scope="col") for h in headers))),
            ui.tags.tbody(*(row(i, values) for i, values in enumerate(rows))),
        ),
        ui.p(foot, class_="foot"),
    )


def lesson_notes(title, *sections):
    return ui.modal(
        *sections,
        title=title,
        easy_close=True,
        footer=ui.modal_button("Back to the experiment", class_="btn-primary"),
    )
