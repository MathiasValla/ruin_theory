"""F07. Compare two events using the same full claim histories."""

from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._portfolio import EXAMPLE, N, SEED, cohort, next_sample_seed
from ruin_theory.lessons._portfolio_plots import cash, scatter, trajectory
from ruin_theory.lessons._portfolio_ui import (
    READING,
    STYLE,
    drawings,
    keys,
    ledger as table,
    lesson_notes,
    note,
)
from ruin_theory.lessons._practice import lesson_page, practice

NOTEBOOK = (
    Path(__file__).resolve().parents[2] / "notebooks/validation/f07_balance_at_maturity.ipynb"
)
TITLE = "Ruin and the balance at maturity"
MODES = {"record": "One path", "cells": "Two tests", "sim": "Simulation"}
SETTINGS = {
    "record": ("Inspect path", 1, 20, 1, 1),
    "cells": ("Locate path", 1, 20, 1, 1),
    "sim": ("Capital (€1,000)", 1, 6, 1, 3),
}
QUESTIONS = {
    "record": (
        "A reserve ends positive. What does that tell us about earlier ruin?",
        {
            "yes": "It occurred",
            "no": "It was avoided",
            "either": "Either is possible",
            "zero": "It touched zero",
        },
        "either",
        "A path can stay nonnegative or recover from a negative reserve. Compare paths 1 and 2.",
        "Classify the 20 paths",
    ),
    "cells": (
        "Why must the empty cell stay empty?",
        {
            "a": "Premium is positive",
            "b": "Claims are random",
            "c": "Minimum ≤ final",
            "d": "Capital is positive",
        },
        "c",
        "The closing instant belongs to the observation period. An account that ends negative must have been negative by that date.",
        "Draw 2,000 histories",
    ),
    "sim": (
        "Which value must you keep to identify ruin from a complete record?",
        {
            "last": "Final reserve",
            "max": "Highest reserve",
            "min": "Lowest reserve",
            "paid": "Total paid",
        },
        "min",
        "Check whether the minimum is strictly negative. The final reserve alone misses paths that cross and subsequently recover.",
        "Return to one path",
    ),
}
HINTS = {
    "record": "Compare the lowest and closing balances.",
    "cells": "Include year 10 in the first test.",
    "sim": "What does each horizontal coordinate measure?",
}
app_ui = lesson_page(
    "F07",
    TITLE,
    "Can a positive closing balance hide an earlier failure?",
    STYLE,
    MODES,
    SETTINGS,
    QUESTIONS,
    linked=("record", "cells"),
)


def cross_table(counts, active):
    labels = [
        ("Ends negative", "fail"),
        ("Recovered", "better"),
        ("Impossible", "empty-cell"),
        ("Stayed safe", "clear"),
    ]

    def cell(i, j):
        label, style = labels[2 * i + j]
        return ui.tags.td(
            ui.tags.b(f"{counts[i, j]:,}"),
            label,
            class_=style + (" marked" if (i, j) == active else ""),
        )

    return ui.tags.table(
        ui.tags.thead(
            ui.tags.tr(
                *(
                    ui.tags.th(s, scope="col")
                    for s in ["By year 10", "Ends below zero", "Ends at or above zero"]
                )
            )
        ),
        ui.tags.tbody(
            *(
                ui.tags.tr(ui.tags.th(title, scope="row"), cell(i, 0), cell(i, 1))
                for i, title in enumerate(["Ruin", "No ruin"])
            )
        ),
        class_="matrix",
        aria_label="Joint classification of both tests",
    )


def server(input, output, session):
    seed, selected = practice(
        input,
        SETTINGS,
        QUESTIONS,
        HINTS,
        SEED,
        advance_seed=next_sample_seed,
        linked=("record", "cells"),
    )

    @reactive.calc
    def records():
        return cohort(seed.get(), N) if input.mode() == "sim" else cohort(EXAMPLE, 20)

    def opening():
        return input.sim() if input.mode() == "sim" else 3

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(
            lesson_notes(
                "F07 · " + TITLE,
                ui.p(
                    "Consider the ten-year portfolio from F06. Each year brings one claim on average. "
                    "The claim process is Poisson. Independent exponential claim amounts average €1,000 "
                    "and are independent of arrivals. Premium income is €1,250 per year."
                ),
                ui.h3("1 · Ask two questions"),
                ui.p(
                    "Begin with €3,000. Did the reserve ever fall below zero through year 10? "
                    "Would the account end below zero if we continued it after a failure? "
                    "The second question is hypothetical. A later recovery leaves the first crossing intact."
                ),
                ui.div(
                    "A = {minimum reserve < 0}",
                    ui.br(),
                    "B = {closing reserve < 0}",
                    class_="equation",
                ),
                ui.h3("2 · Put each path in one cell"),
                ui.p(
                    "The closing reserve cannot be lower than the minimum. Thus B is contained in A. "
                    "The difference consists of paths that cross and end at or above zero. "
                    "Zero counts as nonnegative throughout."
                ),
                ui.h3("3 · Check a separate sample"),
                ui.p(
                    "The first 20 records start at seed 129, chosen for an instructive first path. "
                    "Simulation draws a separate 2,000 records. The horizontal axis measures the "
                    "minimum, the vertical axis the closing reserve. Coincident points may overlap. "
                    "Moving capital translates both balances on every path."
                ),
                ui.p(
                    "Use the full path for both tests. Stopping at ruin would replace the closing "
                    "balance with the balance at failure. Two independent samples cannot identify "
                    "which histories recover."
                ),
                ui.p(
                    "Claude Lefèvre, handwritten course, pp. 1–3, 29 and 31. "
                    + READING
                    + "I.1, equations (1.1)–(1.5), and Chapter V, pp. 115–116."
                ),
            )
        )

    @render.text
    def current():
        return cash(selected()) if input.mode() == "sim" else f"{selected()} of 20"

    @render.text
    def chart_title():
        return {
            "record": "Ten years of reserves",
            "cells": "20 complete paths",
            "sim": "2,000 complete paths",
        }[input.mode()]

    @render.ui
    def meaning():
        if input.mode() == "sim":
            return ui.p(
                "Use the same histories at each capital. ",
                ui.strong("Draw again"),
                " replaces the entire sample.",
            )
        return ui.p(
            "Each path starts at ",
            ui.strong("€3,000"),
            ". Try paths 1, 2 and 5. All accounts continue to year 10.",
        )

    @render.ui
    def legend():
        if input.mode() == "record":
            labels = [("earned", "Reserve"), ("disc safe", "Closing balance"), ("boundary", "Zero")]
            if records().paths[selected() - 1].ruined:
                labels.append(("disc negative", "First crossing"))
            return keys(*labels)
        if input.mode() == "cells":
            return ui.p(
                f"The outline locates path {selected()}. Rows use the minimum. Columns use the final balance.",
                class_="legend",
            )
        return keys(
            ("disc negative", "Ends negative"),
            ("disc recovered", "Recovered"),
            ("disc safe", "No ruin"),
        )

    @render.ui
    def chart():
        sample = records()
        if input.mode() == "sim":
            return drawings(scatter, sample, opening())
        i = selected() - 1
        if input.mode() == "record":
            return drawings(trajectory, sample.paths[i], closing=True)
        a, b = sample.events(3)
        return cross_table(sample.table(3), (int(not a[i]), int(not b[i])))

    @render.ui
    def caption():
        sample = records()
        if input.mode() == "record":
            p = sample.paths[selected() - 1]
            status = (
                f"First crossing at time {p.ruin_time:.3f} years."
                if p.ruined
                else "No ruin through year 10."
            )
            return note(
                status,
                f"Lowest reserve {cash(p.minimum_reserve)}. Closing reserve {cash(p.terminal_reserve)}. Any continuation after ruin is hypothetical.",
            )
        counts = sample.table(opening())
        return note(
            f"{counts[0].sum():,} paths cross zero into deficit.",
            f"A check at year 10 alone detects {counts[0, 0]:,} and misses {counts[0, 1]:,}. "
            "A negative closing reserve always implies ruin.",
        )

    @render.text
    def table_title():
        return "Joint counts" if input.mode() == "sim" else "Balances by path"

    @render.ui
    def ledger():
        s = records()
        if input.mode() == "sim":
            return ui.TagList(
                cross_table(s.table(opening()), None),
                ui.p(
                    "Each dot represents one complete path. The CSV lists all 2,000 paired records.",
                    class_="foot",
                ),
            )
        rows = [
            (
                i,
                cash(p.minimum_reserve),
                cash(p.terminal_reserve),
                f"{p.ruin_time:.3f}" if p.ruined else "—",
                "Yes" if p.ruined else "No",
                "Yes" if p.terminal_reserve < 0 else "No",
            )
            for i, p in enumerate(s.paths, 1)
        ]
        return table(
            ["Path", "Minimum", "Closing", "Ruin time (yr)", "Ruin", "Ends < 0"],
            rows,
            "A dash means no crossing through year 10. The first path is the selected F06 example.",
            selected() - 1,
        )

    @render.download_button(filename=lambda: f"f07_{input.mode()}.csv")
    def ledger_csv():
        s = records()
        u = opening()
        key = seed.get() if input.mode() == "sim" else EXAMPLE
        yield "seed,path,capital_eur,minimum_eur,closing_eur,ruin,ends_negative\n"
        for i, (peak, final) in enumerate(zip(s.peak, s.final_loss), 1):
            yield f"{key},{i},{1000 * u},{1000 * (u - peak)},{1000 * (u - final)},{int(peak > u)},{int(final > u)}\n"

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
