"""F09. How much does a fixed number of independent histories tell us?"""

from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._intervals import BATCHES, SIZES, batches, checkpoints
from ruin_theory.lessons._portfolio import SEED, benchmark, next_sample_seed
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
from ruin_theory.lessons._review_plots import limits, repetitions

NOTEBOOK = (
    Path(__file__).resolve().parents[2] / "notebooks/validation/f09_simulation_uncertainty.ipynb"
)
TARGET = benchmark(3)
MODES = {"prefix": "F08 sample", "zero": "No failures", "sim": "20 batches"}
SETTINGS = {
    "prefix": ("Histories", 1, len(SIZES), 1, len(SIZES)),
    "zero": ("Histories", 1, len(SIZES), 1, 1),
    "sim": ("Inspect batch", 1, BATCHES, 1, 1),
}
QUESTIONS = {
    "prefix": (
        "What is one observation in this calculation?",
        {"path": "One history", "bill": "One claim", "year": "One year", "hit": "One deficit"},
        "path",
        "For each ten-year history record one if ruin occurred and zero otherwise. A second deficit adds no observation.",
        "Try zero failures",
    ),
    "zero": (
        "You observe no failures. What follows?",
        {
            "safe": "Risk is zero",
            "possible": "Risk may be positive",
            "more": "Risk exceeds 50%",
            "certain": "Every path is safe",
        },
        "possible",
        "For a model probability p below one, the chance of no failures is (1 − p)ⁿ. Even a positive risk can give a zero count.",
        "Compare 20 batches",
    ),
    "sim": (
        "What does a 95% confidence level describe?",
        {
            "fixed": "This one interval",
            "paths": "Safe histories",
            "repeat": "Repeated samples",
            "quota": "19 hits every time",
        },
        "repeat",
        "Repeat the sampling rule at a fixed size. Wilson targets 95% coverage approximately. The exact method covers at least 95% under the binomial model.",
        "Return to F08’s sample",
    ),
}
HINTS = {
    "prefix": "Think of the denominator in F08.",
    "zero": "Could a risky insurer have a quiet run?",
    "sim": "Would the count have to be 19 in every set of 20?",
}

app_ui = lesson_page(
    "F09",
    "Uncertainty from a finite simulation",
    "What can zero observed failures tell us about the chance of ruin?",
    STYLE,
    MODES,
    SETTINGS,
    QUESTIONS,
)


def server(input, output, session):
    seed, selected = practice(
        input, SETTINGS, QUESTIONS, HINTS, SEED, advance_seed=next_sample_seed
    )

    @reactive.calc
    def rows():
        return batches(seed.get()) if input.mode() == "sim" else checkpoints(input.mode() == "zero")

    def current_row():
        return rows()[selected() - 1]

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(
            lesson_notes(
                "F09 · Uncertainty from a finite simulation",
                ui.p(
                    "Return to €3,000 in F08. Premium is €1,250 per year. Independent exponential payments average €1,000 and are independent of Poisson arrivals at rate one per year."
                ),
                ui.h3("1 · Keep one flag per history"),
                ui.p(
                    "Record a strict deficit at any time through year 10. For n independent histories at fixed capital the count K has a binomial law with probability p = ψ(3, 10). F08 used 588 of 2,000. Moving the slider reuses the first n records of that sample. These estimates overlap."
                ),
                ui.h3("2 · Compare two 95% procedures"),
                ui.div(
                    "p̂ = K/n",
                    ui.br(),
                    "Wilson keeps p when n(p̂ − p)² ≤ 1.96² p(1 − p)",
                    class_="equation",
                ),
                ui.p(
                    "The displayed rule rounds the normal critical value. Wilson uses an approximate score test. Clopper–Pearson inverts two binomial tails of 2.5% each. At K = 0 its upper endpoint solves (1 − p)ⁿ = 0.025. Both intervals have a positive upper endpoint."
                ),
                ui.p(
                    "No failures holds the count at zero as a thought experiment. The first ten F08 histories really do have no failures. The twentieth history is the first to fail."
                ),
                ui.h3("3 · Repeat a fixed experiment"),
                ui.p(
                    "Split 2,000 complete histories into 20 disjoint batches of 100. A hit means that the interval contains the fixed numerical probability. The exact procedure covers at least 95% in repeated samples. A set of 20 need not have exactly one miss."
                ),
                ui.p(
                    "The limits describe simulation error under one specified model. They do not account for uncertain claim parameters or repeated decisions about when to stop sampling."
                ),
                ui.p(
                    READING
                    + "XV.1a, pp. 461–462, and V.1, p. 118. E. B. Wilson (1927), pp. 209–210. C. J. Clopper and E. S. Pearson (1934), pp. 406–407."
                ),
            )
        )

    @render.text
    def current():
        return f"{selected()} of 20" if input.mode() == "sim" else f"{current_row().size:,}"

    @render.text
    def chart_title():
        return {
            "prefix": "One estimate, two intervals",
            "zero": "Suppose none fail",
            "sim": "Repeated samples",
        }[input.mode()]

    @render.ui
    def meaning():
        row = current_row()
        if input.mode() == "zero":
            return ui.p("Hypothetical count. Keep zero failures and vary the number of histories.")
        if input.mode() == "sim":
            return ui.p(
                f"Batch {selected()} has ",
                ui.strong(f"{row.failures} failures"),
                " in 100 histories. Draw again replaces all 20 batches.",
            )
        return ui.p(
            "Opening capital €3,000. ",
            ui.strong(f"{row.failures} of {row.size:,}"),
            f" histories fail in ten years ({row.fraction:.2%}). Try the smallest sample.",
        )

    @render.ui
    def legend():
        if input.mode() == "zero":
            return keys(("disc recovered", "Sample fraction 0%"), ("boundary", "Two-sided limits"))
        pairs = [("disc recovered", "Sample fraction"), ("expected", f"Model {TARGET:.2%}")]
        if input.mode() == "sim":
            pairs.append(("disc negative", "Miss"))
        return keys(*pairs)

    @render.ui
    def chart():
        if input.mode() == "sim":
            return drawings(repetitions, rows(), selected() - 1, TARGET)
        return drawings(limits, current_row(), None if input.mode() == "zero" else TARGET)

    @render.ui
    def caption():
        row = current_row()
        if input.mode() == "zero":
            return note(
                "A zero count leaves uncertainty.",
                f"The exact upper limit is {row.exact[1]:.2%}. The axis rescales as the sample size changes.",
            )
        if input.mode() == "sim":
            hits = sum(r.wilson[0] <= TARGET <= r.wilson[1] for r in rows())
            return note(
                f"{hits} of 20 Wilson intervals contain the model value.",
                "The shaded column is the selected batch. Check its limits in the table.",
            )
        status = ["contains" if a <= TARGET <= b else "misses" for a, b in (row.wilson, row.exact)]
        return note(
            f"Wilson {status[0]} the model value.",
            f"Clopper–Pearson {status[1]} it. Each checkpoint uses the first {row.size:,} histories from F08, seed 108.",
        )

    @render.text
    def table_title():
        return "Intervals by batch" if input.mode() == "sim" else "Intervals by sample size"

    @render.ui
    def ledger():
        sim = input.mode() == "sim"
        data = [
            (
                str(i) if sim else f"{r.size:,}",
                r.failures,
                f"{r.fraction:.2%}",
                *(f"{v:.2%}" for v in (*r.wilson, *r.exact)),
            )
            for i, r in enumerate(rows(), 1)
        ]
        return table(
            [
                "Batch" if sim else "Paths",
                "Failures",
                "Estimate",
                "Wilson low",
                "Wilson high",
                "Exact low",
                "Exact high",
            ],
            data,
            {
                "prefix": "These samples overlap. Compare their widths without treating the rows as independent trials.",
                "zero": "Each row supposes zero failures. Exact means Clopper–Pearson.",
                "sim": "Each batch contains 100 different histories. Exact means Clopper–Pearson.",
            }[input.mode()],
            selected() - 1,
        )

    @render.download_button(filename=lambda: f"f09_{input.mode()}.csv")
    def ledger_csv():
        yield "scenario,seed,row,paths,failures,estimate,wilson_low,wilson_high,exact_low,exact_high\n"
        key = {"zero": "", "prefix": SEED, "sim": seed.get()}[input.mode()]
        for i, r in enumerate(rows(), 1):
            yield (
                ",".join(
                    map(
                        str,
                        (input.mode(), key, i, r.size, r.failures, r.fraction, *r.wilson, *r.exact),
                    )
                )
                + "\n"
            )

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
