"""Counting claims. Launch with python -m ruin_theory.lessons F02."""

from pathlib import Path

import numpy as np
from shiny import App, reactive, render, ui

from ruin_theory.lessons._ui import icon, lesson_header

from counts import DEFAULT_RATE, INITIAL_SEED, REPEATS, TAIL, YEARS, choices, experiment
from plots import distribution, timeline

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[1] / "notebooks" / "validation" / "f02_counting_claims.ipynb"


def notes():
    return ui.modal(
        ui.p(
            "Imagine an insurer with the same exposure throughout the year. Each claim "
            "counts once, whatever its cost. Why can a quiet year follow a busy one?"
        ),
        ui.h3("One record"),
        ui.p(
            "N(t) counts all arrivals up to and including time t in years. Each jump "
            "adds one claim. Year j contains arrivals strictly after j − 1 and through j. "
            "Select a year to subtract the two cumulative counts."
        ),
        ui.div("N(j) − N(j − 1)  ∼  Poisson(λ)", class_="equation"),
        ui.p(
            "For a homogeneous Poisson process the counts on disjoint intervals are "
            "independent. Gaps between claims are independent exponential waiting times "
            "with mean 1/λ years. The expected count by time t is λt."
        ),
        ui.h3("A year with no claims"),
        ui.p(
            "No claim by time t means the first waiting time exceeds t. With λ claims "
            "per year, the probability of this event is exp(−λt). For one year, set t = 1."
        ),
        ui.h3("How to compare"),
        ui.p(
            "Moving λ reuses the random draws for the five-year path. A higher rate "
            "shortens the gaps. Draw again changes the seed. The second view draws "
            "10,000 independent annual totals from the Poisson law using a separate "
            "random stream. Its final bar includes every count of eight or more."
        ),
        ui.p(
            "This model assumes a constant rate. A good match to simulated counts "
            "cannot show that a real insurer has constant exposure or independent arrivals."
        ),
        ui.h3("Reading"),
        ui.p(
            "Claude Lefèvre, handwritten ruin theory course, p. 1. S. Asmussen and H. "
            "Albrecher, Ruin Probabilities, 2nd edition (2010), Chapter I, §3, pp. 11–13."
        ),
        title="F02 · Counting claims",
        easy_close=True,
        footer=ui.modal_button("Back to the experiment", class_="btn-primary"),
    )


def visual():
    return ui.tags.section(
        ui.div(
            ui.h2(ui.output_text("chart_title", inline=True)),
            ui.input_radio_buttons(
                "mode",
                "Observation window",
                {"path": "One record", "many": "10,000 years"},
                inline=True,
            ),
            class_="plot-heading",
        ),
        ui.output_ui("legend"),
        ui.output_ui("chart"),
        ui.div(ui.output_ui("caption"), class_="caption", aria_live="polite"),
        class_="panel figure-panel",
    )


def controls():
    return ui.tags.aside(
        ui.div(
            ui.div(
                ui.h2("Annual rate λ"), ui.output_text("current", inline=True), class_="control-top"
            ),
            ui.div(
                ui.input_action_button("less", icon("minus"), aria_label="Decrease rate by 0.5"),
                ui.input_slider(
                    "rate", "Mean claims per year", 0.5, 5, DEFAULT_RATE, step=0.5, width="100%"
                ),
                ui.input_action_button("more", icon("plus"), aria_label="Increase rate by 0.5"),
                class_="adjust",
            ),
            ui.output_ui("gap", aria_live="polite"),
            ui.div(
                ui.input_action_button("draw", "Draw again", icon=icon("reset")),
                ui.output_text("sample", inline=True),
                class_="resample",
            ),
            class_="setting",
        ),
        ui.div(
            ui.div(icon("target"), "Your turn", class_="kicker"),
            ui.input_radio_buttons(
                "answer",
                "What is the chance of a claim-free year?",
                choices(DEFAULT_RATE),
                selected=[],
            ),
            ui.input_action_button(
                "check", ui.span("Check answer", icon("next")), class_="btn-primary", disabled=True
            ),
            ui.output_ui("feedback", aria_live="polite"),
            ui.panel_conditional(
                "output.graded === 'yes'", ui.input_action_button("compare", "Try another rate")
            ),
            ui.div(ui.output_text("graded"), class_="sr-only", aria_hidden="true"),
            class_="practice",
        ),
        class_="panel controls",
    )


app_ui = ui.page_fluid(
    lesson_header("F02"),
    ui.tags.style((HERE / "frequency.css").read_text(encoding="utf-8")),
    ui.tags.main(
        ui.div(
            ui.div(
                ui.div(ui.span("F02"), "Foundations", class_="eyebrow"),
                ui.h1("Counting claims"),
                ui.p("The claim rate stays the same each year. Why can the annual counts differ?"),
            ),
            ui.input_action_button("reset", "Reset lesson", icon=icon("reset")),
            class_="intro",
        ),
        ui.div(visual(), controls(), class_="workspace"),
        ui.tags.section(
            ui.div(
                ui.h2(icon("ledger"), ui.output_text("table_title", inline=True)),
                ui.download_button("ledger_csv", "Download CSV", icon=icon("download")),
                class_="ledger-title",
            ),
            ui.output_ui("ledger"),
            class_="panel ledger",
        ),
        class_="wrap",
    ),
    title="F02 · Counting claims | Ruin 101",
    lang="en",
)


def server(input, output, session):
    seed = reactive.value(INITIAL_SEED)
    submitted = reactive.value(None)

    @reactive.calc
    def record():
        return experiment(input.rate(), seed.get())

    @reactive.calc
    def many():
        return input.mode() == "many"

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(notes())

    @reactive.effect
    @reactive.event(input.draw)
    def draw_again():
        seed.set(seed.get() + 1)

    @reactive.effect
    @reactive.event(input.less)
    def decrease():
        ui.update_slider("rate", value=max(0.5, input.rate() - 0.5))

    @reactive.effect
    @reactive.event(input.more)
    def increase():
        ui.update_slider("rate", value=min(5, input.rate() + 0.5))

    @reactive.effect
    @reactive.event(input.reset)
    def reset():
        seed.set(INITIAL_SEED)
        ui.update_slider("rate", value=DEFAULT_RATE)
        ui.update_radio_buttons("mode", selected="path")

    @reactive.effect
    @reactive.event(input.rate, input.reset, ignore_init=True)
    def clear_answer():
        submitted.set(None)
        ui.update_radio_buttons("answer", choices=choices(input.rate()), selected=[])

    @reactive.effect
    def buttons():
        ui.update_action_button("less", disabled=input.rate() == 0.5)
        ui.update_action_button("more", disabled=input.rate() == 5)
        ui.update_action_button("check", disabled=not input.answer() or bool(submitted.get()))
        ui.update_action_button("compare", label=f"Try λ = {1 if input.rate() != 1 else 2}")

    @reactive.effect
    @reactive.event(input.check)
    def grade():
        if input.answer() in choices(input.rate()):
            submitted.set(input.answer())

    @reactive.effect
    @reactive.event(input.compare)
    def compare():
        ui.update_slider("rate", value=1 if input.rate() != 1 else 2)

    @render.text
    def graded():
        return "yes" if submitted.get() else "no"

    @render.text
    def current():
        return f"{input.rate():g} / year"

    @render.text
    def sample():
        return f"Seed {seed.get()}"

    @render.ui
    def gap():
        months = 12 / input.rate()
        return ui.p(
            "Mean waiting time ",
            ui.strong(f"{months:.2f}".rstrip("0").rstrip(".") + " months"),
            " between claims.",
        )

    @render.text
    def chart_title():
        return "Annual counts" if many() else "Five years of claims"

    @render.ui
    def legend():
        labels = (
            (("bars", "Simulated years"), ("model", "Poisson probability"))
            if many()
            else (("earned", "Cumulative count"), ("paid", "New claim"), ("average", "Mean λt"))
        )
        return ui.div(
            *(ui.span(ui.tags.i(class_="key " + key), label) for key, label in labels),
            class_="legend",
        )

    @render.ui
    def chart():
        draw = distribution if many() else timeline
        return ui.TagList(*(ui.HTML(draw(record(), compact=small)) for small in (False, True)))

    @render.ui
    def caption():
        r = record()
        if many():
            average = np.mean(r.repeated)
            message = ui.div(
                ui.strong(f"Sample mean {average:.3f}. "),
                f"The model mean is {r.rate:g} per year. The last bar includes all counts of 8 or more.",
            )
        else:
            total = len(r.times)
            message = ui.div(
                ui.strong(f"{total} observed · {r.rate * YEARS:g} expected. "),
                "Each jump adds one claim. A flat stretch means no new arrivals.",
            )
        return ui.TagList(icon("info"), message)

    @render.ui
    def feedback():
        answer = submitted.get()
        if not answer:
            return ui.p("Use the first waiting time as a clue.", class_="hint")
        r = record()
        good = answer == "none"
        reason = {
            "none": "A quiet year means the first wait exceeds one year.",
            "never": "An average does not guarantee a claim.",
            "ratio": "The first wait has an exponential tail.",
            "one_plus": "That is the chance of at least one claim.",
        }[answer]
        return ui.TagList(
            ui.p("You chose ", ui.strong(choices(r.rate)[answer]), ".", class_="picked"),
            ui.div(
                ui.strong("Correct. " if good else "Look again. "),
                reason,
                ui.div(f"P(N(1) = 0) = exp(−{r.rate:g}) ≈ {r.p_zero:.1%}"),
                class_="result " + ("success" if good else "retry"),
            ),
        )

    @render.text
    def table_title():
        return "Annual frequencies" if many() else "Arrival ledger"

    @render.ui
    def ledger():
        r = record()
        if many():
            headings = ["Claims", "Years", "Observed", "Poisson"]
            counts, probabilities = r.histogram()
            rows = [
                (str(i) if i < TAIL else f"{TAIL}+", f"{n:,}", f"{n / REPEATS:.2%}", f"{p:.2%}")
                for i, (n, p) in enumerate(zip(counts, probabilities))
            ]
            foot = "The observed share is the number of years in a row divided by 10,000."
        else:
            headings = ["Claim", "Year", "Time (years)", "Wait (years)"]
            rows = [
                (str(i), str(int(np.ceil(t))), f"{t:.4f}", f"{gap:.4f}")
                for i, (t, gap) in enumerate(zip(r.times, r.gaps), 1)
            ]
            if not rows:
                return ui.p(
                    "No arrivals in five years. The first wait exceeds five years.", class_="empty"
                )
            foot = (
                "The first wait starts at time zero. Times are rounded after assigning years. "
                "The final unfinished wait is excluded."
            )
        return ui.TagList(
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(*(ui.tags.th(h, scope="col") for h in headings))),
                ui.tags.tbody(
                    *(
                        ui.tags.tr(
                            ui.tags.th(row[0], scope="row"), *(ui.tags.td(item) for item in row[1:])
                        )
                        for row in rows
                    )
                ),
            ),
            ui.p(foot, class_="foot"),
        )

    @render.download_button(
        filename=lambda: "f02_annual_counts.csv" if many() else "f02_arrivals.csv"
    )
    def ledger_csv():
        r = record()
        if many():
            yield "annual_rate,seed,replicate,claim_count\n"
            for i, n in enumerate(r.repeated, 1):
                yield f"{r.rate},{r.seed},{i},{n}\n"
        else:
            yield "annual_rate,seed,claim,year,time_years,wait_years\n"
            for i, (t, gap) in enumerate(zip(r.times, r.gaps), 1):
                yield f"{r.rate},{r.seed},{i},{int(np.ceil(t))},{t},{gap}\n"

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
