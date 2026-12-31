"""The distribution of a claim. Launch with python -m ruin_theory.lessons F03."""

from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._ui import icon, lesson_header

from curves import survival_chart
from severity import (
    DEFAULT_PERCENTILE,
    DEFAULT_THRESHOLD,
    INITIAL_SEED,
    NAMES,
    SIZE,
    experiment,
    probability_above,
    quantiles,
)

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[1] / "notebooks" / "validation" / "f03_claim_distribution.ipynb"
ANSWERS = {"exp": NAMES[0], "pareto": NAMES[1], "tie": "Both are equal"}


def notes():
    return ui.modal(
        ui.p(
            "A claims team reviews each payment X strictly above a threshold x. "
            "One observation is one payment in euros. We know a claim has occurred. "
            "There is no observation period or reserve to track here."
        ),
        ui.h3("Two models for the same mean"),
        ui.p(
            "The exponential rate is 0.001 per euro, so its scale and mean are €1,000. "
            "For Pareto type I the shape is 1.5 and the scale is the smallest possible "
            "payment, K = €1,000 / 3. Its mean is 1.5K / (1.5 − 1) = €1,000."
        ),
        ui.div("Exponential   P(X > x) = exp(−x / 1,000)", class_="equation"),
        ui.div(
            "Pareto I   P(X > x) = (K / x)", ui.tags.sup("1.5"), "   for x ≥ K", class_="equation"
        ),
        ui.p(
            "For 0 ≤ x < K the Pareto probability is one. The graph stops at €8,000. "
            "Both models allow larger payments. On the log scale each move from "
            "100% to 10%, from 10% to 1% or from 1% to 0.1% covers the same distance."
        ),
        ui.h3("Read the same graph in two directions"),
        ui.p(
            "Threshold fixes an amount. Read up to each curve for the probability of "
            "a larger payment. Percentile fixes a probability. At the 95th percentile, "
            "5% of payments exceed the amount. Read across at 5%, then down to euros."
        ),
        ui.h3("From a model to a sample"),
        ui.p(
            "The coloured curves are exact. Each sample contains 10,000 independent "
            "claims from one model. Count the payments strictly above x or sort them "
            "and take the 9,500th for the 95th percentile. Changing the marker keeps "
            "the samples fixed. Draw again replaces both samples."
        ),
        ui.p(
            "The second raw moment averages squared amounts. For Pareto I the moment "
            "of order r is finite only for r below the shape. A finite list of simulated "
            "amounts always gives a finite average of squares here."
        ),
        ui.h3("Reading"),
        ui.p(
            "Claude Lefèvre, handwritten ruin theory course, pp. 1, 18, 20–21. "
            "S. Asmussen and H. Albrecher, Ruin Probabilities, 2nd edition (2010), "
            "Chapter I, §2, Examples 2.1 and 2.9, equations (2.1) and (2.9)."
        ),
        title="F03 · The distribution of a claim",
        easy_close=True,
        footer=ui.modal_button("Back to the experiment", class_="btn-primary"),
    )


def visual():
    return ui.tags.section(
        ui.div(
            ui.h2("One claim, two models"),
            ui.input_radio_buttons(
                "mode",
                "Read the graph by",
                {"threshold": "Threshold", "percentile": "Percentile"},
                inline=True,
            ),
            class_="plot-heading",
        ),
        ui.div(
            ui.span(ui.tags.i(class_="key earned"), "Exponential"),
            ui.span(ui.tags.i(class_="key pareto"), "Pareto I"),
            ui.span(ui.tags.i(class_="key guide"), ui.output_text("guide", inline=True)),
            class_="legend",
        ),
        ui.output_ui("chart"),
        ui.output_ui("readout", aria_live="polite"),
        ui.div(ui.output_ui("caption"), class_="caption"),
        class_="panel figure-panel",
    )


def controls():
    return ui.tags.aside(
        ui.div(
            ui.div(
                ui.h2(ui.output_text("control", inline=True)),
                ui.output_text("current", inline=True),
                class_="control-top",
            ),
            ui.div(
                ui.input_action_button("less", icon("minus"), aria_label="Decrease selected value"),
                ui.panel_conditional(
                    "input.mode === 'threshold'",
                    ui.input_slider(
                        "threshold",
                        "Review threshold in euros",
                        500,
                        8000,
                        DEFAULT_THRESHOLD,
                        step=500,
                        sep=",",
                        width="100%",
                    ),
                ),
                ui.panel_conditional(
                    "input.mode === 'percentile'",
                    ui.input_slider(
                        "percentile",
                        "Percentile level",
                        90,
                        99,
                        DEFAULT_PERCENTILE,
                        step=1,
                        width="100%",
                    ),
                ),
                ui.input_action_button("more", icon("plus"), aria_label="Increase selected value"),
                class_="adjust",
            ),
            ui.output_ui("meaning"),
            ui.div(
                ui.input_action_button("draw", "Draw again", icon=icon("reset")),
                ui.output_text("sample", inline=True),
                class_="resample",
            ),
            class_="setting",
        ),
        ui.div(
            ui.div(icon("target"), "Your turn", class_="kicker"),
            ui.input_radio_buttons("answer", "Which model?", ANSWERS, selected=[]),
            ui.input_action_button(
                "check", ui.span("Check answer", icon("next")), class_="btn-primary", disabled=True
            ),
            ui.output_ui("feedback", aria_live="polite"),
            ui.panel_conditional(
                "output.graded === 'yes'", ui.input_action_button("compare", "Show on graph")
            ),
            ui.div(ui.output_text("graded"), class_="sr-only", aria_hidden="true"),
            class_="practice",
        ),
        class_="panel controls",
    )


app_ui = ui.page_fluid(
    lesson_header("F03"),
    ui.tags.style((HERE / "severity.css").read_text(encoding="utf-8")),
    ui.tags.main(
        ui.div(
            ui.div(
                ui.div(ui.span("F03"), "Foundations", class_="eyebrow"),
                ui.h1("The distribution of a claim"),
                ui.p(
                    "Both models average €1,000 per claim. Which has a larger share of payments above the review threshold?"
                ),
            ),
            ui.input_action_button("reset", "Reset lesson", icon=icon("reset")),
            class_="intro",
        ),
        ui.div(visual(), controls(), class_="workspace"),
        ui.tags.section(
            ui.div(
                ui.h2(icon("ledger"), "Model and sample"),
                ui.download_button("ledger_csv", "Download CSV", icon=icon("download")),
                class_="ledger-title",
            ),
            ui.output_ui("ledger"),
            class_="panel ledger",
        ),
        class_="wrap",
    ),
    title="F03 · The distribution of a claim | Ruin 101",
    lang="en",
)


def server(input, output, session):
    seed = reactive.value(INITIAL_SEED)
    submitted = reactive.value(None)

    @reactive.calc
    def samples():
        return experiment(seed.get())

    @reactive.calc
    def inverse():
        return input.mode() == "percentile"

    @reactive.calc
    def selected():
        return input.percentile() if inverse() else input.threshold()

    @reactive.calc
    def target():
        # Predict at a different setting before moving the guide there.
        if inverse():
            return 99 if selected() <= 97 else 95
        return 6000 if selected() <= 3500 else 2000

    @reactive.calc
    def bounds():
        return (90, 99, 1) if inverse() else (500, 8000, 500)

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
        low, _, step = bounds()
        ui.update_slider(input.mode(), value=max(low, selected() - step))

    @reactive.effect
    @reactive.event(input.more)
    def increase():
        _, high, step = bounds()
        ui.update_slider(input.mode(), value=min(high, selected() + step))

    @reactive.effect
    @reactive.event(input.reset)
    def reset():
        seed.set(INITIAL_SEED)
        ui.update_slider("threshold", value=DEFAULT_THRESHOLD)
        ui.update_slider("percentile", value=DEFAULT_PERCENTILE)
        ui.update_radio_buttons("mode", selected="threshold")

    @reactive.effect
    @reactive.event(input.mode, input.threshold, input.percentile, input.reset)
    def question():
        submitted.set(None)
        prompt = (
            f"Which model has the higher {target()}th percentile?"
            if inverse()
            else f"Which model gives a higher chance of a claim above €{target():,}?"
        )
        ui.update_radio_buttons("answer", label=prompt, choices=ANSWERS, selected=[])

    @reactive.effect
    def buttons():
        low, high, _ = bounds()
        ui.update_action_button("less", disabled=selected() == low)
        ui.update_action_button("more", disabled=selected() == high)
        ui.update_action_button("check", disabled=not input.answer() or bool(submitted.get()))
        label = f"{target()}th percentile" if inverse() else f"€{target():,}"
        ui.update_action_button("compare", label=f"Show {label} on the graph")

    @reactive.effect
    @reactive.event(input.check)
    def grade():
        if input.answer() in ANSWERS:
            submitted.set(input.answer())

    @reactive.effect
    @reactive.event(input.compare)
    def compare():
        ui.update_slider(input.mode(), value=target())

    @render.text
    def graded():
        return "yes" if submitted.get() else "no"

    @render.text
    def control():
        return "Percentile" if inverse() else "Review threshold"

    @render.text
    def current():
        return f"{selected()}%" if inverse() else f"€{selected():,}"

    @render.text
    def guide():
        return f"{100 - selected()}% above" if inverse() else f"Above €{selected():,}"

    @render.text
    def sample():
        return f"Seed {seed.get()}"

    @render.ui
    def meaning():
        if inverse():
            return ui.p(
                ui.strong(f"{100 - selected()}%"), " of payments exceed each model’s amount."
            )
        return ui.p("Review a payment only if it is ", ui.strong(f"above €{selected():,}"), ".")

    @render.ui
    def chart():
        return ui.TagList(
            *(
                ui.HTML(
                    survival_chart(
                        input.threshold(), input.percentile(), inverse=inverse(), compact=small
                    )
                )
                for small in (False, True)
            )
        )

    @render.ui
    def readout():
        results = []
        values = quantiles(selected() / 100) if inverse() else probability_above(selected())
        for name, value, sample in zip(NAMES, values, samples()):
            if inverse():
                exact = f"€{value:,.0f}"
                observed = f"Sample €{sample.percentile(selected()):,.0f}"
            else:
                exact = f"{value:.2%}"
                count = sample.above(selected())
                observed = f"Sample {count / SIZE:.2%} · {count:,} of {SIZE:,}"
            results.append(
                ui.div(ui.div(name, ui.strong(exact)), ui.tags.small(observed), class_="reading")
            )
        return ui.TagList(*results)

    @render.ui
    def caption():
        if inverse():
            instruction = ui.div(
                ui.strong(f"Start at {100 - selected()}% on the left. "),
                "Follow the dashed line across, then read down from each marker to find the payment.",
            )
        else:
            instruction = ui.div(
                ui.strong("Read up from the threshold. "),
                "The higher curve gives the larger chance of review. Each step from 10% to 1% "
                "or 1% to 0.1% divides the chance by ten.",
            )
        return ui.TagList(icon("info"), instruction)

    @render.ui
    def feedback():
        answer = submitted.get()
        if not answer:
            return ui.p("Predict before moving the guide.", class_="hint")
        if inverse():
            a, b = quantiles(target() / 100)
            detail = f"At {100 - target()}% above, read €{a:,.0f} for exponential and €{b:,.0f} for Pareto I."
        else:
            a, b = probability_above(target())
            detail = f"Above €{target():,}, the chances are {a:.2%} for exponential and {b:.2%} for Pareto I."
        correct = answer == ("exp" if a > b else "pareto")
        return ui.TagList(
            ui.p("You chose ", ui.strong(ANSWERS[answer]), ".", class_="picked"),
            ui.div(
                ui.strong("Correct. " if correct else "Look again. "),
                detail,
                " Equal means can hide this reversal.",
                class_="result " + ("success" if correct else "retry"),
            ),
        )

    @render.ui
    def ledger():
        def cell(model, sample):
            return ui.tags.td(ui.strong(model), ui.span(sample))

        def row(label, cells):
            return ui.tags.tr(ui.tags.th(label, scope="row"), *cells)

        rows = []
        for order, label in [(1, "Mean (€)"), (2, "Second moment (€²)")]:
            cells = []
            for sample in samples():
                exact, observed = sample.moment(order)
                model = "Infinite" if exact == float("inf") else f"{exact:,.0f}"
                cells.append(cell(model, f"{observed:,.0f}"))
            rows.append(row(label, cells))
        for level in (95, 99):
            rows.append(
                row(
                    f"{level}th percentile (€)",
                    [
                        cell(f"{exact:,.0f}", f"{sample.percentile(level):,.0f}")
                        for exact, sample in zip(quantiles(level / 100), samples())
                    ],
                )
            )
        return ui.TagList(
            ui.tags.table(
                ui.tags.thead(
                    ui.tags.tr(*(ui.tags.th(h, scope="col") for h in ("Per claim", *NAMES)))
                ),
                ui.tags.tbody(*rows),
            ),
            ui.p(
                ui.strong("Model in bold. "),
                "Sample below, from 10,000 claims per model. "
                "The second moment averages squared amounts. A finite sample can hide an infinite moment.",
                class_="foot",
            ),
        )

    @render.download_button(filename="f03_claim_amounts.csv")
    def ledger_csv():
        a, b = samples()
        draw_seed = seed.get()
        yield "seed,draw,exponential_eur,pareto_type_i_eur\n"
        for i, (x, y) in enumerate(zip(a.values, b.values), 1):
            yield f"{draw_seed},{i},{x},{y}\n"

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
