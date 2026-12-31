"""F08. Predict, count crossings, then reveal a finite-horizon benchmark."""

from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._portfolio import (
    EXAMPLE,
    N,
    RESERVES,
    SEED,
    benchmark,
    cohort,
    next_sample_seed,
)
from ruin_theory.lessons._portfolio_plots import cash, trajectory
from ruin_theory.lessons._portfolio_ui import (
    READING,
    STYLE,
    drawings,
    keys,
    ledger as table,
    lesson_notes,
    note,
)
from ruin_theory.lessons._practice import layout
from ruin_theory.lessons._ui import icon

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/validation/f08_ruin_by_deadline.ipynb"
TITLE = "Ruin by a fixed deadline"
CAPTIONS = [
    "One shared history",
    "Count the crossings",
    "Estimate from 2,000 paths",
    "Check the estimates",
]


def panel():
    return ui.tags.aside(
        ui.div(
            ui.h2("A ten-year contract"),
            ui.p(
                "One claim per year on average. Each payment has an exponential distribution with mean €1,000."
            ),
            ui.p("Premium income is €1,250 per year. Only opening capital changes."),
            class_="setting",
        ),
        ui.div(
            ui.div(ui.output_text("stage"), class_="sr-only", aria_hidden="true"),
            ui.div(icon("target"), "Your turn", class_="kicker"),
            ui.panel_conditional(
                "output.stage === '0'",
                ui.input_radio_buttons(
                    "answer",
                    "Which capital gives a lower chance of ruin by year 10?",
                    {"low": "€3,000", "high": "€5,000", "equal": "Equal chances"},
                    selected=[],
                ),
                ui.input_action_button(
                    "check",
                    ui.span("Check and count", icon("next")),
                    class_="btn-primary",
                    disabled=True,
                ),
            ),
            ui.panel_conditional(
                "output.stage === '1'",
                ui.output_ui("feedback", aria_live="polite"),
                ui.h3("How many paths cross at each capital?"),
                ui.p(
                    "Count each path once, even if the reserve dips below zero several times.",
                    class_="hint",
                ),
                ui.input_action_button("expand", "Use 2,000 fresh paths", class_="btn-primary"),
            ),
            ui.panel_conditional(
                "output.stage === '2'",
                ui.h3("Read each fraction"),
                ui.p(
                    "The denominator counts histories. The numerator counts histories with at least one negative reserve.",
                    class_="hint",
                ),
                ui.p("Record both estimates before comparing them with the model.", class_="hint"),
                ui.input_action_button("reveal", "Reveal numerical answer", class_="btn-primary"),
            ),
            ui.panel_conditional(
                "output.stage === '3'",
                ui.h3("What happens if the deadline moves to year 15?"),
                ui.p("Could any path already counted by year 10 drop out?", class_="hint"),
                ui.input_action_button("explain", "Show reasoning", class_="btn-primary"),
                ui.output_ui("reason", aria_live="polite"),
            ),
            ui.panel_conditional(
                "output.stage === '2' || output.stage === '3'",
                ui.input_action_button("draw", "Draw again", icon=icon("reset"), class_="again"),
                ui.output_text("sample"),
            ),
            class_="practice",
        ),
        class_="panel controls sequence",
    )


app_ui = layout(
    "F08",
    TITLE,
    "What fraction of insurers have a negative reserve at least once in ten years?",
    STYLE,
    ui.tags.section(
        ui.div(
            ui.h2(ui.output_text("chart_title", inline=True)),
            ui.span(ui.output_text("progress_step", inline=True), class_="stage"),
            class_="plot-heading",
        ),
        ui.output_ui("legend"),
        ui.output_ui("chart"),
        ui.div(ui.output_ui("caption"), class_="caption", aria_live="polite"),
        class_="panel figure-panel",
    ),
    panel(),
)


def tickets(sample, u):
    hits = sample.events(u)[0]
    return ui.TagList(
        ui.div(f"Opening capital {cash(u)}", class_="tally-title"),
        ui.div(
            *(
                ui.span(
                    "× " if hit else "✓ ",
                    str(i),
                    class_="ticket failed" if hit else "ticket",
                    aria_label=f"Path {i}, " + ("ruin" if hit else "survival"),
                )
                for i, hit in enumerate(hits, 1)
            ),
            class_="tally",
        ),
    )


def bars(sample, u, show):
    count = int(sample.events(u)[0].sum())
    fraction = count / N
    ref = benchmark(u) if show else None
    return ui.div(
        ui.div(
            ui.strong(cash(u)),
            ui.span(f"{count:,} / {N:,}"),
            ui.tags.b(f"{fraction:.2%}"),
            class_="bench",
        ),
        ui.div(
            ui.div(class_="fill", style=f"width:{100 * fraction}%"),
            ui.div(class_="reference", style=f"left:calc({100 * ref}% - 2px)") if show else None,
            class_="meter",
            aria_hidden="true",
        ),
        ui.div(*(ui.span(f"{x}%") for x in range(0, 101, 25)), class_="ticks"),
        ui.p(
            f"Numerical probability {ref:.6f}  ·  Estimate minus model {100 * (fraction - ref):+.2f} percentage points",
            class_="numerical",
        )
        if show
        else None,
        class_="compare-bar",
    )


def server(input, output, session):
    step = reactive.value(0)
    prediction = reactive.value(None)
    seed = reactive.value(SEED)
    explained = reactive.value(False)

    @reactive.calc
    def records():
        return cohort(EXAMPLE, 20) if step.get() < 2 else cohort(seed.get(), N)

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(
            lesson_notes(
                "F08 · " + TITLE,
                ui.p(
                    "A homogeneous Poisson process has rate one per year. The independent exponential "
                    "amounts have mean one in thousands of euros and are independent of arrivals. "
                    "Premium arrives continuously at 1.25 units per year."
                ),
                ui.h3("1 · Choose the event"),
                ui.div("ψ(u, T) = P(τ(u) ≤ T)", class_="equation"),
                ui.p(
                    "Ruin occurs the first time the reserve is strictly negative. Include payments "
                    "at T = 10. An exact zero is safe. A later recovery leaves the crossing recorded."
                ),
                ui.h3("2 · Count once per history"),
                ui.p(
                    "For each claim history, test opening reserves of €3,000 and €5,000. Every balance "
                    "increases by €2,000, so a failure at €5,000 also occurs at €3,000. "
                    "Divide the number of failed histories at each capital by the number of histories."
                ),
                ui.p(
                    "The first 20 examples use F07’s teaching seed 129. The large sample uses a "
                    "separate stream starting at seed 108. Histories are independent across rows. "
                    "The two entries within a row use the same payments."
                ),
                ui.h3("3 · Check a finite deadline"),
                ui.p(
                    "The numerical answer uses the exponential-claims formula. Measuring time in premium "
                    "units gives arrival rate 0.8, premium rate one and deadline 12.5. "
                    "The package evaluates the integral numerically. Draw again changes the estimates."
                ),
                ui.p(
                    "Claude Lefèvre, handwritten course, pp. 1–3, 29–31. "
                    + READING
                    + "V.1, Proposition 1.3, equation (1.6), p. 118, and XV.1a, pp. 461–462."
                ),
            )
        )

    @reactive.effect
    def controls():
        ui.update_action_button("check", disabled=not input.answer())
        ui.update_action_button("explain", disabled=explained.get())

    @reactive.effect
    @reactive.event(input.check)
    def check():
        if step.get() == 0 and input.answer():
            prediction.set(input.answer())
            step.set(1)

    @reactive.effect
    @reactive.event(input.expand)
    def expand():
        if step.get() == 1:
            step.set(2)

    @reactive.effect
    @reactive.event(input.reveal)
    def reveal():
        if step.get() == 2:
            step.set(3)

    @reactive.effect
    @reactive.event(input.explain)
    def explain():
        explained.set(True)

    @reactive.effect
    @reactive.event(input.draw)
    def draw():
        if step.get() >= 2:
            seed.set(next_sample_seed(seed.get()))
            explained.set(False)
            step.set(2)

    @reactive.effect
    @reactive.event(input.reset)
    def reset():
        step.set(0)
        prediction.set(None)
        seed.set(SEED)
        explained.set(False)
        ui.update_radio_buttons("answer", selected=[])

    @render.text
    def progress_step():
        return f"Step {step.get() + 1} of 4"

    @render.text
    def stage():
        return str(step.get())

    @render.text
    def sample():
        return f"Seed {seed.get()}"

    @render.text
    def chart_title():
        return CAPTIONS[step.get()]

    @render.ui
    def feedback():
        ok = prediction.get() == "high"
        return ui.div(
            ui.strong("Correct. " if ok else "The answer is €5,000. "),
            "Adding €2,000 lifts every balance. A path that fails at the higher capital also fails at the lower one. A single €4,500 claim in the first half year, with no others, can defeat only the lower capital.",
            class_="verdict " + ("success" if ok else "retry"),
        )

    @render.ui
    def reason():
        if explained.get():
            return ui.div(
                "Both probabilities can increase. Extending the deadline keeps every earlier crossing and adds any first failures in the next five years.",
                class_="verdict success",
            )

    @render.ui
    def legend():
        if step.get() == 0:
            return keys(
                ("earned", "€3,000 opening"),
                ("expected", "€5,000 opening"),
                ("boundary", "Zero"),
                ("disc negative", "First crossing at €3,000"),
            )
        if step.get() == 1:
            return ui.p("× Ruin by year 10   ·   ✓ Survived through year 10", class_="legend")
        labels = [("earned", "Observed fraction")]
        if step.get() == 3:
            labels.append(("paid", "Numerical probability"))
        return keys(*labels)

    @render.ui
    def chart():
        s = records()
        if step.get() == 0:
            return drawings(trajectory, s.paths[0], extra=2)
        if step.get() == 1:
            return ui.TagList(*(tickets(s, u) for u in RESERVES))
        return ui.TagList(*(bars(s, u, step.get() == 3) for u in RESERVES))

    @render.ui
    def caption():
        if step.get() == 0:
            return note(
                "The same bills arrive on the same dates.",
                "The two balances stay €2,000 apart. One crossing is enough to count a path.",
            )
        s = records()
        a, b = [int(s.events(u)[0].sum()) for u in RESERVES]
        if step.get() == 1:
            return note(
                "20 teaching histories.",
                f"At €3,000 the count is {a} of 20. At €5,000 it is {b} of 20. Use a fresh sample for the estimates.",
            )
        return note(
            f"{a - b:,} histories change outcome.",
            "Both fractions use the same 2,000 ten-year histories. Only the opening capital differs.",
        )

    @render.text
    def table_title():
        return "Payments in the example" if step.get() == 0 else "Crossings by year 10"

    @render.ui
    def ledger():
        s = records()
        if step.get() == 0:
            p = s.paths[0]
            rows = [
                (i, f"{t:.3f}", cash(x))
                for i, (t, x) in enumerate(zip(p.claim_times, p.claim_sizes), 1)
            ]
            return table(
                ["Claim", "Year", "Payment"],
                rows,
                "The account continues hypothetically after the first crossing.",
            )
        headers = ["Capital", "Crossings", "Paths", "Fraction"]
        if step.get() == 3:
            headers.append("Numerical")
        rows = []
        for u in RESERVES:
            a = s.events(u)[0]
            row = [cash(u), f"{sum(a):,}", f"{len(a):,}", f"{a.mean():.2%}"]
            if step.get() == 3:
                row.append(f"{benchmark(u):.4%}")
            rows.append(row)
        return table(
            headers,
            rows,
            "The CSV keeps the two crossing indicators together for every history. A value of 1 records ruin.",
        )

    @render.download_button(filename=lambda: f"f08_step_{step.get() + 1}.csv")
    def ledger_csv():
        s = records()
        if step.get() == 0:
            yield "claim,year,payment_eur\n"
            p = s.paths[0]
            for i, (t, x) in enumerate(zip(p.claim_times, p.claim_sizes), 1):
                yield f"{i},{t},{x * 1000}\n"
        else:
            yield "seed,path,ruin_3000,ruin_5000\n"
            key = EXAMPLE if step.get() == 1 else seed.get()
            for i, (a, b) in enumerate(zip(*(s.events(u)[0] for u in RESERVES)), 1):
                yield f"{key},{i},{int(a)},{int(b)}\n"

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
