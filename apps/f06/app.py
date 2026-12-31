"""F06. Premium loading on a fixed sequence of payments."""

from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._history import euros
from ruin_theory.lessons._portfolio import EXAMPLE, YEARS, margins, portfolio, replay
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
from ruin_theory.lessons._practice import lesson_page, practice
from ruin_theory.lessons._walk import embed

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/validation/f06_premium_loading.ipynb"
TITLE = "Profitability and premium loading"
MODES = {"premium": "Reserve", "steps": "Claim steps"}
SETTINGS = dict.fromkeys(MODES, ("Yearly premium", 750, 1500, 50, 1250))
QUESTIONS = {
    "premium": (
        "Which premium gives a 25% loading on €1,000 of expected annual claims?",
        {"a": "€750", "b": "€1,000", "c": "€1,250", "d": "€1,500"},
        "c",
        "A 25% loading adds €250 to the €1,000 annual cost. The opening capital does not enter the calculation.",
        "Look at the claim steps",
    ),
    "steps": (
        "At break-even, what is the chance of eventual ruin in this model?",
        {"zero": "0%", "half": "50%", "all": "100%", "depends": "Varies with u"},
        "all",
        "The zero-mean loss walk fluctuates arbitrarily far in both directions. It eventually exceeds every finite opening capital. Ten years alone cannot establish this.",
        "Return to the reserve",
    ),
}
HINTS = {
    "premium": "Start with the expected annual cost.",
    "steps": "Read the break-even argument in Lesson Notes.",
}
app_ui = lesson_page(
    "F06",
    TITLE,
    "Why can an insurer with a positive average margin still face ruin?",
    STYLE,
    MODES,
    SETTINGS,
    QUESTIONS,
    linked=tuple(MODES),
)


def server(input, output, session):
    seed, selected = practice(input, SETTINGS, QUESTIONS, HINTS, EXAMPLE, linked=tuple(MODES))

    @reactive.calc
    def results():
        path = replay(selected(), seed.get())
        return embed(path), margins(portfolio(selected()))

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(
            lesson_notes(
                "F06 · " + TITLE,
                ui.p(
                    "The insurer starts with €3,000. Claims arrive at a Poisson rate of one per year. "
                    "Independent exponential payments average €1,000 and are independent of arrivals. "
                    "Premium arrives continuously. The ten-year history continues hypothetically after ruin."
                ),
                ui.h3("1 · Set the premium"),
                ui.p(
                    "The expected annual cost is the claim rate λ times the mean payment μ. "
                    "The annual margin is c − λμ. Divide by the expected cost to obtain the relative loading θ."
                ),
                ui.div("θ = c / (λμ) − 1", ui.br(), "E[R(t)] = u + (c − λμ)t", class_="equation"),
                ui.p(
                    "Both graphs use thousands of euros. The dashed green line is the model mean. "
                    "Moving the premium keeps all dates and claims fixed. Draw again changes the history."
                ),
                ui.h3("2 · Reverse the sign"),
                ui.p(
                    "In F05 a step of net loss is a payment less the premium earned during the wait. "
                    "The mean wait is 1/λ. A positive reserve margin gives a negative mean loss step."
                ),
                ui.div("E[Z] = μ − c/λ", class_="equation"),
                ui.p(
                    "The green line gives the mean at each fixed claim number in the unrestricted walk. "
                    "It does not condition on the number of payments observed in ten years."
                ),
                ui.h3("3 · Look beyond this record"),
                ui.p(
                    "With negative margin, the law of large numbers sends loss to infinity. "
                    "At break-even the nonconstant zero-mean walk oscillates without bound. "
                    "In both cases eventual ruin is certain for finite capital. With positive margin "
                    "the walk tends downwards, yet an early large loss can still cross the threshold. "
                    "In this model eventual ruin then has probability strictly between zero and one."
                ),
                ui.p(
                    "Claude Lefèvre, handwritten course, pp. 2–3. "
                    + READING
                    + "I.1, pp. 3–4, and IV.1, Proposition 1.2, p. 73."
                ),
            )
        )

    @render.text
    def current():
        return euros(selected())

    @render.text
    def chart_title():
        return "Reserve over time" if input.mode() == "premium" else "Post-claim loss"

    @render.ui
    def meaning():
        drift, loading, step = results()[1]
        return ui.p(
            "Expected cost €1,000 a year. Loading ",
            ui.strong(f"{loading:.0%}"),
            ". ",
            "Annual margin " if input.mode() == "premium" else "Mean loss per claim ",
            ui.strong(cash(drift if input.mode() == "premium" else step)),
            ".",
        )

    @render.ui
    def legend():
        reserve = input.mode() == "premium"
        items = [
            ("earned", "Observed reserve" if reserve else "Loss walk"),
            ("expected", "Model mean"),
            ("boundary", "Zero" if reserve else "Capital €3,000"),
        ]
        if results()[0].first is not None:
            items.append(("disc negative", "First crossing"))
        return keys(*items)

    @render.ui
    def chart():
        w, (drift, _, step) = results()
        if input.mode() == "premium":
            return drawings(trajectory, w.path, mean=(3, 3 + YEARS * drift))
        return drawings(trajectory, w.path, mean=(0, len(w.waits) * step), walk=w)

    @render.ui
    def caption():
        w, (drift, _, step) = results()
        if input.mode() == "steps":
            relation = "falls" if step < 0 else "rises" if step > 0 else "stays flat"
            return note(
                f"The mean loss line {relation}.",
                f"The largest loss on this record is {cash(w.peak)}. "
                + (
                    "It exceeds opening capital." if w.first else "It stays within opening capital."
                ),
            )
        sign = (
            "Positive margin." if drift > 0 else "Negative margin." if drift < 0 else "Break-even."
        )
        status = (
            f"Claim {w.first} takes the reserve below zero at time {w.ruin_time:.3f} years."
            if w.first
            else "The reserve stays nonnegative through year 10."
        )
        return note(
            sign, f"The expected reserve at year 10 is {cash(3 + YEARS * drift)}. " + status
        )

    @render.text
    def table_title():
        return "Same payments, new premium"

    @render.ui
    def ledger():
        w = results()[0]
        if not len(w.waits):
            return ui.p(
                "No claims in this record. The insurer only earns premiums.", class_="empty"
            )
        rows = [
            (
                i + 1,
                f"{t:.3f}",
                cash(w.path.claim_sizes[i]),
                cash(w.earned[i]),
                cash(w.increments[i]),
                cash(3 - w.levels[i + 1]),
            )
            for i, t in enumerate(w.path.claim_times)
        ]
        return table(
            ["Claim", "Year", "Paid", "Earned", "Loss step", "Reserve"],
            rows,
            "Earned means premium since the last payment. Figures are rounded. The account continues hypothetically after a crossing.",
            w.first - 1 if w.first else None,
        )

    @render.download_button(filename="f06_premium.csv")
    def ledger_csv():
        w, (drift, loading, step) = results()
        yield "seed,premium_eur_year,loading,margin_eur_year,claim,year,paid_eur,earned_eur,step_eur,net_loss_eur,reserve_eur\n"
        for i, t in enumerate(w.path.claim_times):
            values = (
                w.path.claim_sizes[i],
                w.earned[i],
                w.increments[i],
                w.levels[i + 1],
                3 - w.levels[i + 1],
            )
            yield (
                ",".join(
                    map(
                        str,
                        (
                            seed.get(),
                            selected(),
                            loading,
                            1000 * drift,
                            i + 1,
                            t,
                            *(v * 1000 for v in values),
                        ),
                    )
                )
                + "\n"
            )

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
