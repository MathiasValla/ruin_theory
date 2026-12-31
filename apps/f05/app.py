"""The embedded loss walk. Launch with python -m ruin_theory.lessons F05."""

from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._history import CLAIMS, DEFAULT, STEP, euros, reserve_path
from ruin_theory.lessons._practice import lesson_page, practice
from ruin_theory.lessons._ui import icon
from ruin_theory.lessons._walk import INITIAL_SEED, draw_path, embed

from paired_chart import CAPITAL_LIMIT, money, paired_chart

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[1] / "notebooks" / "validation" / "f05_embedded_loss_walk.ipynb"
MODES = {"step": "One step", "capital": "Capital", "sim": "Simulation"}
SETTINGS = {
    "step": ("Inspect claim", 1, len(CLAIMS), 1, 2),
    "capital": ("Opening capital (€)", 0, CAPITAL_LIMIT, STEP, DEFAULT),
    "sim": ("Opening capital (€)", 0, CAPITAL_LIMIT, STEP, DEFAULT),
}
QUESTIONS = {
    "step": (
        "From claim 2 to claim 3, how much does the walk change?",
        {"pay": "+€500", "drop": "−€1,500", "rise": "+€1,500", "wait": "−€2,000"},
        "drop",
        "Two years of premiums bring in €2,000. The €500 payment raises loss at that instant, "
        "but the change since the previous payment is €500 − €2,000 = −€1,500.",
        "Test the capital threshold",
    ),
    "capital": (
        "What is the smallest opening capital that covers all three payments?",
        {"last": "€1,500", "first": "€2,000", "peak": "€3,000", "more": "€3,250"},
        "peak",
        "The highest net loss is €3,000 at claim 2. That much capital leaves exactly zero. "
        "Any smaller amount gives a negative reserve at or before claim 2.",
        "Try a simulated path",
    ),
    "sim": (
        "Which change could cause ruin between two claim payments?",
        {
            "sizes": "Larger claims",
            "rate": "More claims",
            "market": "Market losses",
            "wait": "Longer waits",
        },
        "market",
        "Investment losses can lower the balance between claims. Changing the count, "
        "sizes or waiting times alone still leaves the reserve rising between payments.",
        "Return to the three claims",
    ),
}
HINTS = {
    "step": "Compare the two post-payment losses.",
    "capital": "Can the walk touch the dashed line?",
    "sim": "What could make the reserve fall on a quiet day?",
}


def notes():
    return ui.modal(
        ui.p(
            "The insurer earns €1,000 per year continuously. Start with F01’s three "
            "payments. We now plot the total paid minus the premiums earned, both in euros."
        ),
        ui.h3("1 · Read the same loss on two clocks"),
        ui.p(
            "The upper line falls between payments and jumps up when a claim is paid. "
            "The lower dots keep only the opening loss and the loss just after each payment. "
            "The dotted links show the order of the dots. Point to a dot or press Tab to match it."
        ),
        ui.p(
            "Let Wᵢ be the time in years since the previous payment, measured from opening "
            "for the first claim. Each step Zᵢ subtracts the premium earned during that wait "
            "from the payment Xᵢ. Start the walk at Y₀ = 0."
        ),
        ui.div("Zᵢ = Xᵢ − cWᵢ", ui.br(), "Yᵢ = Yᵢ₋₁ + Zᵢ", class_="equation"),
        ui.h3("2 · Compare loss with opening capital"),
        ui.p(
            "If claim i arrives at time Tᵢ, the reserve after payment is u − Yᵢ. "
            "A loss equal to the opening capital u leaves zero. Ruin requires a strict crossing."
        ),
        ui.div("R(Tᵢ) < 0  ⇔  Yᵢ > u", class_="equation"),
        ui.p(
            "With nonnegative premium income and no other withdrawals, the reserve cannot "
            "fall between claims. Checking the opening and every payment through year 5 "
            "therefore gives the exact minimum. All activity after ruin is hypothetical."
        ),
        ui.h3("3 · Repeat on a new history"),
        ui.p(
            "The simulation uses Poisson arrivals at one per year on average. Each payment "
            "independently costs €500 or €1,500 with equal chances, independently of arrivals. "
            "The successive steps in the underlying sequence are then independent and identically "
            "distributed. Only the steps up to year 5 are shown."
        ),
        ui.p(
            "Change capital to keep the same payments. Draw again advances the seed. "
            "Comparisons use unrounded values. Each graph describes one history."
        ),
        ui.h3("Reading"),
        ui.p(
            "Claude Lefèvre, handwritten ruin theory course, pp. 2–3. S. Asmussen and "
            "H. Albrecher, Ruin Probabilities, 2nd edition (2010), III.3, p. 48, and "
            "IV.1, pp. 71–73. The book sets the premium rate to one."
        ),
        title="F05 · The embedded loss walk",
        easy_close=True,
        footer=ui.modal_button("Back to the experiment", class_="btn-primary"),
    )


app_ui = lesson_page(
    "F05",
    "The embedded loss walk",
    "Can we detect ruin by checking the reserve only when a claim is paid?",
    HERE / "walk.css",
    MODES,
    SETTINGS,
    QUESTIONS,
)


def records(walk):
    p = walk.path
    for i, t in enumerate(p.claim_times):
        yield (
            i + 1,
            t,
            walk.waits[i],
            p.claim_sizes[i],
            walk.earned[i],
            walk.increments[i],
            walk.levels[i + 1],
            p.initial_capital - walk.levels[i + 1],
        )


def server(input, output, session):
    seed, selected = practice(input, SETTINGS, QUESTIONS, HINTS, INITIAL_SEED)

    @reactive.calc
    def walk():
        if input.mode() == "sim":
            return embed(draw_path(seed.get(), input.sim()))
        return embed(reserve_path(DEFAULT if input.mode() == "step" else input.capital()))

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(notes())

    @render.text
    def current():
        return f"{selected()} of {len(CLAIMS)}" if input.mode() == "step" else euros(selected())

    @render.text
    def chart_title():
        return "Net loss (€)"

    @render.ui
    def meaning():
        w = walk()
        if input.mode() == "step":
            i = input.step() - 1
            years = "one year" if w.waits[i] == 1 else "two years"
            return ui.p(
                "Net loss is the total paid minus premiums earned. "
                f"Over {years}, the insurer earns {money(w.earned[i])}. "
                f"The step is {money(w.path.claim_sizes[i])} − {money(w.earned[i])} = ",
                ui.strong(money(w.increments[i])),
                ".",
            )
        if input.mode() == "capital":
            return ui.p(
                "Only the dashed line moves. Try ",
                ui.strong("€2,750"),
                " and then €3,000 on the same history.",
            )
        n = len(w.waits)
        return ui.p(
            ui.strong(f"{n} claim" + ("" if n == 1 else "s")),
            " in five years. Move the line or draw a new history.",
        )

    @render.ui
    def legend():
        w = walk()
        labels = [
            ("earned", "Loss over time"),
            ("walk-point", "After payment"),
            ("boundary", f"Capital {euros(w.path.initial_capital)}"),
        ]
        if input.mode() == "step":
            labels.append(("focus-point", f"Claim {input.step()}"))
        elif w.first is not None:
            labels.append(("focus-point", "First crossing"))
        return ui.div(
            *(ui.span(ui.tags.i(class_="key " + key), label) for key, label in labels),
            class_="legend",
        )

    @render.ui
    def chart():
        active = input.step() if input.mode() == "step" else None
        return ui.TagList(
            *(ui.HTML(paired_chart(walk(), active, compact=s)) for s in (False, True))
        )

    @render.ui
    def caption():
        w = walk()
        u = w.path.initial_capital
        if input.mode() == "step":
            i = input.step()
            note = [
                "The first loss equals capital. The reserve reaches zero and the claim is covered.",
                "This is the first loss above €2,000. The reserve falls to −€1,000.",
                "Two years of premiums outweigh the €500 payment.",
            ][i - 1]
            message = ui.div(
                ui.strong(f"Claim {i} · Year {w.path.claim_times[i - 1]:g}. "),
                f"Net loss moves from {money(w.levels[i - 1])} to {money(w.levels[i])}. {note}",
            )
        elif w.first is not None:
            when = w.ruin_time
            date = f"in year {when:g}" if input.mode() == "capital" else f"at time {when:.3f} years"
            message = ui.div(
                ui.strong(f"First crossing at claim {w.first} {date}. "),
                f"Net loss is {money(w.levels[w.first])}. "
                f"The reserve is {money(u - w.levels[w.first])}. "
                f"The highest net loss is {money(w.peak)} at claim {int(w.levels.argmax())}.",
            )
        else:
            note = (
                "No payments arrive. The highest net loss occurs at opening."
                if not len(w.waits)
                else "The loss may touch capital. Ruin requires a strict crossing."
            )
            message = ui.div(
                ui.strong("No ruin through year 5. "),
                f"The highest net loss is {money(w.peak)}. "
                f"The lowest reserve is {money(u - w.peak)}. {note}",
            )
        return ui.TagList(icon("info"), message)

    @render.text
    def table_title():
        return "Claim ledger"

    @render.ui
    def ledger():
        w = walk()
        if not len(w.waits):
            return ui.p(
                "The walk stays at its opening value of €0. There are no claim rows.",
                class_="empty",
            )
        active = input.step() if input.mode() == "step" else None
        headers = [
            "Claim",
            "Year",
            "Wait (yr)",
            "Payment",
            "Premium",
            "Step",
            "Net loss",
            "Reserve",
        ]
        rows = []
        first = w.first
        for i, t, gap, *amounts in records(w):
            fmt = ".3f" if input.mode() == "sim" else "g"
            cells = [format(t, fmt), format(gap, fmt), *map(money, amounts)]
            style = (
                "current" if i == active else "crossing" if active is None and i == first else ""
            )
            rows.append(
                ui.tags.tr(
                    ui.tags.th(i, scope="row", data_label="Claim"),
                    *(ui.tags.td(value, data_label=h) for value, h in zip(cells, headers[1:])),
                    class_=style,
                )
            )
        foot = (
            "Each step equals the payment less the premium earned since the preceding claim. "
            "The premium rate is €1,000 per year. "
        )
        if input.mode() == "sim":
            foot += "Figures are rounded for display. The CSV keeps full precision. "
        if first is not None:
            foot += "The history continues hypothetically after ruin."
        return ui.TagList(
            ui.tags.table(
                ui.tags.thead(ui.tags.tr(*(ui.tags.th(h, scope="col") for h in headers))),
                ui.tags.tbody(*rows),
            ),
            ui.p(foot, class_="foot"),
        )

    @render.download_button(filename=lambda: f"f05_{input.mode()}.csv")
    def ledger_csv():
        w = walk()
        key = seed.get() if input.mode() == "sim" else ""
        yield (
            "claim,year,wait_years,payment_eur,premium_eur,step_eur,net_loss_eur,"
            "reserve_eur,capital_eur,seed,first_crossing\n"
        )
        first = w.first
        for row in records(w):
            yield (
                ",".join(map(str, (*row, w.path.initial_capital, key, int(row[0] == first)))) + "\n"
            )

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
