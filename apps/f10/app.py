"""F10. Inspect one fixed path without changing its premium or payments."""

from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._inspections import inspect_path
from ruin_theory.lessons._portfolio import EXAMPLE, replay
from ruin_theory.lessons._portfolio_plots import cash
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
from ruin_theory.lessons._review_plots import inspection_chart


NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/validation/f10_inspection_times.ipynb"
PATH = replay(1250)
MODES = {"annual": "Annual", "monthly": "Monthly", "continuous": "Continuous"}
OBS = {key: inspect_path(PATH, rate) for key, rate in zip(MODES, (1, 12, 0))}
SETTINGS = dict.fromkeys(MODES, ("Year to inspect", 0, 10, 1, 0))
QUESTIONS = {
    "annual": (
        "Every annual check is nonnegative. What can we conclude?",
        {
            "never": "No ruin",
            "dates": "Only the checks are clear",
            "equal": "No payments",
            "monthly": "All months are safe",
        },
        "dates",
        "The reserve can fall below zero and recover before the next inspection. Look between years 2 and 3.",
        "Add monthly checks",
    ),
    "monthly": (
        "How does the first monthly alert at 2.750 compare with the first deficit?",
        {"early": "Earlier", "same": "Simultaneous", "late": "Later", "never": "No alert"},
        "late",
        "Claim 3 already took the reserve below zero at year 2.726615. The first monthly alert follows about 0.0234 years later.",
        "Check each claim",
    ),
    "continuous": (
        "Which checks always find the first deficit in this model?",
        {
            "annual": "Annual",
            "monthly": "Monthly",
            "claims": "After every claim",
            "final": "At the deadline",
        },
        "claims",
        "Premium accrues continuously at a positive rate. Only a payment can start a deficit. This is the reduction in F05.",
        "Return to annual checks",
    ),
}
HINTS = {
    "annual": "Follow the blue line between the dots.",
    "monthly": "Zoom in on year 3.",
    "continuous": "Recall the slope between payments.",
}
app_ui = lesson_page(
    "F10",
    "A claim before the next inspection",
    "Can a change in observation frequency alone hide ruin?",
    STYLE,
    MODES,
    SETTINGS,
    QUESTIONS,
    linked=tuple(MODES),
    redraw=False,
)


def server(input, output, session):
    _, selected = practice(input, SETTINGS, QUESTIONS, HINTS, EXAMPLE, linked=tuple(MODES))

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(
            lesson_notes(
                "F10 · A claim before the next inspection",
                ui.p(
                    "Return to path 1 in F07. The same eight bills arrive on the same dates. Opening capital is €3,000. Premium continues to accrue at €1,250 per year. Every view follows the hypothetical account to year 10, even after ruin."
                ),
                ui.h3("1 · Inspect the same path"),
                ui.p(
                    "Annual checks use years 1 to 10. Monthly checks use equal steps of 1/12 year, including every annual date. A check on a payment date uses the balance after payment. Opening is shown on both grids."
                ),
                ui.div(
                    "R(t) = u + ct − S(t)",
                    ui.br(),
                    "Annual alert ⇒ Monthly alert ⇒ Ruin",
                    class_="equation",
                ),
                ui.p(
                    "A check gives an alert only for a strictly negative balance. A negative month is one observation. Several negative months may belong to a single deficit."
                ),
                ui.h3("2 · Find the first deficit"),
                ui.p(
                    "Continuous monitoring needs only opening and post-payment balances for this model, as in F05. The reserve rises between claims. The graph also includes the common deadline. No line between sampled values can reconstruct an unseen jump."
                ),
                ui.h3("3 · Keep the contract fixed"),
                ui.p(
                    "The blue curve is the underlying account. Changing the schedule changes which values we retain. Paying the premium in a lump at each inspection would change the account itself."
                ),
                ui.p(
                    "Claude Lefèvre, handwritten course, pp. 1–3 and pp. 32–33, especially the observation remark on p. 33. The discrete example on p. 32 counts zero as ruin. We retain F01’s strict convention. "
                    + READING
                    + "XVI.1, pp. 487–488 compares discrete models."
                ),
            )
        )

    @render.text
    def current():
        return f"Year {selected()}" if selected() else "All ten years"

    @render.text
    def chart_title():
        return {
            "annual": "Year-end balances",
            "monthly": "Month-end balances",
            "continuous": "Claim-time balances",
        }[input.mode()]

    @render.ui
    def meaning():
        return ui.p(
            "Set 0 for all years. Year 3 contains the first deficit. Year 4 contains a shorter one. The table always covers ten years."
        )

    @render.ui
    def legend():
        return keys(
            ("earned", "Underlying reserve"),
            ("disc safe", "Nonnegative"),
            ("disc negative", "Negative"),
        )

    @render.ui
    def chart():
        return drawings(inspection_chart, PATH, OBS[input.mode()], selected())

    @render.ui
    def caption():
        obs = OBS[input.mode()]
        if not selected():
            first = (
                "No annual alert."
                if obs.first is None
                else f"First negative observation at year {obs.first:.3f}."
            )
            return note(
                first,
                f"The lowest observed balance is {cash(obs.minimum)}. Zoom in on years 3 and 4 to see what the schedule records.",
            )
        year = selected()
        mask = (obs.dates > year - 1) & (obs.dates <= year)
        count = sum(obs.balances[mask] < 0)
        noun = "observation" if count == 1 else "observations"
        detail = {
            3: "Claim 3 leaves −€266.35. By the end of year 3 the account has recovered to €75.38.",
            4: "Claim 4 leaves −€14.95. Premium income restores the balance before the next monthly check.",
        }.get(
            year,
            "Count checks after the left endpoint through the right endpoint. Every view uses the same path.",
        )
        return note(
            f"Year {year} · {count} negative {noun}.",
            detail,
        )

    @render.text
    def table_title():
        return "Ten years, three schedules"

    @render.ui
    def ledger():
        return table(
            ["Schedule", "First negative (yr)", "Minimum", "Negative values", "Year 10"],
            [
                (
                    MODES[key],
                    "None" if o.first is None else f"{o.first:.6f}",
                    cash(o.minimum),
                    int(sum(o.balances < 0)),
                    cash(o.balances[-1]),
                )
                for key, o in OBS.items()
            ],
            "Continuous uses all eight post-claim balances plus opening and maturity. Negative values count recorded dates, not separate failures. Download all observations for the three schedules.",
            list(MODES).index(input.mode()),
        )

    @render.download_button(filename="f10_inspections.csv")
    def ledger_csv():
        yield "seed,schedule,year,reserve_eur,negative\n"
        for key, o in OBS.items():
            for t, r in zip(o.dates, o.balances):
                yield f"{EXAMPLE},{key},{t},{1000 * r},{int(r < 0)}\n"

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
