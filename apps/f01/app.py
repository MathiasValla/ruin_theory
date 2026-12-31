"""Run from the checkout with shiny run apps/f01/app.py."""

from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._ui import icon, lesson_header

from diagram import diagram
from reserve import CLAIMS, DEFAULT, MAXIMUM, RATE, STEP, euros, explain, reserve_path

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[1] / "notebooks" / "validation" / "f01_reserve_path.ipynb"
ANSWERS = {str(year): f"Year {year}" for year, _ in CLAIMS} | {"none": "No ruin"}


def lesson_notes():
    return ui.modal(
        ui.p(
            "Find the first claim that takes the insurer below zero. Start with €2,000, "
            "then try €3,000 on the same history."
        ),
        ui.h3("How to read the graph"),
        ui.p(
            "The reserve rises continuously as premiums arrive. An open circle marks the "
            "balance just before a payment. The filled circle below it marks the new balance."
        ),
        ui.div("R(t) = u + ct − S(t)", class_="equation"),
        ui.p(
            "Here u is the opening reserve, c is €1,000 per year and S(t) is the sum of "
            "claims paid up to and including time t. The graph follows one fixed history."
        ),
        ui.h3("First passage"),
        ui.p(
            "Ruin occurs at the first time R(t) < 0. Between payments the balance rises, "
            "so it suffices to check immediately after each payment. We continue the "
            "calculation after ruin to see what the closing balance would have been."
        ),
        ui.h3("Reading"),
        ui.p(
            "Claude Lefèvre, handwritten ruin theory course, pp. 1–2. "
            "S. Asmussen and H. Albrecher, Ruin Probabilities, 2nd edition (2010), "
            "Chapter I, §1, equations (1.1) and (1.5). The claim history is synthetic."
        ),
        title="F01 · The reserve path",
        easy_close=True,
        footer=ui.modal_button("Back to the path", class_="btn-primary"),
    )


def plot_panel():
    return ui.tags.section(
        ui.div(
            ui.h2("Reserve over time"),
            ui.input_radio_buttons(
                "mode", "Path display", {"all": "All claims", "step": "Step by step"}, inline=True
            ),
            class_="plot-heading",
        ),
        ui.div(
            ui.span(ui.tags.i(class_="key earned"), "Premium income"),
            ui.span(ui.tags.i(class_="key paid"), "Claim payment"),
            ui.span(ui.tags.i(class_="key boundary"), "Zero reserve"),
            class_="legend",
        ),
        ui.output_ui("chart"),
        ui.div(ui.output_ui("caption"), class_="caption", aria_live="polite"),
        class_="panel figure-panel",
    )


def controls():
    return ui.tags.aside(
        ui.div(
            ui.div(
                ui.h2("Initial capital"),
                ui.output_text("current", inline=True),
                class_="control-top",
            ),
            ui.div(
                ui.input_action_button("less", icon("minus"), aria_label="Decrease by €250"),
                ui.input_slider(
                    "capital",
                    "Initial capital in euros",
                    0,
                    MAXIMUM,
                    DEFAULT,
                    step=STEP,
                    pre="€",
                    sep=",",
                    width="100%",
                ),
                ui.input_action_button("more", icon("plus"), aria_label="Increase by €250"),
                class_="adjust",
            ),
            ui.p("Change the opening balance. The claim dates and amounts stay fixed."),
            class_="setting",
        ),
        ui.div(
            ui.panel_conditional(
                "input.mode === 'step'",
                ui.div(
                    ui.output_ui("instruction", aria_live="polite"),
                    ui.div(
                        ui.input_action_button(
                            "previous", icon("back"), aria_label="Previous step"
                        ),
                        ui.input_action_button("advance", "Reveal claim", icon=icon("next")),
                        class_="step-actions",
                    ),
                    class_="walkthrough",
                ),
            ),
            ui.panel_conditional(
                "input.mode === 'all' || output.ready === 'yes'",
                ui.div(icon("target"), "Your turn", class_="kicker"),
                ui.input_radio_buttons(
                    "answer", "When does ruin first occur?", ANSWERS, selected=[]
                ),
                ui.input_action_button(
                    "check",
                    ui.span("Check answer", icon("next")),
                    class_="btn-primary",
                    disabled=True,
                ),
                ui.output_ui("feedback", aria_live="polite"),
                ui.panel_conditional(
                    "output.graded === 'yes'",
                    ui.input_action_button("compare", "Try €3,000"),
                ),
                class_="question",
            ),
            ui.div(
                ui.output_text("ready"),
                ui.output_text("graded"),
                ui.output_text("has_rows"),
                class_="sr-only",
                aria_hidden="true",
            ),
            class_="practice",
        ),
        class_="panel controls",
    )


app_ui = ui.page_fluid(
    lesson_header("F01"),
    ui.tags.main(
        ui.div(
            ui.div(
                ui.div(ui.span("F01"), "Foundations", class_="eyebrow"),
                ui.h1("The reserve path"),
                ui.p(
                    "An insurer earns €1,000 per year in premiums. Each claim reduces "
                    "its reserve immediately."
                ),
            ),
            ui.input_action_button("reset", "Reset lesson", icon=icon("reset")),
            class_="intro",
        ),
        ui.div(plot_panel(), controls(), class_="workspace"),
        ui.tags.section(
            ui.div(
                ui.h2(icon("ledger"), "Claim ledger"),
                ui.panel_conditional(
                    "output.has_rows === 'yes'",
                    ui.download_button("ledger_csv", "Download CSV", icon=icon("download")),
                ),
                class_="ledger-title",
            ),
            ui.output_ui("ledger"),
            class_="panel ledger",
        ),
        class_="wrap",
    ),
    title="F01 · The reserve path | Ruin 101",
    lang="en",
)


def server(input, output, session):
    step = reactive.value(0)
    submitted = reactive.value(None)

    @reactive.calc
    def path():
        return reserve_path(int(input.capital()))

    @reactive.calc
    def count():
        return len(CLAIMS) if input.mode() == "all" else step.get()

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(lesson_notes())

    @reactive.effect
    @reactive.event(input.less)
    def decrease():
        ui.update_slider("capital", value=max(0, input.capital() - STEP))

    @reactive.effect
    @reactive.event(input.more)
    def increase():
        ui.update_slider("capital", value=min(MAXIMUM, input.capital() + STEP))

    @reactive.effect
    @reactive.event(input.reset)
    def reset():
        ui.update_slider("capital", value=DEFAULT)
        ui.update_radio_buttons("mode", selected="all")

    @reactive.effect
    @reactive.event(input.mode, input.reset, ignore_init=True)
    def start():
        step.set(0)

    @reactive.effect
    @reactive.event(input.previous)
    def back():
        step.set(max(0, step.get() - 1))

    @reactive.effect
    @reactive.event(input.advance)
    def forward():
        step.set(min(len(CLAIMS), step.get() + 1))

    @reactive.effect
    @reactive.event(
        input.capital, input.mode, input.reset, step.get, ignore_init=True, ignore_none=False
    )
    def clear_answer():
        submitted.set(None)
        ui.update_radio_buttons("answer", choices=ANSWERS, selected=[])

    @reactive.effect
    def buttons():
        ui.update_action_button("less", disabled=input.capital() == 0)
        ui.update_action_button("more", disabled=input.capital() == MAXIMUM)
        ui.update_action_button("previous", disabled=step.get() == 0)
        ui.update_action_button("advance", disabled=step.get() == len(CLAIMS))
        ui.update_action_button(
            "check",
            disabled=(
                not input.answer() or count() < len(CLAIMS) or submitted.get() == input.answer()
            ),
        )

    @reactive.effect
    @reactive.event(input.check)
    def check_answer():
        if input.answer() in ANSWERS and count() == len(CLAIMS):
            submitted.set(input.answer())

    @render.text
    def graded():
        return "yes" if submitted.get() else "no"

    @reactive.effect
    def compare_label():
        target = DEFAULT if input.capital() == 3000 else 3000
        ui.update_action_button("compare", label=f"Try {euros(target)} on this path")

    @reactive.effect
    @reactive.event(input.compare)
    def compare():
        ui.update_slider("capital", value=DEFAULT if input.capital() == 3000 else 3000)

    @render.text
    def current():
        return euros(input.capital())

    @render.text
    def ready():
        return "yes" if count() == len(CLAIMS) else "no"

    @render.ui
    def chart():
        return ui.TagList(
            *(
                ui.HTML(diagram(path(), count(), submitted.get() is not None, compact=small))
                for small in (False, True)
            )
        )

    @render.ui
    def caption():
        if submitted.get():
            closing = euros(path().terminal_reserve)
            ending = (
                "Later premiums cannot undo the first crossing."
                if path().ruined
                else "Every payment left a nonnegative balance."
            )
            return ui.TagList(
                icon("info"), ui.div(ui.strong(f"Year 5 ends at {closing}. "), ending)
            )
        return ui.TagList(
            icon("info"),
            ui.div(
                ui.strong("Ruin occurs when the reserve first falls below zero. "),
                "A balance of €0 is still solvent.",
            ),
        )

    @render.ui
    def instruction():
        n = step.get()
        if n == len(CLAIMS):
            return ui.p(f"After the last claim the reserve is {euros(path().reserves[-2])}.")
        year, size = CLAIMS[n]
        before = path().reserves[2 * n + 1]
        return ui.TagList(
            ui.div(f"Claim {n + 1} of {len(CLAIMS)}", class_="kicker"),
            ui.h3(f"Year {year} · {euros(size)}"),
            ui.p(
                f"Just before this payment the reserve is {euros(before)}. "
                "What will be left immediately afterwards?"
            ),
        )

    @render.ui
    def feedback():
        answer = submitted.get()
        if not answer:
            return ui.p("Check your answer to reveal year 5.", class_="hint")
        correct, reason = explain(path(), answer)
        return ui.TagList(
            ui.p("You chose ", ui.strong(ANSWERS[answer]), ".", class_="picked"),
            ui.div(
                ui.strong("Correct. " if correct else "Look again. "),
                reason,
                class_="result " + ("success" if correct else "retry"),
            ),
        )

    def rows():
        for j, (year, amount) in enumerate(CLAIMS[: count()]):
            before, after = path().reserves[2 * j + 1 : 2 * j + 3]
            yield year, int(before), amount, int(after)

    @render.text
    def has_rows():
        return "yes" if count() else "no"

    @render.ui
    def ledger():
        if not count():
            return ui.p("Reveal the first claim to start the ledger.", class_="empty")
        return ui.tags.table(
            ui.tags.thead(
                ui.tags.tr(
                    *(
                        ui.tags.th(title, scope="col")
                        for title in ("Year", "Before claim", "Payment", "After claim")
                    )
                )
            ),
            ui.tags.tbody(
                *(
                    ui.tags.tr(
                        ui.tags.th(str(year), scope="row"),
                        ui.tags.td(euros(before)),
                        ui.tags.td(euros(-amount), class_="payment"),
                        ui.tags.td(euros(after), class_="closing"),
                    )
                    for year, before, amount, after in rows()
                )
            ),
        )

    @render.download_button(filename="f01_claim_ledger.csv")
    def ledger_csv():
        yield "initial_capital_eur,premium_eur_per_year,year,before_eur,payment_eur,after_eur\n"
        for year, before, amount, after in rows():
            yield f"{path().initial_capital},{RATE},{year},{before},{amount},{after}\n"

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
