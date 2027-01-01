"""Fixed assessment accounts, independent of the exploratory sliders."""

import math
from shiny import ui, reactive, render

CASES = {
    "B03": (
        "Certify the first acceptable reserve",
        "In a separate two-term benchmark risk is 0.6 exp(−0.1u) + 0.2 exp(−0.5u). Find the smallest integer capital where dropping the "
        "fast term gives relative error strictly below 1%.",
        9,
        "Divide the omitted term by the full probability.",
        "With w = exp(−0.4u)/3 the error is w/(1+w). Solve u > log(33)/0.4.",
        "At 8 the error exceeds 1%, at 9 it is smaller. A limiting equivalent alone cannot certify this threshold.",
    ),
    "B04": (
        "Disprove a variance rule",
        "A pays 0 or 2 equally. D pays 0.8 or 10.8 with weights 0.98 and 0.02. At what retention between 1 and 2 do their expected "
        "excesses coincide?",
        1.6333333333333335,
        "Write the linear stop-loss prices on this interval.",
        "Solve (2−x)/2 = 0.02(10.8−x), giving x = 0.784/0.48.",
        "Both means equal one. At 1, A costs 0.5 versus 0.196. At 2, D alone pays. The crossing precludes either convex order despite D "
        "having greater variance.",
    ),
    "B05": (
        "Recover paired uncertainty",
        "In 1,000 matched paths, 90 fail only for A and 50 only for B. Find the sample standard error of the risk difference in "
        "percentage points.",
        1.1770239527662067,
        "Use D = indicator A minus indicator B. Count discordances for its second moment.",
        "The sample averages of D and D² are 0.04 and 0.14. Multiply √((0.14−0.04²)/999) by 100.",
        "Sampling error measures uncertainty at the chosen deadline. Repeating the simulation cannot recover failures beyond it. "
        "Independent intervals discard the paired covariance.",
    ),
}


def assessment(code):
    title, question, _, hint, _, _ = CASES[code]
    return ui.tags.section(
        ui.h2("Assessed case · " + title),
        ui.p("Use the separate inputs below. Give your derivation and state one limitation."),
        ui.p(question),
        ui.input_text("calculation", "Answer to three decimals", width="100%"),
        ui.input_action_button("grade_case", "Check calculation", class_="btn-primary"),
        ui.input_action_button("solve_case", "Show derivation"),
        ui.output_ui("case_feedback", aria_live="polite"),
        ui.tags.details(ui.tags.summary("Hint"), ui.p(hint)),
        class_="panel practice",
        style="padding:22px;margin-top:18px",
    )


def bind_case(code, input, output):
    _, _, answer, hint, steps, reason = CASES[code]
    status = reactive.value(None)

    @reactive.effect
    @reactive.event(input.calculation, input.reset)
    def clear_case():
        status.set(None)

    @reactive.effect
    @reactive.event(input.reset)
    def reset_case():
        ui.update_text("calculation", value="")

    @reactive.effect
    @reactive.event(input.grade_case)
    def evaluate_case():
        try:
            v = float(input.calculation().strip().replace(",", "."))
        except ValueError:
            v = math.nan
        status.set("Correct" if math.isfinite(v) and abs(v - answer) <= 0.000500001 else "Retry")

    @reactive.effect
    @reactive.event(input.solve_case)
    def reveal_case():
        status.set("Solution")

    @output
    @render.ui
    def case_feedback():
        result = status.get()
        if result is None:
            return None
        if result == "Retry":
            return ui.p("Try again. " + hint, class_="retry")
        return ui.div(
            ui.strong(f"{result} · {answer:.8g}"),
            ui.p(steps),
            ui.p(reason),
            class_="result success",
        )
