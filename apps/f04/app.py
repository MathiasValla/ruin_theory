"""Aggregate loss by a date. Launch with python -m ruin_theory.lessons F04."""

from math import comb
from pathlib import Path

from shiny import App, reactive, render, ui

from ruin_theory.lessons._practice import lesson_page, practice
from ruin_theory.lessons._ui import icon

from loss_chart import aggregate_chart, fixed_chart
from payments import (
    INITIAL_SEED,
    LIMIT,
    SIZE,
    STEP,
    conditional,
    contributions,
    layers,
    mean_count,
    panjer,
    simulate,
)

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parents[1] / "notebooks" / "validation" / "f04_aggregate_loss.ipynb"
ANNUAL = panjer(12)
LAYERS = layers()
MODES = {"fixed": "Fixed count", "mix": "All counts", "sim": "Simulation"}
# Slider title, minimum, maximum, step, initial value.
SETTINGS = {
    "fixed": ("Claims in the year", 0, 3, 1, 2),
    "mix": ("Annual total (€)", 0, STEP * LIMIT, STEP, 1500),
    "sim": ("Period (months)", 6, 24, 6, 12),
}
QUESTIONS = {
    "fixed": (
        "Which claim counts can produce exactly €1,500 in a year?",
        {"one": "1 only", "two": "2 only", "both": "1 or 3", "either": "1 or 2"},
        "both",
        "One €1,500 payment or three €500 payments give this total. Two claims can only total €1,000, €2,000 or €3,000.",
        "Combine all counts",
    ),
    "mix": (
        "Given a €1,500 annual total, what is the chance it came from one claim?",
        {"half": "1/2", "six": "6/7", "one": "1/7", "all": "1"},
        "six",
        "One claim contributes six times as much probability as three. Divide the one-claim contribution by the full €1,500 probability.",
        "Simulate 10,000 years",
    ),
    "sim": (
        "A €500 and a €1,500 payment swap dates in the same period. What changes?",
        {"total": "Total only", "path": "Path only", "both": "Both", "neither": "Neither"},
        "path",
        "The two payments still add to €2,000. The first jump changes, so the reserve between the dates changes. A total alone cannot identify earlier ruin.",
        "Return to fixed count",
    ),
}


def notes():
    return ui.modal(
        ui.p(
            "A repair insurer pays €500 or €1,500 per claim with equal chances. "
            "Payments are independent of one another and of a Poisson count with "
            "mean two per year. Add all payments through the reporting date t."
        ),
        ui.div("S(t) = X₁ + ⋯ + X", ui.tags.sub("N(t)"), class_="equation"),
        ui.h3("1 · Fix the number of claims"),
        ui.p(
            "If there are no claims, the sum is zero. Each extra claim adds €500 or "
            "€1,500 to every possible total, splitting its probability equally. "
            "Combine identical totals. This operation is called convolution."
        ),
        ui.h3("2 · Allow every count"),
        ui.p(
            "A coloured segment is the chance of both a count and a total. Multiply "
            "the probability of that count by the chance of the total given that count. "
            "Add the segments in a bar to get the probability of the total. The slider "
            "selects a bar for the table below. The last bar collects all totals above €4,500."
        ),
        ui.h3("3 · Check the result"),
        ui.p(
            "Panjer’s recursion computes the probabilities without listing every sequence. "
            "Measure payments in €500 units. Let gⱼ be the probability of a total of j units "
            "and m the expected count in the period. Start with g₀ = exp(−m). "
            "Use zero for negative indices. For j ≥ 1,"
        ),
        ui.div(
            "g",
            ui.tags.sub("j"),
            " = m / (2j) × (g",
            ui.tags.sub("j−1"),
            " + 3g",
            ui.tags.sub("j−3"),
            ")",
            class_="equation",
        ),
        ui.p(
            "Simulation draws 10,000 independent periods of the selected length. "
            "Each period gets a Poisson count, then a binomial number of large claims. "
            "When the duration changes the app generates a new sample at the displayed "
            "seed. The periods are separate experiments. Draw again advances the seed."
        ),
        ui.p(
            "The distribution describes a total at a date. To study first passage, "
            "we would need the order and timing of the payments and the insurer’s reserve."
        ),
        ui.h3("Reading"),
        ui.p(
            "Claude Lefèvre, handwritten ruin theory course, pp. 29 and 35–38. "
            "S. Asmussen and H. Albrecher, Ruin Probabilities, 2nd edition (2010), "
            "XVI.2c, Proposition 2.4 and Remark 2.5, pp. 498–499."
        ),
        title="F04 · Aggregate loss by a date",
        easy_close=True,
        footer=ui.modal_button("Back to the experiment", class_="btn-primary"),
    )


HINTS = {
    "fixed": "Try each number of claims.",
    "mix": "Compare the two segments at €1,500.",
    "sim": "Think back to the reserve path in F01.",
}
app_ui = lesson_page(
    "F04",
    "Aggregate loss by a date",
    "Each claim costs €500 or €1,500 with equal probability. How much will the insurer pay in total?",
    HERE / "aggregate.css",
    MODES,
    SETTINGS,
    QUESTIONS,
)


def percent(p):
    return f"{p:.2%}" if p >= 0.0001 or p == 0 else f"{p:.6%}"


def table(headings, rows, foot):
    return ui.TagList(
        ui.tags.table(
            ui.tags.thead(ui.tags.tr(*(ui.tags.th(h, scope="col") for h in headings))),
            ui.tags.tbody(
                *(
                    ui.tags.tr(ui.tags.th(first, scope="row"), *(ui.tags.td(c) for c in rest))
                    for first, *rest in rows
                )
            ),
        ),
        ui.p(foot, class_="foot"),
    )


def server(input, output, session):
    seed, selected = practice(input, SETTINGS, QUESTIONS, HINTS, INITIAL_SEED)

    @reactive.calc
    def record():
        return simulate(input.sim(), seed.get())

    @reactive.effect
    @reactive.event(input.notes)
    def show_notes():
        ui.modal_show(notes())

    @render.text
    def current():
        return f"€{selected():,}" if input.mode() == "mix" else str(selected())

    @render.text
    def chart_title():
        return {"fixed": "Possible totals", "mix": "One year of payments", "sim": "10,000 periods"}[
            input.mode()
        ]

    @render.ui
    def meaning():
        if input.mode() == "fixed":
            n = input.fixed()
            if n == 0:
                return ui.p("With no claims, the total is ", ui.strong("€0"), " with certainty.")
            if n == 1:
                return ui.p("One claim gives ", ui.strong("two equally likely amounts"), ".")
            return ui.p(
                ui.strong(f"{2**n} equally likely sequences"),
                f" give {n + 1} possible totals. Try a different number of claims.",
            )
        if input.mode() == "mix":
            j = input.mix() // STEP
            return ui.p(
                "The chance of this exact total is ",
                ui.strong(percent(ANNUAL[j])),
                ". See the calculation below.",
            )
        return ui.p(
            "At two claims per year, expect ",
            ui.strong(f"{mean_count(input.sim()):g} claim" + ("" if input.sim() == 6 else "s")),
            " in this period.",
        )

    @render.ui
    def legend():
        if input.mode() == "fixed":
            labels = [
                ("small-only", "Only €500"),
                ("mixed", "Both sizes"),
                ("large-only", "Only €1,500"),
            ]
            if input.fixed() == 0:
                labels = [("empty-sum", "No payments")]
            elif input.fixed() == 1:
                labels.pop(1)
        elif input.mode() == "mix":
            labels = [
                (f"layer{i}", label)
                for i, label in enumerate(
                    ["0 claims", "1 claim", "2 claims", "3 claims", "4 or more"]
                )
            ]
        else:
            labels = [("simulated", "Simulated share"), ("theory", "Panjer probability")]
        return ui.div(
            *(ui.span(ui.tags.i(class_="key " + key), label) for key, label in labels),
            class_="legend",
        )

    @render.ui
    def chart():
        mode = input.mode()
        if mode == "fixed":
            n = input.fixed()
            masses = conditional(n)
            charts = [fixed_chart(n, masses, STEP, compact=s) for s in (False, True)]
        elif mode == "mix":
            charts = [
                aggregate_chart(
                    STEP, ANNUAL, layers=LAYERS, selected=input.mix() // STEP, compact=s
                )
                for s in (False, True)
            ]
        else:
            simulated = record().histogram() / SIZE
            exact = panjer(input.sim())
            charts = [
                aggregate_chart(STEP, exact, observed=simulated, compact=s) for s in (False, True)
            ]
        return ui.TagList(*(ui.HTML(svg) for svg in charts))

    @render.ui
    def caption():
        if input.mode() == "fixed":
            text = [
                "An empty sum is zero. In All counts the same event has the probability of a claim-free year.",
                "There are two possible payments. To add a second claim, split each probability in half.",
                "€500 + €1,500 and €1,500 + €500 both give €2,000. Two of the four sequences lead to the same total.",
                "One large payment and two small ones give €2,500. The large payment can come first, second or third.",
            ][input.fixed()]
        elif input.mode() == "mix":
            text = (
                "The count is Poisson with mean two. Each segment combines a count and a total. "
                f"The last bar includes all totals above €4,500 ({ANNUAL[-1]:.2%})."
            )
        else:
            r = record()
            exact = panjer(r.months)
            text = (
                f"No payments in {r.histogram()[0]:,} of {SIZE:,} periods. "
                f"Panjer gives {exact[0]:.2%} at €0 and {exact[-1]:.2%} above €4,500. "
                "The final bar includes the entire upper tail."
            )
        return ui.TagList(icon("info"), ui.div(text))

    @render.text
    def table_title():
        if input.mode() == "fixed":
            return "Payment combinations"
        if input.mode() == "mix":
            return f"How to reach €{input.mix():,}"
        return "Period totals"

    @render.ui
    def ledger():
        if input.mode() == "fixed":
            n = input.fixed()
            rows = [
                (f"€{STEP * (n + 2 * k):,}", n - k, k, comb(n, k), f"{comb(n, k) / 2**n:.1%}")
                for k in range(n + 1)
            ]
            return table(
                ["Total", "€500 claims", "€1,500 claims", "Ways", "Chance"],
                rows,
                "The count is fixed. Divide the number of sequences by the total number of equally likely sequences.",
            )
        if input.mode() == "mix":
            j = input.mix() // STEP
            rows = [(n, percent(w), percent(c), percent(p)) for n, w, c, p in contributions(j)]
            return table(
                ["Claims", "Count probability", "Total given count", "Product"],
                rows,
                f"Multiply the middle columns before rounding. The products sum to {ANNUAL[j]:.4%}. "
                "Only counts that can produce this total are shown.",
            )
        r = record()
        rows = [
            (
                f"€{STEP * j:,}" if j <= LIMIT else "Above €4,500",
                f"{count:,}",
                percent(count / SIZE),
                percent(p),
            )
            for j, (count, p) in enumerate(zip(r.histogram(), panjer(r.months)))
        ]
        return table(
            ["Total", "Periods", "Sample", "Panjer"],
            rows,
            f"Mean payment total over {r.months} months — sample €{r.totals.mean():,.2f}, "
            f"model €{mean_count(r.months) * 1000:,.0f}. The CSV keeps each full total.",
        )

    @render.download_button(filename=lambda: f"f04_{input.mode()}.csv")
    def ledger_csv():
        if input.mode() == "fixed":
            n = input.fixed()
            yield "claims,small_claims,large_claims,total_eur,orders,conditional_probability\n"
            for k in range(n + 1):
                yield f"{n},{n - k},{k},{STEP * (n + 2 * k)},{comb(n, k)},{comb(n, k) / 2**n}\n"
        elif input.mode() == "mix":
            amount = input.mix()
            yield "total_eur,claims,count_probability,conditional_probability,joint_probability\n"
            for n, w, c, p in contributions(amount // STEP):
                yield f"{amount},{n},{w},{c},{p}\n"
        else:
            r = record()
            yield "months,seed,period,small_claims,large_claims,total_eur\n"
            for i, (n, k, x) in enumerate(zip(r.count, r.large, r.totals), 1):
                yield f"{r.months},{r.seed},{i},{n - k},{k},{x}\n"

    @render.download_button(filename=NOTEBOOK.name)
    def notebook():
        return str(NOTEBOOK)


app = App(app_ui, server)
