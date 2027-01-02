"""Three seasonal experiments and two companion notebooks."""

from shiny import ui

from . import _season_cases as cases, _season_text as unit
from ._comparison_ui import draw
from ._numeric_ui import numeric_lesson
from ._portfolio_ui import drawings
from ._ui import icon


def calendar(mode, value, g, i):
    if mode == "zoom":
        low, high = g.values.min(), g.values.max()
        pad = max(0.003, 0.12 * (high - low))
        return drawings(draw, g, i, vertical=(low - pad, high + pad))
    if mode not in ("elapsed", "phase"):
        return drawings(draw, g, i)
    start = 1 if mode == "elapsed" else value
    lines = []
    for name, q in (
        [("Early", 0.8), ("Flat", 0.5), ("Late", 0.2)]
        if mode == "elapsed"
        else [("A", 0.8), ("Flat", 0.5), ("B", 0.2)]
    ):
        months = [(start - 1 + j) % 12 for j in range(12)]
        rates = [2 * q if m < 6 else 2 * (1 - q) for m in months]
        cells = []
        for j, (m, r) in enumerate(zip(months, rates, strict=True)):
            color = "#11548f" if r > 1 else "#477b89" if r == 1 else "#dcf0fa"
            fg = "#102f4c" if r < 1 else "white"
            cells.append(
                ui.span(
                    "JFMAMJJASOND"[m],
                    style=f"background:{color};color:{fg};text-align:center",
                    title=f"Month {m + 1} · rate {r:.1f}",
                )
            )
        lines.append(
            ui.div(
                ui.strong(name),
                *cells,
                style="display:grid;grid-template-columns:45px repeat(12,1fr);gap:2px;margin-top:3px;font-size:13px",
            )
        )
    return ui.TagList(
        *lines,
        ui.p("Annual rates · dark blue 1.6 · teal 1.0 · pale blue 0.4", class_="foot"),
        drawings(draw, g, i),
    )


def notes(mode, value):
    if mode in unit.VIEWS["S01"]:
        return [
            ui.p(
                "One period is one year. The calendar repeats. In the first half, funds stay below one until midyear. In the second, a survivor can afford one bill. Poisson arrivals at the two exact endpoints have probability zero."
            ),
            ui.p(
                "A six-month interval with rate b has mean b/2. For first-half mean q, annual survival is exp(−1)(2−q). Each monthly point in the first chart is a continuous first-passage probability, sampled at that date."
            ),
            ui.p(
                "Starting in April puts three busy months in the first six under A. The order of loss rates within a half-year does not affect the annual result for this boundary."
            ),
        ]
    if mode in unit.VIEWS["S02"]:
        return [
            ui.p(
                "The independent Poisson intensity for mark k is λ(t) times its conditional probability at t. A survivor needs zero bills before midyear and at most one unit bill afterwards. Annual survival equals exp(−1) times one plus the late unit intensity."
            ),
            ui.p(
                "In the timing view, the fixed mark law has large probability 0.3 at every arrival, with clock masses 0.6 and 0.4. The fully flat comparison uses 0.5 in both halves. In the alignment view the clock and the marks vary smoothly. The time-average comparison uses a constant rate 1 and large probability 0.3."
            ),
        ]
    return [
        ui.p(
            "Start with a fixed state or π = (0.75, 0.25). Transition matrix P = ρI + (1−ρ)1π. The chance of remaining adverse is 0.25 + 0.75ρ. At ρ = 1 both states are absorbing and π is one possible initial mix."
        ),
        ui.p(
            "Keep surviving probability mass by cumulative loss and current state. First draw the bill in that state, independently given the state history. Remove paths above the funds boundary. Apply P to the remainder."
        ),
        ui.p(
            "Joint survival is the probability of survival through n and adverse conditions for the next period. Divide by survival to obtain the conditional adverse share. All three views use the same persistence and horizon. CSV values are fractions."
        ),
        ui.p(
            "Only the environment is sampled from a continuous chain in S04. Here bills are assigned at review dates. The notebook derives the three-review formula and compares first passage with terminal deficit."
        ),
    ]


def commentary(mode, value, review):
    g = cases.grid("start", review)
    base = g.values[1, 0]
    risk = cases.row("start", value, review)[1]
    mass, share, _ = cases.row("selection", value, review)
    if mode in ("start", "zoom"):
        j = g.values[1].argmax()
        peak = (
            f"The largest mixture risk on this grid is {g.values[1, j]:.2%} at ρ = {g.x[j]}%."
            if review > 2
            else "At these early reviews, the mixture risk is constant. A survivor of review 1 can pay a bill at review 2."
        )
        detail = f"Compared with independent states, mixture ruin changes by {100 * (risk - base):+.3f} percentage points. {peak}"
    else:
        detail = f"Of the original portfolio, {1 - risk:.2%} survive. Dividing the joint mass {mass:.2%} by this share gives {share:.2%} adverse among survivors. Their next bill probability is {(0.1 + 0.5 * share):.2%}."
    return ui.TagList(
        ui.div("Research note", class_="kicker"),
        ui.p(detail, style="margin:10px 0"),
        ui.strong("Open direction"),
        ui.p(unit.VIEWS["S05"][mode].direction),
    )


def lesson(code, notebook_path):
    seminar = code == "S05"
    books = {
        k: notebook_path.with_name(f"{k.lower()}_{unit.NAMES[k]}.ipynb")
        for k in unit.PRACTICALS.get(code, ())
    }
    extra = None
    if books:
        extra = ui.tags.section(
            ui.h2("Two notebook sessions before S05"),
            *(
                ui.div(
                    ui.h3(f"{k} · {unit.UNIT[k][0]} · M2"),
                    ui.p(unit.UNIT[k][1]),
                    ui.download_button(
                        "book_" + k.lower(), f"Download {k} notebook", icon=icon("download")
                    ),
                    style="margin-top:16px",
                )
                for k in books
            ),
            id="practicals",
            class_="panel practice",
            style="margin-top:18px",
        )
    if seminar:
        extra = ui.tags.section(
            ui.h2("From a generator to review dates"),
            ui.p(
                "S04 samples the environment at review dates. The present experiment also freezes the bill law within a period. A continuously modulated claim process would need the time spent in each state."
            ),
            ui.p(unit.READING[code]),
            class_="panel practice",
            style="margin-top:18px",
        )
    return numeric_lesson(
        code,
        notebook_path,
        unit=unit,
        grid=cases.grid,
        target=None if seminar else cases.target,
        supplement=notes,
        books=books,
        extra=extra,
        plot=calendar,
        context="Synthetic accounts. Amounts in thousands of euros. Probability entries and CSV values use fractions. Equality with zero is solvent.",
        research=commentary if seminar else None,
        shared_review=8 if seminar else None,
    )
