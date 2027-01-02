"""Standalone dividend experiments. Navigation is local to the active sequence."""

import ruin_theory as rt
from shiny import ui
from . import _dividend_text as unit, _dividend_cases as cases
from ._numeric_ui import numeric_lesson
from ._ui import icon


def notes(mode, value):
    if mode == "boundary":
        b = value / 1000
        h = rt.barrier_hit_probability_exponential_interest_force(
            1, barrier=b, interest_force=0.05, **cases.ACCOUNT
        )
        return [
            ui.p(
                f"Probability of hitting the barrier before ruin at this setting is {h:.10f}. For the hazard use the cash value in thousands. The chart labels show euros and the CSV stores thousands."
            )
        ]
    facts = {
        "force": "The ultimate curve uses the incomplete gamma formula. See the notebook for a second computation by integrating the derivative of survival.",
        "growth": "A unit-rate exponential bill exceeds x with probability exp(−x). The claim date and size are independent.",
        "defect": "With φ(x)=1−0.8 exp(−0.2x), use S(x)=φ(0)/φ(x). Subtract the atom at infinity before conditioning on eventual failure.",
        "hazard": "The level hazard is φ′/φ. Over a finite capital interval integrate this rate before converting to an exit probability.",
        "delay": "Between claims it takes two units of additional funds at 1.25 per year to hit three. Integrate the discounted flow only after the hit.",
        "policy": "For discount r=0.05 solve 1.25H″+(0.25−r)H′−rH=0 with H(0)=1 and H′(0)=(1+r)/1.25. Total value is H(1)/H′(b). First value is 1.25H(1)/[(1+r)H(b)]. Values are in thousands. This compares fixed policies.",
        "basis": "Visit duration Δ has rate one. Cash is dΔ. The alternative accumulates cash within each visit, then adds visit amounts. Neither discounts calendar time.",
    }
    return [ui.p(facts[mode])]


def lesson(code, notebook_path):
    books = {
        k: notebook_path.with_name(f"{k.lower()}_{unit.NAMES[k]}.ipynb")
        for k in unit.PRACTICALS.get(code, ())
    }
    extra = None
    if books:
        extra = ui.tags.section(
            ui.h2("Complete both sessions before V07"),
            *(
                ui.div(
                    ui.h3(f"{k} · {unit.UNIT[k][0]} · {unit.LEVEL[k]}"),
                    ui.p(unit.UNIT[k][1]),
                    ui.download_button(
                        "book_" + k.lower(), f"Download {k} notebook", icon=icon("download")
                    ),
                )
                for k in books
            ),
            class_="panel practice",
            id="practicals",
            style="margin-top:20px",
        )
    return numeric_lesson(
        code,
        notebook_path,
        unit=unit,
        grid=cases.grid,
        target=cases.target,
        supplement=notes,
        extra=extra,
        books=books,
        context="Synthetic accounts. Use years and thousands of euros. Enter probabilities and relative changes as fractions. CSV amounts are in thousands, while chart labels show euros.",
    )
