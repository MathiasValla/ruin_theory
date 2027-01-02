"""The A experiments share the calculation layout with D."""

from shiny import ui
from . import _arrival_text as unit, _arrivals
from ._numeric_ui import numeric_lesson
from ._ui import icon


def notes(mode, value):
    facts = {
        "quiet": "Age is time since renewal. For an Erlang gap, S(t)=(1+2t) exp(−2t). Divide survival at the end of the forecast by survival at its start.",
        "fatal": "Strict deficit means the first payment exceeds u plus premium earned before its date. Later claims can still ruin a survivor.",
        "stage": "With r=1+p, stage one has mass exp(−rx) at amount x. Integrate over its completion date to obtain the stage-two mass prx exp(−rx).",
        "layer": "Integrating conditional survival gives the mean residual amount. Use S(x)=(1+prx) exp(−rx) with r=1+p.",
        "first": "Given the count, sort independent draws with CDF equal to cumulative intensity divided by the full-year intensity. Before sorting, count successes by a binomial law.",
        "median": "The second date has passed exactly when two or three of the unordered draws are early. Under the quadratic clock each is early with probability t².",
        "goal": "Ultimate survival is φ(x)=1−0.8 exp(−0.2x). Perpetual survivors reach b, so the win probability is φ(u)/φ(b).",
        "restart": "Use φ(x)=1−0.8 exp(−0.2x). Restarting at b gives φ(u)=P(win)φ(b). A win followed by ruin is possible.",
        "runway": "A firm without fees lasts v years. Fees are strictly positive. Count arrivals on the original time window even if the firm has acquired more time.",
        "later": "At t>1, sum the Gamma(n, rate 1) density at t−1 with Poisson(1.5t) weights over n≥1, then divide by t. Integrate and add the atom. The app uses the equivalent scaled Bessel formula.",
        "race": "At step 2j+1 count nonnegative bridges of length 2j followed by one claim. Multiply by the probability of at least 2j+1 events. Sum through step 31. The discarded mass is below 4 × 10⁻²² for this grid.",
        "memory": "Injections leave the claim clock running. The residual number of stages follows by conditioning on fewer than two stage completions. A rate-two exponential beats an independent rate-one clock with probability 2/3.",
    }
    return [ui.p(facts[mode])]


def lesson(code, notebook_path):
    from ._foundations import ACTIVE
    from ._dividend_text import DIVIDENDS

    companions = () if ACTIVE.get() is DIVIDENDS else unit.PRACTICALS.get(code, ())
    books = {
        key: notebook_path.with_name(f"{key.lower()}_{unit.NAMES[key]}.ipynb")
        for key in companions
    }
    extra = None
    if books:
        extra = ui.tags.section(
            ui.h2("Before the next app"),
            *(
                ui.div(
                    ui.h3(f"{key} · {unit.UNIT[key][0]} · {unit.LEVEL[key]}"),
                    ui.p(unit.UNIT[key][1]),
                    ui.download_button(
                        "book_" + key.lower(), f"Download {key} notebook", icon=icon("download")
                    ),
                )
                for key in books
            ),
            class_="panel practice",
            id="practicals",
            style="margin-top:20px",
        )
    return numeric_lesson(
        code,
        notebook_path,
        unit=unit,
        grid=_arrivals.grid,
        target=_arrivals.target,
        supplement=notes,
        extra=extra,
        books=books,
        context="Synthetic accounts. Use years and thousands of euros. Give probabilities as fractions. Curves join the displayed settings."
        + (" The second case asks for an amount." if code == "A02" else ""),
    )
