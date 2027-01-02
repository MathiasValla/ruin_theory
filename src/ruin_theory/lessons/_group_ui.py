"""One experiment per app, with two further research notebooks in G03."""

from shiny import ui

from . import _group_cases as cases, _group_text as unit
from ._numeric_ui import numeric_lesson
from ._ui import icon


def notes(mode, value):
    if mode in unit.VIEWS["G01"]:
        return [
            ui.p(
                "Write Rᵢ(k) = uᵢ + k − 3Nᵢ(k), where Nᵢ counts bills up to review k. A and B have independent Bernoulli increments. Equality with zero is solvent."
            ),
            ui.p(
                "Remove mass at the first negative minimum for separate accounts, the first negative sum for pooling, or the first negative maximum for simultaneous deficits. The pooled account permits unrestricted transfers. Its survival depends only on the sum."
            ),
            ui.p(
                "Use the original paths for each rule. A path removed by one test may still survive the others. In particular two historical failures need not be simultaneous."
            ),
        ]
    if mode in unit.VIEWS["G02"]:
        return [
            ui.p(
                "Let C be the common count and X and Y the private counts. Total line losses are X+C and Y+C. Each is Poisson with mean one. Their covariance is q."
            ),
            ui.p(
                "Put d = 1−q. Separate survival requires X ≤ 1−C and Y ≤ 2−C. Pooled survival requires X+Y ≤ 3−2C. In both sums only C = 0 and C = 1 contribute. Recover simultaneous failure by inclusion–exclusion."
            ),
            ui.p(
                "For the cutoff view at this setting, the sum of omitted tails is "
                + f"{cases.truncated(value).truncation_error_bound:.4g}."
                if mode == "cutoff"
                else "The shared-events view sums the exact survival terms without truncation."
            ),
        ]
    return [
        ui.p(
            "R is A’s adjustment coefficient in inverse thousands of euros. B’s is 0.4. The premium and mean loss equal one. The margin of each line follows a classical compound Poisson model."
        ),
        ui.p(
            "For coefficient r and reserve u, ultimate ruin is (1−r) exp(−ru). Divide by r² for expected time in red, then by r again for expected deficit area."
        ),
        ui.p(
            "At x for A, total cost has derivative Tᵦ(10−x)−Tₐ(x). This derivative increases. Clip its root to [0,10]. Shared claims preserving the marginal processes cannot change the sum of expectations here."
        ),
        ui.p(
            "At 100R = 50 and 30 the two interior allocations printed in §2.4.2 differ from the minima of the formula there. The notebook tests both statements. The app always uses the unweighted sum."
        ),
        ui.p(
            "The CSV records 100R and the share in percent. Amounts in the cost view use thousands of euros times years."
        ),
    ]


def commentary(mode, value, index):
    x = value / 10
    best = cases.optimum(index)
    areas, times, risks = cases.account([x, best], index)
    if mode == "area":
        cost = areas.sum(axis=0)
        detail = f"The continuous minimum puts {best:.3f} in A and {10 - best:.3f} in B. The selected split costs {100 * (cost[0] / cost[1] - 1):.3f}% more. At 100R = 8 the optimum reaches a corner."
    elif mode == "time":
        slope = times[1, 0] - times[0, 0]
        action = (
            "Keep this split."
            if abs(x - best) < 1e-8
            else "Move capital towards A."
            if slope < 0
            else "Move capital towards B."
        )
        detail = f"The cost derivative is {slope:+.4f} years. {action} The constrained minimum puts {best:.3f} in A."
    else:
        detail = f"At the area minimum, ultimate ruin is {risks[0, 1]:.3%} on A and {risks[1, 1]:.3%} on B. Setting 100R to 40 restores symmetry."
    return ui.TagList(
        ui.div("Research note", class_="kicker"),
        ui.p(detail, style="margin:10px 0"),
        ui.strong("Open direction"),
        ui.p(unit.VIEWS["G03"][mode].direction),
    )


def lesson(code, notebook_path):
    seminar = code == "G03"
    books = {
        k: notebook_path.with_name(f"{k.lower()}_{unit.NAMES[k]}.ipynb")
        for k in unit.PRACTICALS.get(code, ())
    }
    extra = None
    if seminar:
        extra = ui.tags.section(
            ui.h2("From separate costs to coupled payments"),
            *(
                ui.div(
                    ui.h3(f"{k} · {unit.UNIT[k][0]} · {unit.LEVEL[k]}"),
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
    return numeric_lesson(
        code,
        notebook_path,
        unit=unit,
        grid=cases.grid,
        target=None if seminar else cases.target,
        supplement=notes,
        books=books,
        extra=extra,
        context="Synthetic accounts. Each probability in a CSV is a fraction. The first two lessons observe deficits only at reviews.",
        research=commentary if seminar else None,
        shared_review=50 if seminar else None,
        second_control=("100R for A", 8, 60, 2, "100R") if seminar else None,
    )
