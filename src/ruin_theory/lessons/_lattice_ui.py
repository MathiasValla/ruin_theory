"""One two-case Shiny practical per interactive D lesson."""

from shiny import ui
from . import _lattice as d, _lattice_text as unit
from ._numeric_ui import numeric_lesson
from ._ui import icon


def supplement(mode, v):
    out = [
        ui.p(
            "Use probabilities as fractions. Dots show distinct experiments. Only the displayed grid positions are assessed. CSV exports retain the precision needed for subtraction."
        )
    ]
    if mode == "repair":
        out.append(
            ui.p(
                f"Mass of new failures in year {v} per original policy is {d.desk(v).ruin_time_probabilities[-1]:.9f}."
            )
        )
    if mode in ("premium", "capital"):
        c = v / 1000 if mode == "premium" else 0.9
        r = d.weak(c, 1)[-1]
        out.append(
            ui.p(
                f"Solve 0.6 exp(−cr) + 0.4 exp((2−c)r) = 1 for the positive root in each year. Minimum usable exponent at middle premium {c:g} is {r:.10f}. A displayed zero denotes fallback."
            )
        )
    if mode in ("refine", "benchmark"):
        out.append(
            ui.p(
                "Each grid cuts off the original loss at 7. Even a rounded-down omitted payment beats the largest possible funds, 5.5."
            )
        )
    return out


def lesson(code, notebook_path):
    other = extra = None
    if code in unit.COMPANION:
        key = unit.COMPANION[code]
        other = notebook_path.with_name(f"{key.lower()}_{unit.NAMES[int(key[1:]) - 1]}.ipynb")
        extra = ui.tags.section(
            ui.h2(f"{key} · {unit.UNIT[key][0]} · {unit.LEVEL[key]}"),
            ui.p(unit.UNIT[key][1]),
            ui.download_button("rank_book", f"Download {key} notebook", icon=icon("download")),
            class_="panel practice",
            id="practicals",
            style="margin-top:20px",
        )
    return numeric_lesson(
        code,
        notebook_path,
        unit=unit,
        grid=d.grid,
        target=d.target,
        supplement=supplement,
        extra=extra,
        other=other,
        context="All accounts are synthetic. D01–D08 use year-end reviews. D09–D11 monitor continuously unless annual inspections are explicitly compared.",
    )
