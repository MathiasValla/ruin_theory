"""Interactive time and deficit experiments."""

import numpy as np
from shiny import ui
from . import _horizon_text as unit, _horizons as h
from ._numeric_ui import numeric_lesson
from ._comparison_ui import draw
from ._portfolio_ui import drawings
from ._horizon_plots import ledger_plot, histogram
from ._ui import icon


def plot(mode, v, g, i):
    if mode == "bins":
        return drawings(histogram, g, i)
    if mode in ("jump", "spells", "shortfall", "cut"):
        end = v / 4 if mode == "cut" else 1.25 if mode == "jump" else 6
        return ui.TagList(
            drawings(
                ledger_plot,
                3 if mode == "cut" else v / 1000,
                end,
                freeze=mode == "jump",
                area=mode == "shortfall",
            ),
            ui.p(
                {
                    "jump": "Both dots show the same year-1 claim. The ledger gives the before and after balances.",
                    "spells": "Shading marks the time axis below zero. The table compares reserve shifts.",
                    "cut": "Only the observed part of the path is shown. The table uses deadlines in years.",
                    "shortfall": "Shading measures deficit area. Compare the tangent in the table.",
                }[mode],
                class_="foot",
            ),
        )
    return drawings(draw, g, i)


def supplement(mode, v):
    out = [ui.p(unit.SAMPLE)]
    if mode in ("bins", "timing", "restricted", "fatal", "omitted"):
        ok = h.events(v)
        r, _ = h.cohort()
        out.append(
            ui.p(
                f"At T = {v}, exact risk is {h.risk(v):.9f}. Observed failures {ok.sum()} of 4,000. Paired sample SD of deficits {np.std(r.deficits_at_ruin[ok], ddof=1):.9f} in €1,000."
            )
        )
    if mode in ("discount", "cap", "omitted"):
        out.append(
            ui.p(
                f"At 5% the ten-year unit transform is {h.transform(10, 0.05):.9f}. Lifetime risk at u = 3 is {h.ULT:.9f}."
            )
        )
    if mode in ("jump", "spells", "cut", "shortfall", "slope"):
        out.extend(
            [
                ui.p(unit.LEDGER),
                ui.p(
                    "For an interval of length l starting at balance r, set a = max(−r,0) and b = max(−r−1.25l,0). Time in red is (a−b)/1.25 and area is (a²−b²)/2.5."
                ),
            ]
        )
    if mode in ("budget", "exposure"):
        out.append(
            ui.p(
                "With rate λ and premium 1.25, γ = 1−λ/1.25. Expected lifetime occupation is λ exp(−γu)/(1.25γ)². Divide by γ for area. A has λ = 1, B has λ = 0.75."
            )
        )
    return out


def lesson(code, notebook_path):
    extra = other = None
    if code in ("H02", "H06"):
        key = "H01" if code == "H02" else "H07"
        other = notebook_path.with_name(f"{key.lower()}_{unit.NAMES[int(key[-1]) - 1]}.ipynb")
        extra = ui.tags.section(
            ui.h2(f"{key} · {unit.UNIT[key][0]}"),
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
        grid=h.grid,
        target=h.target,
        supplement=supplement,
        extra=extra,
        other=other,
        plot=plot,
        legend_labels={
            "jump": [("#2851bd", "Balance"), ("#c42859", "Fatal claim")],
            **{
                k: [
                    ("#2851bd", "Balance"),
                    ("#c42859", "Claim"),
                    ("#f5b5cd", "Shortfall" if k == "shortfall" else "Time in red"),
                ]
                for k in ("shortfall", "spells", "cut")
            },
        },
        context=unit.ACCOUNT,
    )
