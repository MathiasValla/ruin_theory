"""Contract assumptions for the shared numerical exercises."""

from shiny import ui
from . import _contract_text, _contracts
from ._numeric_ui import numeric_lesson, check_number as check_number
from ._contracts import annual
from ._ui import icon


def lesson(code, notebook_path):
    extra = None
    if code == "L05":
        extra = ui.tags.section(
            ui.h2("L06 · Reinsurance by rank"),
            ui.p(
                "Replace d with the third largest loss. Derive a price and test what happens at ties."
            ),
            ui.download_button("rank_book", "Download L06 notebook", icon=icon("download")),
            class_="panel practice",
            id="practicals",
            style="margin-top:20px",
        )

    def supplement(mode, value):
        sections = []
        if code in ("L01", "L02", "L05"):
            sections.extend(
                [
                    ui.h3("Baseline binomial account"),
                    ui.p(
                        "Four independent exposures pay 0, 0.5 or 1.5 with weights 2, 1, 1 out of four. For S = 0, 0.5, …, 6, divide each mass below by 256."
                    ),
                    ui.div(
                        " · ".join(str(round(p * 256)) for p in annual().pmf), class_="equation"
                    ),
                ]
            )

        return sections

    return numeric_lesson(
        code,
        notebook_path,
        unit=_contract_text,
        grid=_contracts.grid,
        target=_contract_text.target,
        supplement=supplement,
        extra=extra,
        other=notebook_path.with_name("l06_rank_reinsurance.ipynb") if code == "L05" else None,
    )
