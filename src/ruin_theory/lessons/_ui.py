"""Presentation shared by the independent Ruin 101 Shiny lessons."""

from pathlib import Path

from shiny import ui

ICONS = {
    "notes": "M12 6Q7 3 2 5v15q5-2 10 1 5-3 10-1V5q-5-2-10 1v15",
    "download": "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
    "reset": "M3 11a9 9 0 1 1 2 7M3 4v7h7",
    "next": "M4 12h16m-7-7 7 7-7 7",
    "back": "M20 12H4m7-7-7 7 7 7",
    "minus": "M5 12h14",
    "plus": "M5 12h14M12 5v14",
    "info": "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M12 11v5m0-9v.5",
    "ledger": "M3 4h18v16H3zM3 9h18M3 14.5h18M9 9v11",
    "target": "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M17 12a5 5 0 1 1-10 0 "
    "5 5 0 0 1 10 0M12 12h.1",
}


def icon(name):
    return ui.HTML(
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'<path d="{ICONS[name]}"/></svg>'
    )


def masthead():
    lines = "".join(
        f'<path d="M0 {110 - i * 3} C135 {150 - i * 9} 201 {-62 + i * 6} 350 {18 + i * 4} '
        f'S560 {168 - i * 10} 720 {4 - i * 5}"/>'
        for i in range(19)
    )
    return ui.tags.header(
        ui.HTML(
            '<svg class="waves" viewBox="0 0 720 86" fill="none" aria-hidden="true">'
            + lines
            + "</svg>"
        ),
        ui.div(
            ui.div(
                ui.HTML(
                    '<svg width="43" height="39" viewBox="0 0 43 39" fill="none" '
                    'stroke-linecap="round" stroke-linejoin="round" stroke-width="3" '
                    'aria-hidden="true"><path d="M2 28L14 12V25L26 9V22L40 4" stroke="#52d9d4"/>'
                    '<path d="M14 12V25M26 9V22" stroke="#ff7396"/>'
                    '<path d="M2 35H40" stroke="white" stroke-width="2"/></svg>'
                ),
                ui.span("Ruin 101", class_="brand"),
                ui.span("Actuarial laboratory", class_="tagline"),
                class_="identity",
            ),
            ui.div(
                ui.input_action_button(
                    "notes", ui.span(ui.span("Lesson ", class_="long"), "Notes"), icon=icon("notes")
                ),
                ui.download_button(
                    "notebook",
                    ui.span(ui.span("Python ", class_="long"), "Notebook"),
                    icon=icon("download"),
                ),
                class_="tools",
            ),
            class_="wrap bar",
        ),
    )


def lesson_header(code):
    return ui.TagList(
        ui.head_content(
            ui.tags.link(
                rel="icon",
                href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E"
                "%3Crect width='32' height='32' rx='6' fill='%23043b5e'/%3E"
                "%3Cpath d='M4 23L13 9V22L25 6' stroke='%2352d9d4' stroke-width='3' "
                "fill='none'/%3E%3C/svg%3E",
            )
        ),
        ui.tags.style((Path(__file__).with_name("lesson.css")).read_text(encoding="utf-8")),
        masthead(),
        reading_order(code),
    )


def unit_name(code):
    from ._foundations import ULTIMATE

    if code.startswith("G"):
        return "Multiple portfolios"
    if code.startswith("S"):
        return "Seasons"
    if code.startswith("I"):
        return "By-claims"
    if code.startswith("A"):
        return "Alternative models"
    if code.startswith("V"):
        return "Interest and dividends"
    if code.startswith("D"):
        return "Discrete risk"
    if code.startswith("H"):
        return "Finite time"
    if code.startswith("L"):
        return "Contracts"
    if code.startswith("B"):
        return "Risk comparisons"
    return "Ultimate ruin" if code in ULTIMATE else "Foundations"


def reading_order(code):
    """Only show links when all their destinations are served together."""
    from ._foundations import ACTIVE, ULTIMATE
    from ._contract_text import CONTRACTS
    from ._horizon_text import HORIZONS
    from ._lattice_text import LATTICE, COMPANION
    from ._arrival_text import ARRIVALS, PRACTICALS
    from ._dividend_text import DIVIDENDS, PRACTICALS as V_BOOKS

    from ._group_text import GROUPS, PRACTICALS as G_BOOKS
    from ._season_text import SEASONS, PRACTICALS as S_BOOKS

    lessons = ACTIVE.get()
    if not lessons:
        return None
    # V02 has distinct neighbours and downloads in its two host units.
    books = next((items for unit, items in ((GROUPS, G_BOOKS), (SEASONS, S_BOOKS), (DIVIDENDS, V_BOOKS)) if lessons is unit), PRACTICALS)
    name = "Unit V" if lessons is DIVIDENDS else "Unit A" if lessons is ARRIVALS else unit_name(code)
    suffix = " apps" if lessons in (ULTIMATE, CONTRACTS, HORIZONS, LATTICE, ARRIVALS, DIVIDENDS, SEASONS, GROUPS) else ""
    codes = list(lessons)
    index = codes.index(code)

    def link(key, label):
        return ui.a(label, href=f"../{key.lower()}/", title=lessons[key][0])

    return ui.tags.nav(
        ui.div(
            link(codes[index - 1], f"← {codes[index - 1]}")
            if index
            else ui.a("H01 ↓", href="#practicals")
            if code == "H02"
            else ui.span("Start"),
            ui.tags.details(
                ui.tags.summary(
                    f"{name} · {index + 1} of {len(codes)}{suffix}"
                ),
                ui.div(
                    *(
                        link(k, f"{k} · {value[0]}")
                        if k != code
                        else ui.strong(f"{k} · {value[0]}", aria_current="page")
                        for k, value in lessons.items()
                    ),
                    class_="unit-index",
                ),
            ),
            ui.a(f"{COMPANION[code]} ↓", href="#practicals") if code in COMPANION else None,
            ui.a(" / ".join(books[code]) + " ↓", href="#practicals") if code in books else None,
            link(codes[index + 1], f"{codes[index + 1]} →")
            if index < len(codes) - 1
            else ui.a("U06–07 ↓", href="#practicals")
            if code == "U05"
            else ui.a("L06 ↓", href="#practicals")
            if code == "L05"
            else ui.a("H07 ↓", href="#practicals")
            if code == "H06"
            else ui.span("End"),
            class_="unit-links",
            style="flex-wrap:wrap" if lessons in (ARRIVALS, DIVIDENDS, SEASONS, GROUPS) else None,
        ),
        ui.p(lessons[code][1]),
        class_="wrap unit-nav",
        aria_label=unit_name(code),
    )
