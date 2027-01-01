"""Eleven apps and one notebook practical. Graphs, tables and downloads share the same model."""

import advanced
import decisions
import csv
from html import escape
from io import StringIO
from pathlib import Path
import math

import numpy as np
from shiny import App, reactive, render, ui
from assessment import CASES, assessment, bind_case
from _portfolio_ui import drawings, keys, ledger as table, lesson_notes, note, STYLE
from _svg import line, text, figure
from _practice import lesson_page, practice
from model import one, two, ruin, loading_choice, choices
from syllabus import CONTRACT
from syllabus import LESSONS, COMMON, DISCLAIMER, NOTES, PROMPT, VIEWS, FORMULAS

SLIDERS = {
    "P01": ("Spending (€ / yr)", 0, 1000, 10, 0),
    "P03": ("Spending (€ / yr)", 0, 850, 10, 250),
    "P04": ("Opening capital (€)", 0, 30000, 1000, 3000),
}
TITLES = {
    "rate": "Expected arrivals per year",
    "rho": "Loss ratio ρ",
    "drift": "Expected drift (€1,000 / yr)",
    "risk": "Ultimate ruin probability",
    "regret": "Extra risk (basis points)",
}


SLIDERS.update(decisions.SETTINGS)
SLIDERS.update(advanced.SETTINGS)


def guides(code, mode):
    if code == "P01":
        return ["Your spend", "Best loss ratio"]
    if code == "P03":
        return ["Your spend", "Max drift", "Min ruin"]
    return ["Max θ"] if mode == "rho" else ["Max θ", "Min ruin", "Max κ"]


HEADER = ["Policy", "Spend / yr", "Drift / yr", "Loading θ", "κ per €1,000", "Ruin"]
PALETTE = ("finish-dot", "action", "balance")
DRIFT = math.log(2) / 2


def cash(p):
    return ("−" if p < 0 else "") + f"€{abs(p) * 1000:,.2f}"


def experiment(code, mode, v):
    """Build policy points in model units. Distinguish the cap from a decision."""
    if code in advanced.SETTINGS:
        return advanced.experiment(code, mode, v)
    if code in decisions.SETTINGS:
        return decisions.experiment(code, mode, v)
    u = 3
    if code == "P01":
        u = 0
        marks = [v / 1000, 0.25]
        policies = [0.0, v / 1000, 0.25, 1.0]
        labels = ["No action", "Your spend", "Min ratio", "At cap"]
        selected = 1
        limit = 1.0

        def model(p):
            return one(p, a=1.0)

        current = model(v / 1000)
        msg = f"Net premium {cash(current['net'])} and expected claims {cash(current['cost'])} per year give a loss ratio of {current['rho']:.3%}. Pink marks nonpositive drift."
    elif code == "P03":
        marks = [v / 1000, DRIFT, 0.75]
        policies = [0.0, v / 1000, DRIFT, 0.75]
        labels = ["No action", "Your spend", "Max drift", "Max loading"]
        selected = 1
        limit = 0.85
        model = one
        msg = f"At {cash(marks[0])} per year, drift is {cash(one(marks[0])['drift'])} per year and ruin at €3,000 is {ruin(one(marks[0]), 3):.4%}. The markers stay at the two optima as you change views."
    elif mode == "rho":
        u = 0
        a = round(v, 1)

        def model(p):
            return two(p, a)

        p0 = loading_choice(a)
        marks = [p0]
        policies = [0.0, p0, 0.5]
        labels = ["No action", "Max loading", "At cap"]
        selected = 1
        limit = 0.5
        msg = f"Initial cost saving per extra unit is {0.6 * a:.2f} against 0.80. Best spend at zero capital is {cash(p0)} per year. The next views fix a = 2."
    else:
        u = v / 1000
        marks = list(choices(u))
        policies = [0.0, *marks]
        selected = 2
        labels = ["No action", "Max loading", "Min ruin", "Max coefficient"]
        model = two
        limit = 0.5
        base = ruin(two(marks[1]), u)
        msg = f"At {cash(u)} the minimum is {base:.5%} with {cash(marks[1])} per year. Loading and coefficient choices cost {10000 * (ruin(two(marks[0]), u) - base):.3f} and {10000 * (ruin(two(marks[2]), u) - base):.3f} extra basis points."
    x = np.unique(np.r_[np.arange(round(limit * 1000) + 1) / 1000, marks, policies])
    row = model(x)
    row["psi"] = ruin(row, u)
    if mode == "regret":
        y = 10000 * (row["psi"] - base)
    elif mode == "risk":
        y = row["psi"]
    else:
        y = row[mode]
    names = HEADER.copy()
    names[-1] = f"Ruin at u = {u:g}"
    if code == "P04" and mode == "rho":
        names[2:4] = ["Count share", "Value share"]
    if code == "P01":
        names = [
            "Policy",
            "Spend / yr",
            "Net / yr",
            "Claims / yr",
            "Loss ratio",
            "Ruin at zero",
        ]
    entries = []
    for name, p in zip(labels, policies, strict=True):
        j = np.searchsorted(x, p)
        if code == "P01":
            entries.append(
                [
                    name,
                    cash(p),
                    cash(row["net"][j]),
                    cash(row["cost"][j]),
                    f"{row['rho'][j]:.3%}",
                    f"{row['psi'][j]:.3%}",
                ]
            )
            continue
        pair = [cash(row["drift"][j]), f"{row['loading'][j]:.3%}"]
        if code == "P04" and mode == "rho":
            pair = [f"{row[f][j]:.3%}" for f in ("share", "volume")]
        entries.append(
            [
                name,
                cash(p),
                *pair,
                f"{row['kappa'][j]:.6f}" if row["drift"][j] > 0 else "Undefined",
                f"{row['psi'][j]:.5%}",
            ]
        )
    return dict(
        x=x,
        y=y,
        row=row,
        marks=marks,
        limit=limit,
        msg=msg,
        title="Ruin at zero capital" if code == "P04" and mode == "rho" else TITLES[mode],
        names=names,
        entries=entries,
        selected=selected,
        u=u,
        cap=limit,
        code=code,
        mode=mode,
        v=v,
    )


def curve(d, *, compact):
    if "lines" in d:
        return decisions.draw(d, compact=compact)
    left, right, top, bottom = (56, 334, 32, 237) if compact else (85, 756, 35, 276)
    high = float(np.max(d["y"]))
    low = float(np.min(d["y"]))
    margin = (high - low) * 0.10
    low = max(0.0, low - margin)
    high += margin

    def X(v):
        return round(left + v / d["limit"] * (right - left), 2)

    def Y(v):
        return round(bottom - (v - low) / (high - low) * (bottom - top), 2)

    def fmt(v):
        if d["mode"] in ("regret", "rate"):
            return f"{v:.1f}"
        if d["mode"] in ("kappa", "drift"):
            return f"{v:.3f}"
        return f"{v:.1%}"

    items = [
        text(left, 17, d["title"], "axis-title", "start"),
        text((left + right) / 2, bottom + 42, "Annual prevention (€)", "axis-title"),
    ]
    for v in np.linspace(low, high, 5):
        items.extend(
            [
                line(left, Y(v), right, Y(v)),
                text(left - 7, Y(v) + 4, fmt(v), anchor="end"),
            ]
        )
    for v in np.linspace(0, d["limit"], 6):
        items.extend(
            [
                line(X(v), top, X(v), bottom, "grid vertical"),
                text(X(v), bottom + 19, round(v * 1000)),
            ]
        )
    bad = d["x"][d["row"]["drift"] <= 0]
    if bad.size:
        items.append(
            f'<rect x="{X(bad[0])}" y="{top}" width="{X(bad[-1]) - X(bad[0])}" height="{bottom - top}" fill="#ffb5c8" opacity=".56"/>'
        )
        if d["mode"] != "rate":
            items.append(line(left, Y(1), right, Y(1), "threshold"))
    pts = " ".join(f"{X(a)},{Y(b)}" for a, b in zip(d["x"], d["y"], strict=True))
    items.append(f'<polyline class="reserve-series" points="{pts}"/>')
    if d["cap"] < d["limit"]:
        start = X(d["cap"])
        items.append(
            f'<rect x="{start}" y="{top}" width="{right - start}" height="{bottom - top}" fill="#b5c3d6" opacity=".6"/>'
        )
    for j, p in enumerate(d["marks"]):
        y = d["y"][np.searchsorted(d["x"], p)]
        items.append(line(X(p), top, X(p), bottom, "threshold"))
        items.append(
            f'<circle cx="{X(p)}" cy="{Y(y)}" r="{9 - 2 * j}" class="{PALETTE[j]}"><title>{guides(d["code"], d["mode"])[j]} · {cash(p)} · {fmt(y)}</title></circle>'
        )
    return figure(items, escape(d["title"] + ". " + d["msg"]), compact)


def grid_csv(d):
    if "lines" in d:
        return decisions.download(d)
    stream = StringIO()
    writer = csv.writer(stream)
    writer.writerow(
        [
            "lesson",
            "view",
            "control_raw",
            "u_kEUR",
            "p_kEUR_per_year",
            "within_cap",
            *d["row"],
            "plotted_value",
            "markers",
        ]
    )
    for j, p in enumerate(d["x"]):
        labels = " | ".join(
            name
            for name, val in zip(guides(d["code"], d["mode"]), d["marks"], strict=True)
            if val == p
        )
        writer.writerow(
            [
                d["code"],
                d["mode"],
                d["v"],
                d["u"],
                p,
                int(p <= d["cap"]),
                *(s[j] if np.isfinite(s[j]) else "" for s in d["row"].values()),
                d["y"][j],
                labels,
            ]
        )
    return stream.getvalue()


def lesson(code):
    title = LESSONS[code][0]
    views = VIEWS[code]
    modes = {v[0]: v[1] for v in views}
    settings = dict.fromkeys(modes, SLIDERS[code])
    linked = tuple(modes)
    if code == "P04":
        settings["rho"] = ("Effectiveness a", 1.2, 3.0, 0.1, 2.0)
        linked = ("risk", "regret")
    questions = {}
    for i, (k, label, task, q, opts, correct, hint, why) in enumerate(views):
        questions[k] = (
            q,
            dict(zip("abcd", opts, strict=True)),
            "abcd"[correct],
            why,
            "Explore " + views[(i + 1) % 3][1],
        )
    page = lesson_page(
        code,
        title,
        ("PhD · " if int(code[1:]) >= 9 else "M2 · ") + PROMPT[code],
        STYLE,
        modes,
        settings,
        questions,
        linked=linked,
        redraw=False,
        after=assessment(code) if code in CASES else None,
    )
    path = Path(__file__).parent / "notebooks" / (code + ".ipynb")

    def server(input, output, session):
        if code in CASES:
            bind_case(code, input, output)

        _, sel = practice(
            input,
            settings,
            questions,
            {v[0]: v[6] for v in views},
            0,
            linked=linked,
        )

        @reactive.calc
        def data():
            return experiment(code, input.mode(), sel())

        @render.text
        def chart_title():
            if code in advanced.SETTINGS:
                return advanced.HEADINGS[code]
            if code in decisions.SETTINGS:
                return decisions.HEADINGS[code]
            return {"P01": "One stream", "P03": "Two mandates", "P04": "Two streams"}[code]

        @render.ui
        def legend():
            return keys(
                *zip(
                    ("disc safe", "disc action", "disc recovered"),
                    data()["lines"] if code >= "P05" else guides(code, input.mode()),
                )
            )

        @render.ui
        def chart():
            return drawings(curve, data())

        @render.text
        def current():
            if code == "P04" and input.mode() == "rho":
                return f"a = {sel():.1f}"
            return f"€{sel():,}"

        @render.ui
        def caption():
            return note("Read the markers.", data()["msg"])

        @render.ui
        def meaning():
            return ui.p(next(v[2] for v in views if v[0] == input.mode()))

        @render.text
        def table_title():
            return "Policy comparison"

        @render.ui
        def ledger():
            d = data()
            return table(
                d["names"],
                d["entries"],
                d.get(
                    "foot",
                    "Capital u is in €1,000. A marker can represent more than one choice. The CSV retains full precision.",
                )
                + " "
                + DISCLAIMER,
                d["selected"],
            )

        @render.download_button(filename=code + ".csv")
        def ledger_csv():
            yield grid_csv(data())

        @render.download_button(filename=path.name)
        def notebook():
            return str(path)

        @reactive.effect
        @reactive.event(input.notes)
        def explain():
            a, b, c, e, ref = NOTES[code]
            ui.modal_show(
                lesson_notes(
                    code + " · " + title,
                    ui.p(
                        CONTRACT[code]
                        if code in CONTRACT
                        else COMMON
                        if code < "P06"
                        else "The annual gross premium is €1,250. We evaluate expected amounts over one year. No ruin probability is computed."
                    ),
                    ui.h3(a),
                    ui.p(b),
                    ui.div(*(ui.p(f) for f in FORMULAS[code]), class_="equation"),
                    ui.h3(c),
                    ui.p(e),
                    ui.p(ref),
                    ui.p(DISCLAIMER),
                )
            )

    return App(page, server)
