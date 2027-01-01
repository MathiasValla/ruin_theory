"""P05–P08. Independent classroom calculations in euros and years.

See SCIENTIFIC_NOTES.md and the four notebooks. P05 uses the compound
geometric identity of Asmussen and Albrecher IV.2. P06–P08 specialize
the seasonal model to two equal intervals with exponential response.
"""

from functools import lru_cache
import math
import numpy as np
from scipy.stats import norm

N = 100_000
SEED = 505
FREE = 500 * math.log(1.6)
SETTINGS = {
    "P05": ("Reserve / x (€)", 0, 20000, 500, 3000),
    "P06": ("First half (€)", 0, 250, 5, 125),
    "P07": ("Budget / cap (€)", 0, 500, 5, 250),
    "P08": ("First half (€)", 0, 250, 5, 125),
}
HEADINGS = {
    "P05": "Claim types",
    "P06": "Fixed budget",
    "P07": "Free budget",
    "P08": "One lag",
}
VIEWS = {
    "P05": ["height", "ruin", "gap"],
    "P06": ["parts", "loss", "saving"],
    "P07": ["trade", "outflow", "cap"],
    "P08": ["timing", "lag", "cash"],
}


def amount(v, hi):
    if not np.isscalar(v) or not np.isfinite(v) or not 0 <= v <= hi:
        raise ValueError(f"Choose an amount between 0 and {hi} euros.")
    return float(v)


@lru_cache(maxsize=1)
def sample():
    """Sorted maxima. O(n log n + n E[K]) time, O(n + sum K) storage."""
    maxima = []
    for seed, (h, light, c) in zip(
        np.random.SeedSequence(SEED).spawn(3),
        [(0.5, 0.5, 1.25), (0.34, 0.5, 1.17), (0.5, 0.34, 1.17)],
        strict=True,
    ):
        rng = np.random.default_rng(seed)
        k = rng.geometric(1 - (h + light) / c, N) - 1
        end = np.cumsum(k)
        heavy = rng.random(end[-1]) < h / (h + light)
        claims = np.empty(len(heavy))
        claims[heavy] = 1.5 * rng.pareto(1.5, heavy.sum())
        claims[~heavy] = rng.exponential(1, (~heavy).sum())
        # Bincount avoids subtracting two potentially large cumulative totals.
        m = np.bincount(np.repeat(np.arange(N), k), weights=claims, minlength=N)
        maxima.append(np.sort(m))
    return maxima


def risk(u):
    """Three independent PK estimates, strict exceedance at each reserve."""
    u = np.asarray(u, dtype=float)
    if np.any(~np.isfinite(u)) or np.any(u < 0):
        raise ValueError("Reserves must be finite and nonnegative.")
    return np.array([(N - m.searchsorted(u, side="right")) / N for m in sample()])


def calendar(first, lag=0):
    """€250 in total. first is an amount, not the annualized rate."""
    x = np.asarray(first, dtype=float)
    if np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 250)) or lag not in (0, 1):
        raise ValueError("Use €0–250 in the first half and lag zero or one.")
    a, b = x / 500, (250 - x) / 500
    if lag:
        a, b = b, a
    return 800 * np.exp(-a), 200 * np.exp(-b)


def spend(b):
    """Best allocation conditional on a budget b up to €500."""
    b = np.asarray(b, dtype=float)
    if np.any(~np.isfinite(b)) or np.any((b < 0) | (b > 500)):
        raise ValueError("Use a budget between €0 and €500.")
    return 800 * np.exp(-b / 500) + 200


def euro(x):
    return f"€{x:,.2f}" if x >= 0 else f"−€{-x:,.2f}"


def experiment(code, mode, v):
    if mode not in VIEWS[code]:
        raise ValueError("Unknown view")
    v = amount(v, SETTINGS[code][2])
    if code == "P05":
        x = np.arange(0, 20001, 100)
        t = x / 1000
        h = (1 + t / 1.5) ** -1.5
        light = np.exp(-t)
        p = risk(t)
        se = np.sqrt(p * (1 - p) / N)
        gap = 100 * (p[2] - p[1])
        half = 100 * norm.ppf(0.975) * np.hypot(*se[1:])
        series = {
            "height": (
                "One equilibrium height · tail (%)",
                {"Lomax": 100 * h, "Exponential": 100 * light},
            ),
            "ruin": (
                "Ultimate ruin (%)",
                {
                    "Target Lomax": 100 * p[1],
                    "Target exp.": 100 * p[2],
                    "Baseline": 100 * p[0],
                },
            ),
            "gap": (
                "Extra risk · percentage points",
                {
                    "Exp. minus Lomax": gap,
                    "Lower 95%": gap - half,
                    "Upper 95%": gap + half,
                },
            ),
        }
        j = int(np.searchsorted(x, v))
        if v != x[j]:
            raise ValueError("Choose a multiple of €100.")
        names = [
            "Target",
            "Annual cost",
            "Claims / yr",
            "Exact ρ",
            "Ruin estimate",
            "MC SE (pp)",
        ]
        rows = [
            [
                name,
                euro(cost),
                euro(loss),
                f"{loss / (1250 - cost):.3%}",
                f"{p[i, j]:.3%}",
                f"{100 * se[i, j]:.3f}",
            ]
            for i, (name, cost, loss) in enumerate(
                [("None", 0, 1000), ("Lomax", 80, 840), ("Exponential", 80, 840)]
            )
        ]
        msg = {
            "height": f"At x = {euro(v)}, the two equilibrium tails are {h[j]:.2%} and {light[j]:.2%}. This is one record increment.",
            "ruin": f"At {euro(v)} the two targeted estimates are {p[1, j]:.3%} and {p[2, j]:.3%}. At zero they share an exact risk of 84/117.",
            "gap": f"At {euro(v)}, the estimated gap is {gap[j]:.3f} pp. Approximate pointwise 95% interval [{gap[j] - half[j]:.3f}, {gap[j] + half[j]:.3f}] pp.",
        }[mode]
        cols = dict(
            capital_or_threshold_eur=x,
            heavy_height=h,
            light_height=light,
            baseline=p[0],
            target_heavy=p[1],
            target_light=p[2],
            se_baseline=se[0],
            se_heavy=se[1],
            se_light=se[2],
            gap_pp=gap,
            half_width_pp=half,
        )
        xlabel = "Threshold x (€)" if mode == "height" else "Opening reserve (€)"
        foot = "Independent samples of 100,000 maxima per policy. SE is a Monte Carlo standard error in percentage points. The same draws are reused across reserves."
        selected = 1
    elif code == "P07":
        x = np.unique(np.r_[np.arange(501), FREE, v])
        L = spend(x)
        actual = np.minimum(x, FREE)
        series = {
            "trade": ("Annual amounts (€)", {"Claims": L, "Spend": x}),
            "outflow": (
                "Claims plus required spend (€)",
                {"Total": L + x, "Free minimum": np.full_like(x, FREE + 700)},
            ),
            "cap": ("Optimal annual spending (€)", {"Spend": actual, "Ceiling": x}),
        }
        names = ["Rule", "Available", "Spent", "Claims", "Outflow", "Unused"]
        rows = []
        for name, cap, b in [
            ("Required", v, v),
            ("Ceiling", v, min(v, FREE)),
            ("Free", None, FREE),
            ("P06 fixed", 250, 250),
        ]:
            rows.append(
                [
                    name,
                    euro(cap) if cap is not None else "Free",
                    euro(b),
                    euro(spend(b)),
                    euro(spend(b) + b),
                    euro(cap - b) if cap is not None else "—",
                ]
            )
        msg = {
            "trade": f"Spending {euro(v)} in the first half leaves {euro(spend(v))} in expected claims. The next euro saves about €{1.6 * np.exp(-v / 500):.3f}.",
            "outflow": f"Requiring {euro(v)} costs {euro(spend(v) + v - FREE - 700)} above the free minimum. The minimizing amount is {euro(FREE)}.",
            "cap": f"A ceiling of {euro(v)} leaves {euro(max(v - FREE, 0))} unused. Only the amount spent reduces premium income.",
        }[mode]
        cols = dict(
            budget_eur=x,
            loss_if_required=L,
            total_if_required=L + x,
            spend_under_ceiling=actual,
            total_under_ceiling=actual + spend(actual),
            unused=x - actual,
        )
        xlabel = "Annual ceiling (€)" if mode == "cap" else "Required annual budget (€)"
        foot = "All optimal spending is in the first half for the displayed range. The free row has no annual constraint. Rates remain capped at one."
        selected = int(mode == "cap")
    else:
        x = np.unique(np.r_[np.arange(251), v])
        a, b = calendar(x)
        d, e = calendar(x, 1)
        if code == "P06":
            series = {
                "parts": ("Expected claims (€)", {"First half": a, "Second half": b}),
                "loss": (
                    "Expected annual claims (€)",
                    {
                        "Total": a + b,
                        "Equal split": np.full_like(x, 1000 * math.exp(-0.25)),
                    },
                ),
                "saving": (
                    "Saving per extra euro (€)",
                    {"First half": a / 500, "Second half": b / 500},
                ),
            }
            names = ["Calendar", "First", "Second", "Rate 1", "Rate 2", "Claims"]
            rows = []
            for name, z in [("Equal", 125), ("Your split", v), ("Minimum", 250)]:
                rows.append(
                    [
                        name,
                        euro(z),
                        euro(250 - z),
                        f"{z / 500:.3f}",
                        f"{(250 - z) / 500:.3f}",
                        euro(sum(calendar(z))),
                    ]
                )
            l1, l2 = calendar(v)
            msg = {
                "parts": f"Splitting €250 into {euro(v)} and {euro(250 - v)} gives annualized rates {v / 500:.2f} and {(250 - v) / 500:.2f}.",
                "loss": f"Your split gives {euro(l1 + l2)} in claims. The minimum saves {euro(1000 * math.exp(-0.25) - sum(calendar(250)))} relative to equal spending.",
                "saving": f"Marginal savings per euro are {l1 / 500:.3f} and {l2 / 500:.3f}. Moving another euro into the first half requires money left in the second.",
            }[mode]
            cols = dict(
                first_eur=x,
                second_eur=250 - x,
                p1=x / 500,
                p2=(250 - x) / 500,
                loss1=a,
                loss2=b,
                loss=a + b,
                benefit1=a / 500,
                benefit2=b / 500,
            )
            foot = "The annual budget is €250. Rates are in €1,000 per year. Each half lasts 0.5 year. Claims are expected annual amounts."
        else:
            series = {
                "timing": (
                    "First half · annualized rates",
                    {"Paid now": x / 500, "Active now": (250 - x) / 500},
                ),
                "lag": (
                    "Expected annual claims (€)",
                    {"Delayed": d + e, "Immediate": a + b},
                ),
                "cash": (
                    "Expected balance change (€)",
                    {"First half": 625 - x - d, "Second half": 625 - (250 - x) - e},
                ),
            }
            names = [
                "With lag",
                "First paid",
                "Second paid",
                "Active rate 1",
                "Claims",
                "First margin",
            ]
            rows = []
            for name, z in [
                ("Naive", 250),
                ("Your split", v),
                ("Equal", 125),
                ("Lead", 0),
            ]:
                y1, y2 = calendar(z, 1)
                rows.append(
                    [
                        name,
                        euro(z),
                        euro(250 - z),
                        f"{(250 - z) / 500:.3f}",
                        euro(y1 + y2),
                        euro(625 - z - y1),
                    ]
                )
            l1, l2 = calendar(v, 1)
            msg = {
                "timing": f"Spend {euro(v)} now. The first half benefits from {euro(250 - v)} paid in the previous year’s second half.",
                "lag": f"With one half-year of delay, your calendar leaves {euro(l1 + l2)} in claims. Move the first-half amount to zero to protect the peak.",
                "cash": f"First-half expected change is €625 − {euro(v)} − {euro(l1)} = {euro(625 - v - l1)}. A negative mean does not establish ruin.",
            }[mode]
            cols = dict(
                first_eur=x,
                second_eur=250 - x,
                active1=(250 - x) / 500,
                active2=x / 500,
                immediate_loss=a + b,
                lagged_loss=d + e,
                first_margin=625 - x - d,
                second_margin=625 - (250 - x) - e,
            )
            foot = "The table assumes a repeating calendar and a one-half-year delay. Premium accrues evenly. Spending is charged when paid."
        xlabel = "First-half spending (€)"
        selected = 1
    title, lines = series[mode]
    return dict(
        x=x,
        title=title,
        lines=lines,
        xlabel=xlabel,
        names=names,
        entries=rows,
        selected=selected,
        msg=msg,
        cols=cols,
        v=v,
        code=code,
        mode=mode,
        foot=foot,
    )


def draw(d, *, compact):
    from html import escape
    from _svg import line, figure, text

    left, right, top, bottom = (54, 333, 32, 237) if compact else (76, 756, 34, 276)
    ys = list(d["lines"].values())
    lo, hi = np.min(ys), np.max(ys)
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    if d["mode"] == "height":
        hi = 100.0
    if lo < 0 and np.min(ys) >= 0:
        lo = 0
    x = d["x"]

    def X(a):
        return np.round(left + (right - left) * a / x[-1], 2)

    def Y(b):
        return np.round(bottom - (bottom - top) * (b - lo) / (hi - lo), 2)

    items = [
        text(left, 17, escape(d["title"]), "axis-title", "start"),
        text((left + right) / 2, bottom + 42, d["xlabel"], "axis-title"),
    ]
    for y in np.linspace(lo, hi, 5):
        label = (
            f"{y:.3f}"
            if hi < 0.6
            else f"{y:.2f}"
            if hi < 6
            else f"{y:.1f}"
            if hi < 120
            else f"{y:.0f}"
        )
        items.extend(
            [
                line(left, Y(y), right, Y(y)),
                text(left - 6, Y(y) + 4, label, anchor="end"),
            ]
        )
    for val in np.linspace(0, x[-1], 6):
        label = f"{val / 1000:g}k" if val >= 1000 else str(round(val))
        items.extend(
            [
                line(X(val), top, X(val), bottom, "grid vertical"),
                text(X(val), bottom + 19, label),
            ]
        )
    if lo < 0 < hi:
        items.append(line(left, Y(0), right, Y(0), "axis-zero"))
    items.append(line(X(d["v"]), top, X(d["v"]), bottom, "threshold"))
    i = np.searchsorted(x, d["v"])
    for j in reversed(range(len(ys))):
        color = ("#008381", "#d22059", "#3e69d2")[j]
        pts = " ".join(f"{a},{b}" for a, b in zip(X(x), Y(ys[j]), strict=True))
        dash = ("none", "7 4", "2 4")[j]
        items.append(
            f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.6" stroke-dasharray="{dash}"/>'
        )
    for j, y in enumerate(ys):
        cls = ("finish-dot", "action", "balance")[j]
        items.append(
            f'<circle cx="{X(x[i])}" cy="{Y(y[i])}" r="{8 - 1.8 * j}" class="{cls}"><title>{escape(list(d["lines"])[j])} · {y[i]:.5f}</title></circle>'
        )
    return figure(items, escape(d["title"] + ". " + d["msg"]), compact)


def download(d):
    import csv
    import io

    stream = io.StringIO()
    out = csv.writer(stream)
    out.writerow(["lesson", "view", "selected", *d["cols"], *d["lines"]])
    for j, row in enumerate(
        zip(*d["cols"].values(), *d["lines"].values(), strict=True)
    ):
        out.writerow([d["code"], d["mode"], int(d["x"][j] == d["v"]), *row])
    return stream.getvalue()
