"""P09–P12. Reproducible benchmarks. See the notebooks and SCIENTIFIC_NOTES.md.

Money is in thousands in risk models. The interface and the finite allocation
recursion use euro amounts. Each half-year costs 500 times its annualized rate.
"""

from functools import lru_cache
import math
import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

SETTINGS = {
    "P09": ("Opening capital (€)", 0, 5000, 100, 1000),
    "P10": ("First half (€)", 0, 250, 5, 125),
    "P11": ("First half (€)", 0, 500, 5, 250),
    "P12": ("First half (€)", 0, 250, 5, 125),
}
HEADINGS = {
    "P09": "One year",
    "P10": "Two criteria",
    "P11": "Two years",
    "P12": "Tail risk",
}
VIEWS = {
    "P09": ["high", "gain", "phase"],
    "P10": ["same", "claims", "root"],
    "P11": ["future", "plan", "error"],
    "P12": ["pressure", "scale", "jump"],
}


def paired_maxima(phase=0, n=200_000, seed=909):
    """Simulate both one-year maxima on common Poisson candidate events.

    Rows are equal spending and the P06 loss minimum. No discretization of time.
    """
    if phase not in (0, 1) or type(n) is not int or n < 2:
        raise ValueError("Choose starting half 0 or 1 and at least two paths.")
    rng = np.random.default_rng(seed)
    losses = np.zeros((2, n))
    peaks = np.zeros_like(losses)
    for i in (phase, 1 - phase):
        rates = np.array([0.25, (0.5, 0.0)[i]])
        counts = rng.poisson((0.8, 0.2)[i], size=n)
        # Within each count stratum, sort uniform event times on the half-year.
        for k in range(1, int(counts.max()) + 1):
            ids = np.flatnonzero(counts == k)
            t = np.sort(rng.uniform(0, 0.5, (ids.size, k)), axis=1)
            y = rng.exponential(1, t.shape)
            z = rng.random(t.shape)
            for j, p in enumerate(rates):
                cum = np.cumsum(y * (z < np.exp(-p)), axis=1)
                m = losses[j, ids] + np.max(cum - (1.25 - p) * t, axis=1)
                peaks[j, ids] = np.maximum(peaks[j, ids], m)
                losses[j, ids] += cum[:, -1]
        losses -= 0.5 * (1.25 - rates[:, None])
    return peaks


def paired_curve(peaks, u):
    """Get paired gain and sample SE via intersection counts."""
    n = peaks.shape[1]

    def tail(x):
        return (n - np.searchsorted(np.sort(x), u, side="right")) / n

    eq, opt = map(tail, peaks)
    both = tail(peaks.min(axis=0))
    gain = eq - opt
    se = np.sqrt(np.maximum(eq + opt - 2 * both - gain**2, 0) / (n - 1))
    return eq, opt, gain, se


@lru_cache(maxsize=1)
def trials():
    x = np.arange(0, 5001, 25)
    return x, *(paired_curve(paired_maxima(i, seed=909 + i), x / 1000) for i in (0, 1))


def allocation(x, budget=250):
    """Convert actual first-half euros to both annualized rates."""
    x = np.asarray(x, float)
    if not np.all(np.isfinite(x)) or np.any((x < 0) | (x > budget)):
        raise ValueError("Amount outside the budget.")
    return x / 500, (budget - x) / 500


def annual(x):
    """P10. Seasonal exponential means 0.75 and 2, yearly net income 1."""
    p, q = allocation(x)
    a = 0.6 * np.exp(-p)
    b = 0.4 * np.exp(-q)
    # (1-.75r)(1-2r)-a(1-2r)-b(1-.75r) = 0.
    s = 2.75 - 2 * a - 0.75 * b
    c = 1 - a - b
    root = 2 * c / (s + np.sqrt(s * s - 6 * c))
    return a + b, root


def root_policy():
    """Solve the convex inner allocation and monotone outer root."""

    def best(r):
        return np.clip(125 + 250 * np.log(1.5 * (1 - 2 * r) / (1 - 0.75 * r)), 0, 250)

    def score(r):
        p, q = allocation(best(r))
        return 0.6 * np.exp(-p) / (1 - 0.75 * r) + 0.4 * np.exp(-q) / (1 - 2 * r) - 1

    return float(best(brentq(score, 0, 0.5 - 1e-10)))


WEIGHTS = (600, 150, 1000, 250)


def backward(step=1, weights=WEIGHTS):
    """Minimize two-year claims on a uniform euro grid. Return values and choices."""
    if type(step) is not int or step <= 0 or 500 % step:
        raise ValueError("The positive euro step must divide 500.")
    w = np.asarray(weights, float)
    if w.shape != (4,) or not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("Specify four strictly positive expected losses.")
    grid = np.arange(0, 501, step)
    V = np.zeros((5, len(grid)))
    take = np.zeros((4, len(grid)), int)
    for t in reversed(range(4)):
        loss = w[t] * np.exp(-grid / 500)
        for j in range(len(grid)):
            score = loss[: j + 1] + V[t + 1, j::-1]
            k = int(np.argmin(score))
            take[t, j] = grid[k]
            V[t, j] = score[k]
    return grid, V, take


def schedule(take, first=None):
    """Trace the minimum-cost continuation, optionally fixing the first debit."""
    step = 500 // (take.shape[1] - 1)
    if first is not None and (not 0 <= first <= 500 or first % step):
        raise ValueError("Use a feasible grid amount.")
    b = 500
    costs = []
    for t in range(4):
        z = int(first if t == 0 and first is not None else take[t, b // step])
        costs.append(z)
        b -= z
    return np.array(costs)


@lru_cache(maxsize=1)
def plans():
    x, V, take = backward()
    now = 600 * np.exp(-x / 500)
    future = V[1, ::-1]
    return x, V, take, now, future


def heavy(x, k):
    """P12. alpha=1/2. k=1 for frequency or 1/2 for severity.

    Return annual tail constant, leading mean-time term and the separate
    continuous-time one-big-jump integral over one year, high season first.
    """
    if k not in (1, 0.5):
        raise ValueError("Use frequency (1) or severity (0.5).")
    p, q = allocation(x)
    a = 0.12 * np.exp(-k * p)
    b = 0.08 * np.exp(-k * q)
    C = a + b
    mid = 100 + 0.5 * (25.25 - p)
    integral = 2 * a / (10 + np.sqrt(mid)) + 2 * b / (np.sqrt(mid) + np.sqrt(125))
    return C, 25 / (np.pi * C**2), integral


def tail_choice(k):
    if k not in (1, 0.5):
        raise ValueError("Choose an available mechanism.")
    return min(250.0, 125 + 250 * math.log(1.5) / k)


def money(x):
    return f"€{x:,.2f}"


def experiment(code, mode, v):
    """One chart and its full-precision export use a shared grid."""
    if code not in VIEWS or mode not in VIEWS[code]:
        raise ValueError("Unknown prevention experiment.")
    _, low, high, step, _ = SETTINGS[code]
    if not np.isscalar(v) or not np.isfinite(v) or not low <= v <= high or v % step:
        raise ValueError("Choose a displayed slider amount.")
    v = int(v)
    xlabel = "First-half spending (€)"
    if code == "P09":
        x, high_start, low_start = trials()
        xlabel = "Opening capital (€)"
        eq, opt, g, se = high_start
        half = norm.ppf(0.975) * se
        j = int(np.searchsorted(x, v))
        series = {
            "high": (
                "One-year ruin · high start (%)",
                {"Equal": 100 * eq, "P06 minimum loss": 100 * opt},
            ),
            "gain": (
                "Paired gain · high start (pp)",
                {
                    "Gain": 100 * g,
                    "Lower 95%": 100 * (g - half),
                    "Upper 95%": 100 * (g + half),
                },
            ),
            "phase": (
                "Ruin · P06 policy (%)",
                {"High start": 100 * opt, "Low start": 100 * low_start[1]},
            ),
        }
        names = [
            "Start",
            "Equal",
            "P06 policy",
            "Gain (pp)",
            "Paired SE (pp)",
            "95% interval (pp)",
        ]
        rows = []
        cols = {"capital_eur": x}
        for start, (a, b, c, s) in zip(
            ["High", "Low"], [high_start, low_start], strict=True
        ):
            z = norm.ppf(0.975) * s
            rows.append(
                [
                    start,
                    f"{a[j]:.3%}",
                    f"{b[j]:.3%}",
                    f"{100 * c[j]:.3f}",
                    f"{100 * s[j]:.3f}",
                    f"[{100 * (c[j] - z[j]):.3f}, {100 * (c[j] + z[j]):.3f}]",
                ]
            )
            for name, y in zip(
                ["equal", "p06", "gain", "se", "low95", "high95"],
                [a, b, c, s, c - z, c + z],
                strict=True,
            ):
                cols[start.lower() + "_" + name] = y
        msg = {
            "high": f"Start with {money(v)} before the busy half. Equal spending gives {eq[j]:.3%} estimated risk and the P06 calendar gives {opt[j]:.3%}.",
            "gain": f"Equal minus P06 is {100 * g[j]:.3f} percentage points. The approximate pointwise 95% margin is ±{100 * half[j]:.3f} pp.",
            "phase": f"With P06 spending, starting before the quieter half gives {low_start[1][j]:.3%} estimated risk. Both starts cover one whole cycle.",
        }[mode]
        foot = "200,000 paired histories per phase. Risk means first passage below zero within one year. Positive gain favours P06. The two starting phases use independent samples."
        selected = None if mode == "phase" else 0
    elif code == "P10":
        ml = 125 + 250 * math.log(1.5)
        mr = root_policy()
        x = np.unique(np.r_[np.arange(251), ml, mr])
        p, q = allocation(x)
        homogeneous = 1 - 0.8 * np.exp(-p) - 0.2 * np.exp(-q)
        loss, r = annual(x)
        series = {
            "same": ("Common law · κ per €1,000", {"Mean €1,000": homogeneous}),
            "claims": ("Different laws · claims (€)", {"Annual loss": 1000 * loss}),
            "root": ("Different laws · κ per €1,000", {"Annual root": r}),
        }
        cols = dict(
            first_eur=x,
            second_eur=250 - x,
            common_loss_eur=1000 * (1 - homogeneous),
            common_kappa=homogeneous,
            seasonal_loss_eur=1000 * loss,
            seasonal_kappa=r,
        )
        names = ["Policy", "First", "Second", "Common κ", "Seasonal loss", "Seasonal κ"]
        rows = []
        for name, z in [
            ("P06", 250),
            ("Your split", v),
            ("Min seasonal loss", ml),
            ("Max seasonal κ", mr),
        ]:
            j = np.searchsorted(x, z)
            rows.append(
                [
                    name,
                    money(z),
                    money(250 - z),
                    f"{homogeneous[j]:.6f}",
                    money(1000 * loss[j]),
                    f"{r[j]:.6f}",
                ]
            )
        msg = {
            "same": "With a common unit mean, κ equals one minus annual expected claims in thousands. The P06 corner wins again.",
            "claims": f"Average payments now differ by season. Expected claims are lowest at {money(ml)} in the first half.",
            "root": f"The highest annual root occurs at {money(mr)} in the first half. The larger payments in the second half receive more weight.",
        }[mode]
        foot = "Common means are €1,000 in both halves. Seasonal means are €750 and €2,000. Both settings start at €1,000 annual expected cost. κ is per €1,000."
        selected = 1
    elif code == "P11":
        x, V, take, now, future = plans()
        total = now + future
        repeat = np.array([250, 0, 250, 0])
        equal = np.array([125] * 4)

        def loss(z):
            return np.dot(WEIGHTS, np.exp(-np.asarray(z) / 500))

        repeated = loss(repeat)
        series = {
            "future": (
                "Expected claims (€)",
                {"First half": now, "Best continuation": future},
            ),
            "plan": (
                "Two-year expected claims (€)",
                {
                    "Best continuation incl. first": total,
                    "Repeat P06": np.full_like(total, repeated),
                },
            ),
            "error": (
                "Extra cost vs grid minimum (€)",
                {
                    "Your choice": total - V[0, -1],
                    "Repeat P06": np.full_like(total, repeated - V[0, -1]),
                },
            ),
        }
        names = ["Plan", "Y1 high", "Y1 low", "Y2 high", "Y2 low", "Claims"]
        rows = []
        for name, z in [
            ("Equal", equal),
            ("Repeat P06", repeat),
            ("Your start", schedule(take, v)),
            ("€1 grid", schedule(take)),
        ]:
            rows.append([name, *map(money, z), money(loss(z))])
        cols = dict(
            first_eur=x,
            saved_eur=500 - x,
            now_eur=now,
            future_eur=future,
            total_eur=total,
            excess_eur=total - V[0, -1],
            repeat_eur=np.full_like(total, repeated),
        )
        xlabel = "Year 1 · first-half spending (€)"
        msg = {
            "future": f"After paying {money(v)} there is {money(500 - v)} left for three halves. Their smallest expected cost on the grid is {money(future[v])}.",
            "plan": f"The best first debit on a €1 grid is {money(take[0, -1])}. The second year has the larger peak. Read all four debits below.",
            "error": f"Your start adds {money(total[v] - V[0, -1])} to the grid minimum. Repeating P06 adds {money(repeated - V[0, -1])}.",
        }[mode]
        selected = 2
        foot = "The €500 budget spans two years. Later choices are optimized after the selected first debit. The slider moves in €5 steps. The solver uses €1 steps."
    else:
        mf, ms = tail_choice(1), tail_choice(0.5)
        x = np.unique(np.r_[np.arange(251), mf, ms])
        cf, tf, hf = heavy(x, 1)
        cs, ts, hs = heavy(x, 0.5)
        series = {
            "pressure": ("Annual tail constant C", {"Frequency": cf, "Severity": cs}),
            "scale": ("Leading mean time (years)", {"Frequency": tf, "Severity": ts}),
            "jump": (
                "One-jump heuristic · 1 year (%)",
                {"Frequency": 100 * hf, "Severity": 100 * hs},
            ),
        }
        names = ["Mechanism", "First", "Second", "C", "Scale (yr)", "Heuristic"]
        rows = []
        for name, z, k in [
            ("Frequency", v, 1),
            ("Severity", v, 0.5),
            ("Min C · freq.", mf, 1),
            ("Min C · sev.", ms, 0.5),
        ]:
            C, T, H = heavy(z, k)
            rows.append(
                [name, money(z), money(250 - z), f"{C:.6f}", f"{T:.2f}", f"{H:.4%}"]
            )
        cols = dict(
            first_eur=x,
            second_eur=250 - x,
            frequency_C=cf,
            severity_C=cs,
            frequency_years=tf,
            severity_years=ts,
            frequency_heuristic=hf,
            severity_heuristic=hs,
        )
        msg = {
            "pressure": f"At the same cost, frequency control minimizes C at {money(mf)} in the first half. Severity control selects {money(ms)}.",
            "scale": "For index ½, the leading term is 25 divided by πC². This large-capacity calculation concerns annual observations. Ultimate ruin remains certain.",
            "jump": "A separate continuous-time heuristic starts before the high season with €100,000. It ignores the erosion of the reserve by earlier claims.",
        }[mode]
        foot = "Infinite mean. The annual time scale is asymptotic. The final column is a one-year heuristic, not a simulated or exact probability. Both controls cost €250."
        selected = None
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
