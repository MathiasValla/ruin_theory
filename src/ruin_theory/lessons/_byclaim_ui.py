"""I01 guided calculation and I02 research seminar."""

from shiny import ui

from . import _byclaim_text as unit, _byclaim_cases as cases
from ._numeric_ui import numeric_lesson


def notes(mode, value):
    if mode in unit.VIEWS["I01"]:
        return [
            ui.p(
                "Conditional on activation, the count PGFs are exp[m(z−1)] and 1/[1+m(1−z)]. Mix each with a point mass 0.4 at zero. The primary cost enters the account once."
            ),
            ui.p(
                "The package generates a total per parent. The time split is our own extension. At the end of period 1 the difference between incurred and paid losses is the outstanding batch cost."
            ),
        ]
    return [
        ui.h3("Count dynamics"),
        ui.p(
            "Mₖ = α ∘ Mₖ₋₁ + Nₖ. A fresh independent Bernoulli mark is drawn for each previous file. Nₖ counts both the primary files and their first by-claims. With γ₀ = 10, γₖ = 10 + α γₖ₋₁. For α < 1 the limiting mean is 10/(1−α)."
        ),
        ui.h3("Net income"),
        ui.p(
            "Gross premium less prevention and mean losses gives 37 − p − 20 − γₖ. The initial mean lies below the limiting mean. A positive limiting margin meets the uniform condition of Lemma 2 in this design. No finite-horizon optimum follows."
        ),
        ui.h3("Two lines"),
        ui.p(
            "Rows index destinations. Poisson innovations are independent across lines and time. Conditional on the counts, every edge uses fresh independent thinnings. At fixed mean m = λ + Am the covariance update is AΣAᵀ plus diagonal noise with entries λᵢ + Σⱼ aᵢⱼ(1−aᵢⱼ)mⱼ. Spectral radius below one ensures convergence."
        ),
        ui.p(
            "The package pools the two lines. Separate reserves are needed to record first failure of either line. See the notebook for three events on the same histories."
        ),
    ]


def commentary(mode, value):
    first, *middle, limit = cases.row(mode, value)
    if mode == "memory":
        detail = f"At this α the mean family size including the first by-claim is {1 / (1 - value / 100):.3f}. Long-run expected income at premium 37 is {17 - limit:+.3f} per period."
    elif mode == "spend":
        detail = f"Mean income changes from {first:+.3f} in period 1 to {middle[0]:+.3f} in period 10. The uniform margin is {limit:+.3f}."
    else:
        mean, *_ = cases.joint_moments(value / 100)
        detail = f"Means stay at ({mean[0]:.3f}, {mean[1]:.3f}). Covariance starts at zero and rises to {first:.4f} after one review. At review 2 the first line’s variance exceeds its mean by {2 * 0.41 * (value / 100) * first:.4f}."
    return ui.TagList(
        ui.div("Research note", class_="kicker"),
        ui.p(detail, style="margin:10px 0"),
        ui.strong("Open direction"),
        ui.p(unit.VIEWS["I02"][mode].direction),
    )


def evidence():
    prob, lo, hi, last = cases.benchmark()
    return ui.tags.section(
        ui.h2("A fixed replication benchmark"),
        ui.p(
            "This comparison holds α at 0.10 and p at zero throughout. Initial capital 10, premium 37, Poisson means 10, exponential rates 0.5 and 1. Observe strict deficit after each of ten periods."
        ),
        ui.p(
            ui.strong(f"Estimate {prob:.6f} · 99% Wilson interval [{lo:.6f}, {hi:.6f}]. "),
            f"The preprint reports 0.244. With 200,000 histories and seed 2206, {last:.3%} of histories first cross at review 10. Omitting that review misses every one of them.",
        ),
        ui.p(
            ui.a(
                "Minier, Loisel & Mamode Khan · Mathematics (2026), §5.1",
                href="https://doi.org/10.3390/math14234405",
                target="_blank",
            ),
            " · Model with prevention",
        ),
        ui.p(
            ui.a(
                "Companion preprint · Table 1",
                href="https://arxiv.org/abs/2611.18704",
                target="_blank",
            ),
            " · Ten-period estimates",
        ),
        ui.p(
            "The two-line case follows Minier’s 2025 thesis, §3.3.2. The prevention response and moment comparisons are illustrative."
        ),
        class_="panel practice",
        style="margin-top:20px",
    )


def lesson(code, notebook_path):
    seminar = code == "I02"
    return numeric_lesson(
        code,
        notebook_path,
        unit=unit,
        grid=cases.grid,
        target=None if seminar else cases.target,
        supplement=notes,
        research=commentary if seminar else None,
        extra=evidence() if seminar else None,
        context="Synthetic accounts. Amounts in thousands of euros. Probability columns in the CSV are fractions. Each view fixes its own parameters.",
    )
