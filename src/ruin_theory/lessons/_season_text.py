"""One-year calendars followed by an observed Markov environment."""

from ._contract_text import Case
from ._byclaim_text import View

UNIT = {
    "S01": (
        "Periodic and seasonal risk",
        "From F08. Keep the annual number of claims fixed in law. Move the busy season.",
    ),
    "S02": (
        "Time-varying claim size and frequency",
        "Use S01 and D10. Track the arrival times of each bill size. Download S03 and S04 below before S05.",
    ),
    "S03": (
        "Calibrating a storm season",
        "With F03 and S01, reconstruct exposure from complete years and test the fit on a later year.",
    ),
    "S04": (
        "Taking a generator to review dates",
        "From D01. Separate a change of state between reviews from a switch observed at a review.",
    ),
    "S05": (
        "A random risk environment",
        "From D01 and S04. Hold the long-run mix fixed and change the persistence of adverse conditions.",
    ),
}
NAMES = dict(
    zip(
        UNIT,
        (
            "periodic_risk",
            "seasonal_marks",
            "storm_calibration",
            "generator_reviews",
            "random_environment",
        ),
        strict=True,
    )
)
LEVEL = {k: "PhD" if k == "S05" else "M2" for k in UNIT}
PRACTICALS = {"S02": ("S03", "S04")}
SEASONS = {k: v for k, v in UNIT.items() if k not in PRACTICALS["S02"]}
BASE = "Start at zero. Premium accrues continuously at 2 per year. Ruin means a strictly negative reserve at any time up to year end."
MODEL = {
    "S01": "M2 · " + BASE + " Each claim costs 1. One claim is expected per year.",
    "S02": "M2 · " + BASE + " Each claim costs 1 or 2. The expected annual count stays at one.",
    "S03": "M2 · Each jump is one day with a positive aggregate loss. Cap the daily bill before fitting the mark law.",
    "S04": "M2 · A continuous-time chain switches between normal and adverse conditions. Only review dates are observed.",
    "S05": "PhD seminar · Capital 1, premium 1 per review. A bill of 3 occurs with probability 0.10 in normal conditions and 0.60 in adverse conditions. Test for strict deficit at each review, then change state.",
}
AA = "Asmussen & Albrecher, Ruin Probabilities (2010), "
LEF = "Lefèvre, handwritten notes, p. 34 for context. "
READING = {
    "S01": LEF
    + AA
    + "VII.6a, pp. 196–197, (6.1)–(6.2). The two half-years and exact finite-horizon comparison are teaching examples.",
    "S02": LEF
    + AA
    + "VII.6a, (6.1). The two-size experiment uses the lattice crossing construction of D10. Both intensity profiles are illustrative.",
    "S03": "Minier, Valla & Lefèvre, Seasonal prevention and ruin: a problem of optimal allocation calendar, manuscript, §§5.1–5.2, (24)–(25). Synthetic adaptation with a different scale and cap. "
    + AA
    + "VII.6a for context.",
    "S04": AA
    + "VII.1, pp. 165–166. The two-state exponential and hidden-switch calculation are derived here.",
    "S05": LEF
    + AA
    + "VII.1, Example 1.1 and VII.1–5 for context. The discrete review model with Bernoulli losses is a separate seminar construction.",
}
VIEWS = {
    "S01": {
        "elapsed": Case(
            "Within year",
            ("Months elapsed", 0, 12, 1, 9),
            "Start in January. Annualised Poisson rates before and after July are (1.6, 0.4) for Early, (1, 1) for Flat and (0.4, 1.6) for Late.",
            "Under Early, given survival so far, what is the probability of ruin before year end? Enter a fraction.",
            "The event of survival over the year implies survival to the selected date. Use the ratio of survival probabilities.",
            "At time t in years, Early survival is exp(−1.6t) up to midyear and exp(−0.8−z)(1+z) afterwards, where z = 0.4(t−0.5). Subtract year-end survival divided by current survival from one.",
            "Why does the risk of a new failure change abruptly at six months even though cumulative ruin is continuous?",
        ),
        "phase": Case(
            "Start month",
            ("Start month", 1, 12, 1, 4),
            "January is 1. Start on the first day of a model month. High rates apply from January through June in calendar A, and July through December in B. Each month lasts 1/12 year.",
            "In calendar A, among policies with nonnegative final reserve after a full year, what fraction failed earlier?",
            "Continue every path after failure. The final count can be two, even though a survivor can have at most one claim.",
            "Let q = 0.8 − 0.1 min(j−1,13−j) be the first six months’ integrated rate for start month j. Annual survival is exp(−1)(2−q). Terminal solvency has probability 2.5 exp(−1). The fraction is 1−(2−q)/2.5.",
            "Which starting month is most adverse for A? Can averaging over unknown starts justify replacing each policy’s calendar by the flat rate?",
        ),
    },
    "S02": {
        "marks": Case(
            "Move large bills",
            ("Large bills in first half (%)", 0, 100, 5, 80),
            "The two half-years have expected counts 0.6 and 0.4. Of the 0.3 expected large bills per year, fraction x comes early. Compare a fixed 30% large-bill probability and a fully flat calendar.",
            "Given exactly one claim in the year, find the probability that it causes ruin in the selected calendar.",
            "Every early bill is fatal. Only a late bill of size 1 is affordable.",
            "The late unit intensity is 0.4−0.3(1−x) = 0.1+0.3x. Conditional on one annual claim this is its probability of being affordable. Subtract from one.",
            "How can the probability of ruin change if the entire annual aggregate law stays fixed?",
        ),
        "align": Case(
            "Align peaks",
            ("Frequency amplitude (%)", 0, 100, 5, 60),
            "With t in years set w = cos(4πt). Frequency is 1 + aw. Large-bill probability is 0.3 + 0.2w for aligned peaks and 0.3 − 0.2w for opposed peaks.",
            "For aligned peaks, find the probability of no claim in the first half and at least one large claim in the second.",
            "Integrate the product of the rate and mark probability. Each half contains one full cosine cycle.",
            "The late large intensity is 0.15+0.05a since the mean of w² is 1/2. Independence of disjoint intervals gives exp(−0.5)[1−exp(−0.15−0.05a)].",
            "Why does multiplying time averages fail here? Does this experiment keep annual expected loss fixed?",
        ),
    },
    "S05": {
        "start": View(
            "Starting state",
            ("Persistence ρ (%)", 0, 100, 5, 70),
            "ρ is the weight on keeping the state. Otherwise redraw from 75% normal and 25% adverse. The second slider changes the horizon for the entire curve.",
            "The mixture conditions on the initial state once. Persistence changes dependence across years even with the same one-year loss law.",
            "Can two portfolios with identical annual marginal losses require different reserves when underwriting starts in a known adverse state?",
        ),
        "zoom": View(
            "Mixture",
            ("Persistence ρ (%)", 0, 100, 5, 70),
            "Use the stationary initial mix. The vertical scale expands around mixture ruin to isolate the effect of clustering. Independent redraws use ρ = 0.",
            "Only the dependence changes. The annual expected net income remains 0.325 before stopping. The first two horizons give a flat mixture curve.",
            "At review 3 the pattern of an initial zero followed by two bills creates an interior maximum. Which reserve levels preserve this mechanism?",
        ),
        "selection": View(
            "Survivor mix",
            ("Persistence ρ (%)", 0, 100, 5, 70),
            "Start with the stationary mix. Track the next state of surviving policies after the selected review. Compare the joint mass with its conditional share.",
            "The survivor distribution depends on the review rule. Unconditional adverse exposure remains 25%.",
            "How much of an apparent improvement in a surviving portfolio could be explained by earlier failures alone?",
        ),
    },
}
DEFENCE = {
    "elapsed": "Before midyear one claim suffices. Immediately afterwards a surviving path needs two additional claims to fail. The probability of a jump at exactly midyear is zero.",
    "phase": "January maximises q. The annual probability is affine in q here, so a uniform start matches flat annual ruin. That identity need not hold at earlier dates or conditionally on the start.",
    "marks": "The two annual streams have Poisson means 0.7 and 0.3. Moving large bills early leaves more affordable late bills. Timing matters before the final reserve is observed.",
    "align": "The covariance term in the integrated intensity is ±0.1a. The expected annual loss is 1.3 ± 0.1a. Separate averages miss this term.",
}
