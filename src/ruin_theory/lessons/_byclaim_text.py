"""One parent file in I01 and a persistent count process in I02."""

from dataclasses import dataclass

from ._contract_text import Case

BYCLAIMS = UNIT = {
    "I01": (
        "Secondary losses from one event",
        "Start from F04. Link each follow-up bill to its original file.",
    ),
    "I02": (
        "Persistent by-claims with INAR and BINAR",
        "From D01 and I01 to a research seminar. A payment can now generate further payments.",
    ),
}
NAMES = {"I01": "secondary_losses", "I02": "persistent_byclaims"}
LEVEL = {"I01": "M2", "I02": "PhD"}
MODEL = {
    "I01": (
        "M2 · A repair costs 2. A file opens for follow-up with probability 0.6. "
        "An open file has a random number of independent exponential bills of mean 0.5. "
        "The opening decision, bill sizes and potential count are independent."
    ),
    "I02": (
        "PhD seminar · Each new claim produces a first by-claim. Each existing by-claim may recur. "
        "Track the count carried into the next period alongside the reserve."
    ),
}
READING = {
    "I01": (
        "Lefèvre, course notes, p. 34 and Asmussen & Albrecher (2010), XIII.5 for context. "
        "Minier, Loisel & Mamode Khan (2026), Mathematics 14, 4405, §3 considers one delayed bill. "
        "The random batch and the two payment dates here are teaching extensions."
    ),
    "I02": (
        "Minier, Loisel & Mamode Khan (2026), Mathematics 14, 4405, §5.1, Eq. (16) and Lemmas 1–2. "
        "Their arXiv:2611.18704, §8.1.1, Table 1 supplies the simulation benchmark. "
        "For two lines see Minier (2025), Lyon 1 doctoral thesis, §3.3.2, Eqs. (3.7)–(3.9)."
    ),
}
VIEWS = {
    "I01": {
        "batch": Case(
            "File activation",
            ("Mean count × 10", 0, 40, 1, 15),
            "Divide the slider by 10 to obtain m, the mean count given activation. Both counts start at zero.",
            "With Poisson counts, what fraction of files without a secondary payment were activated? Enter a fraction.",
            "A silent file was either inactive or active with zero bills. Condition on this union.",
            "An active Poisson file stays silent with probability exp(−m). Bayes gives 0.6 exp(−m) / [0.4 + 0.6 exp(−m)].",
            "Why does switching to geometric counts leave the mean cost unchanged while hiding more activations when m > 0?",
        ),
        "lag": Case(
            "Payment lag",
            ("Delayed files (%)", 0, 100, 5, 50),
            "Start empty. Four parents per period on average, with independent Poisson arrivals. Fix m = 1.5 and Poisson batches. Independently defer each entire batch by one period with probability d.",
            "Find the covariance between total paid losses in periods 1 and 2, in squared thousands of euros.",
            "Only period 1 parents can affect both totals. For Poisson sums use the raw cross-moment of the two marks.",
            "For batch cost B and delay indicator D the marks are 2 + (1−D)B and DB. Their product is 2DB. Covariance is 4 × 2 × d × 0.45 = 3.6d.",
            "Why does the mean paid per period stabilise immediately after the first period while the payments remain dependent for d > 0?",
        ),
    }
}
DEFENCE = {
    "batch": "The means coincide at 0.6m × 0.5. The geometric zero mass 1/(1+m) exceeds exp(−m) for m > 0.",
    "lag": "Incoming and outgoing batches cancel in expectation once both cohorts exist. The random parent count still links adjacent totals. Periods two steps apart share no cohort.",
}


@dataclass(frozen=True)
class View:
    label: str
    slider: tuple
    instruction: str
    focus: str
    direction: str


VIEWS["I02"] = {
    "memory": View(
        "INAR",
        ("Survival α (%)", 0, 80, 5, 10),
        "Each period brings Poisson(10) new files. Start with Poisson(10) ancestors. Thin each previous count independently with probability α.",
        "The initial pool precedes the first premium. If the arrival rate is unknown, the stationary mean alone cannot identify persistence.",
        "When only totals are available, can repeated files be distinguished from a common shock? Lagged covariances offer evidence under independent innovations.",
    ),
    "spend": View(
        "Prevention",
        ("Spend per period (€)", 0, 6000, 200, 2000),
        "Premium 37, mean bills 2 and 1, Poisson means 10 as before. Set p = spend / 1,000. The illustrative response is α(p) = 0.55 exp(−0.45p).",
        "Positive initial surplus drift may coexist with a long-run deficit. The curve includes unprofitable stress cases.",
        "A ten-period solvency optimum may depend on initial capital. A controlled comparison would reuse potential births and uniform thinning marks across budgets.",
    ),
    "coupling": View(
        "BINAR",
        ("Line 2 to line 1 (%)", 0, 60, 5, 10),
        "Poisson means (5, 7). The rows of A are (0.41, a₁₂) and (0.05, 0.30). Start with independent Poisson counts at the equilibrium means.",
        "Two independent thinnings can select the same parent. The initial means are stationary while the joint law is still changing.",
        "Can aggregate reports identify the direction of transmission? Separate line histories retain information lost by pooling.",
    ),
}
