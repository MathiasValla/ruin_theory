"""Case assumptions and sources for the multiple-portfolio unit."""

from ._contract_text import Case
from ._byclaim_text import View

UNIT = {
    "G01": (
        "Ruin in several dimensions",
        "After D01, apply three failure rules to the same pair of balance sheets.",
    ),
    "G02": (
        "Common shocks",
        "Keep both marginal laws fixed. G01 explains why the sign can depend on the failure rule.",
    ),
    "G03": (
        "Allocating a fixed reserve",
        "Use H06 and G01 to price time in deficit. Continue with the G04 and G05 notebooks below.",
    ),
    "G04": (
        "Dividends and penalties across lines",
        "Combine G01, S05 and V04. Let the financial position of one line alter payments on the other.",
    ),
    "G05": (
        "A numerical check for group dividends",
        "Return to the G04 chain. Isolate time truncation and the lower boundary at fixed mesh.",
    ),
}
NAMES = dict(
    zip(
        UNIT,
        (
            "several_dimensions",
            "common_shocks",
            "reserve_allocation",
            "group_dividends",
            "group_error_bounds",
        ),
        strict=True,
    )
)
LEVEL = dict(zip(UNIT, ("M2", "M2", "PhD", "PhD", "Researcher"), strict=True))
GROUPS = {k: UNIT[k] for k in ("G01", "G02", "G03")}
PRACTICALS = {"G03": ("G04", "G05")}
MODEL = {
    "G01": "M2 · A and B each earn 1 before each review. Independently across lines and dates, each pays 3 with probability 0.3 and zero otherwise. A deficit must be strictly negative.",
    "G02": "M2 · One review. Funds are 1 for A and 2 for B. Each bill costs 1. Independent Poisson counts have means 1−q for A alone, 1−q for B alone and q for both.",
    "G03": "PhD seminar · Split 10 between two lines. Each earns 1 per year and pays exponential claims of mean 1. Poisson rates are 1−R for A and 0.6 for B. Continue both accounts after ruin.",
    "G04": "PhD seminar · Two reserves start at 1 with barriers at 2. A deficit on A stops both accounts. While B is negative, A’s excess premium pays a penalty.",
    "G05": "Research seminar · Bound the expected penalty on A in the G04 lattice model with no lower floor on B. Keep the mesh fixed while moving the floor and extending the horizon.",
}
AA = "Asmussen & Albrecher (2010), Ruin Probabilities, 2nd ed., XIII.9, pp. 435–436, (9.1) and Remark 9.1. "
LEF = "Lefèvre, handwritten notes, p. 34, multirisk extension. "
LOISEL = "S. Loisel (2004), Lyon 1 doctoral thesis, Part II, "
READING = {
    "G01": LEF + AA + "Independent Bernoulli losses and review dates are a teaching adaptation.",
    "G02": LEF
    + AA
    + LOISEL
    + "§§1.2–1.3, pp. 88–90. Compare Picard, Lefèvre & Coulibaly (2003), Multirisks Model and Finite-Time Ruin Probabilities, 5, 337–353, for context. We condition on three Poisson counts directly.",
    "G03": LOISEL
    + "Theorems II.8–II.10 and §§2.4.1–2.4.3, pp. 112–114. See also Loisel (2005), Journal of Applied Probability 42, Differentiation of some functionals of risk processes and optimal reserve allocation. Numerical checks use the thesis formula on p. 113.",
    "G04": LOISEL
    + "§§3.1.3–3.2.2, pp. 122–124 for premium feedback and barrier flows. See Asmussen & Albrecher (2010), XIII.9 and XIV for context. We solve a specified finite chain with lattice claims.",
    "G05": LOISEL
    + "§3.2.2 motivates a finite state space. The stopped-chain comparison and error envelope below are derived for G04 and do not assert a general discretisation rate.",
}
SPLIT = ("A’s share (%)", 0, 100, 1, 37)
VIEWS = {
    "G01": {
        "dates": Case(
            "Failure rules",
            ("Reviews", 1, 10, 1, 5),
            "Start with 1 each. Separate accounts fail on the first deficit. Pooling tests the sum. Simultaneous failure requires both balances below zero at the same review.",
            "Given at least one failure by this date, what is the probability that each line has failed at some point? Allow different dates. Enter a fraction.",
            "Invert the separate survival probability to recover one line’s survival. The two line histories are independent.",
            "If a is separate ruin, one line fails with p = 1−√(1−a). The intersection of the two historical failures has probability p². Divide by a.",
            "Why does observing both failures by the horizon differ from seeing both deficits on the same date?",
        ),
        "split": Case(
            "Capital split",
            ("A’s initial reserve", 0, 4, 1, 1),
            "Split 4 between A and B. Use four reviews. Continue the paths after a deficit to test whether both balances recover by the last review.",
            "Among paths ending with both lines solvent, what fraction breached the separate rule earlier?",
            "At review four a line starting with x can afford floor((x+4)/3) bills. Use two binomial CDFs.",
            "Multiply the two terminal solvency probabilities for x and 4−x to get b. Survival at every review implies terminal solvency. The answer is 1−(1−separate ruin)/b.",
            "Why is pooled ruin invariant to the split even though terminal solvency of both accounts may change?",
        ),
    },
    "G02": {
        "share": Case(
            "Shared events",
            ("Shared intensity (%)", 0, 100, 5, 60),
            "Divide by 100 to get q. The private streams shrink as the shared stream grows. Compare strict deficits under the three G01 rules.",
            "Given that both lines are solvent, what is the probability that one shared event occurred?",
            "Condition on the shared count. It must be zero or one. If it is one, A has no private event and B at most one.",
            "With d = 1−q the numerator is exp(−q−2d) q(1+d). Divide by the probability of separate survival.",
            "How can the probability of any deficit fall while the risk of a pooled deficit rises?",
        ),
        "cutoff": Case(
            "Count cutoff",
            ("Maximum per stream", 1, 9, 1, 2),
            "Fix q = 0.6. Keep counts up to K separately for all three streams, then normalise. The plot contrasts pooled failure under this law with its exact value.",
            "What probability mass was discarded before normalisation? Give the exact omitted mass as a fraction.",
            "The event that every count is retained factors into three Poisson CDFs.",
            "For Poisson CDF F with its mean as subscript, use 1−F₀.₄(K)² F₀.₆(K). The sum of the three upper tails is an upper bound.",
            "Why can the resulting vector distribution sum to one even with a substantial truncation error?",
        ),
    },
    "G03": {
        "area": View(
            "Area cost",
            SPLIT,
            "The second control sets 100R. A higher R lowers A’s claim rate. The cost integrates each negative balance over time and adds the two expectations.",
            "The minimum uses the continuous split. The marker uses whole percentage points of the budget.",
            "What changes if a deficit matters only while the combined reserve stays nonnegative?",
        ),
        "time": View(
            "Time in red",
            SPLIT,
            "Each curve is a marginal benefit in years. Moving one small unit from B to A saves A’s time in red and costs B’s.",
            "At an interior minimum the benefits coincide. At a corner check the feasible one-sided direction.",
            "How would a mandatory minimum capital for B change the active constraints and their shadow prices?",
        ),
        "risk": View(
            "Ruin by line",
            SPLIT,
            "These are ultimate probabilities of a first deficit. The criterion in the first view also accounts for deficit depth and recovery.",
            "A crossing of these curves equalises two probabilities. It need not minimise the integrated cost.",
            "For which adjustment coefficients could both equalities hold at the same interior split?",
        ),
    },
}
DEFENCE = {
    "dates": "Starting at (1,1), bills (3,0), (0,0), (0,3), (0,3) lead to (−1,2), (0,3), (1,1), (2,−1). Both lines have failed but never together.",
    "split": "At each date the sum depends on the budget and total bills alone. Separate constraints retain the entire vector of initial balances.",
    "share": "The marginal failure probabilities are fixed. Greater overlap reduces their union. With funds of 3 a shared event consumes two units, so two such events exhaust the pool.",
    "cutoff": "Conditioning reallocates all omitted mass to the retained outcomes. This can even change the two marginal laws. Check the tail bound before comparing mechanisms.",
}
