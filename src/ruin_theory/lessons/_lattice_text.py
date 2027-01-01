"""Teaching sequence and independent calculation tasks for discrete risk."""

from ._contract_text import Case

UNIT = {
    "D01": (
        "Period-end ruin",
        "After F08 and F10, change the inspection clock. Record first failures separately from closing deficits.",
    ),
    "D02": (
        "Solvent and insolvent balances",
        "Keep D01’s portfolio. Retrieve the D03 grid practical below before D04.",
    ),
    "D03": (
        "Discretizing severity",
        "Prepare a claim grid for D04. Account for the loss beyond its last point.",
    ),
    "D04": (
        "Ruin bounds by rounding claims",
        "Use D03 to enclose a two-review probability. Check it by integration.",
    ),
    "D05": (
        "Interest in discrete time",
        "Accumulate the cash account. Download D06 below before using D07.",
    ),
    "D06": (
        "Pricing a period by the exponential principle",
        "Revisit B01 and price one period from its log moment.",
    ),
    "D07": (
        "Period-dependent bounds",
        "Apply D06 and B02 to three unequal premiums. Test the bound against D01.",
    ),
    "D08": (
        "Dependent periods",
        "Keep D07’s binary losses. Hold each marginal fixed while changing dependence.",
    ),
    "D09": (
        "Integer claims in continuous time",
        "Return to F10. A lattice in money permits continuous inspection.",
    ),
    "D10": (
        "A moving solvency boundary",
        "Pause premium collection. Download D11 below to verify the inventory by a polynomial method.",
    ),
    "D11": (
        "Generalized Appell polynomials",
        "Derive the state polynomials and audit their numerical conditioning.",
    ),
}
NAMES = (
    "period_end",
    "conditional_balances",
    "claim_grid",
    "rounding_bounds",
    "interest_timing",
    "exponential_pricing",
    "period_bounds",
    "dependent_periods",
    "integer_claims",
    "moving_boundary",
    "appell_polynomials",
)
LEVEL = {k: ("M1" if i <= 6 else "M2" if i <= 10 else "PhD") for i, k in enumerate(UNIT, 1)}
COMPANION = {"D02": "D03", "D05": "D06", "D10": "D11"}
LATTICE = {k: v for k, v in UNIT.items() if k not in COMPANION.values()}
DESK = "Start with 1. Each year collect 1 and pay an independent total of 0, 1 or 3 with probabilities 1/2, 1/4 and 1/4. Zero survives."
MODEL = {
    "D01": DESK,
    "D02": DESK + " A failure group contains only new failures at that review.",
    "D03": "One exponential loss of mean 1. The grid begins at zero. Keep the unnormalised mass.",
    "D04": "Two independent exponential annual totals of mean 1. Start with 1 and collect 1.25 each year. Zero survives.",
    "D05": "Start with 1. Collect 1 each year. Pay 2, 1.2 and 0 at successive year ends. Earn the selected effective rate each year. Zero survives.",
    "D06": "One year. Poisson count of mean 1, independent exponential bills of mean 1. Compare a separate Gaussian annual total of mean 1 and variance 2.",
    "D07": "Start with 1. Pay 2 with probability 0.4 each year, otherwise zero. Years are independent. Collect 1 in years one and three. Zero survives.",
    "D08": "Start with 1. Collect 1 in each of three years. Each loss is 2 with chance 0.4, otherwise zero. Zero survives.",
    "D09": "Start at zero. Receive 1 per year continuously and pay unit claims on a Poisson clock of rate 1. Zero survives.",
    "D10": "Pay unit claims at Poisson rate 1 until T = 2.5. Funds before losses start at 0.5, grow by 0.5 a year and pause at 1 for d years before resuming.",
    "D11": "Independent unit claims arrive at Poisson rate 1. Use continuous monitoring and allow equality. The boundary specifies total funds before losses.",
}
MODEL = {k: LEVEL[k] + " · " + v for k, v in MODEL.items()}
C = "Castañer, Claramunt, Gathy, Lefèvre and Mármol, Ruin problems for a discrete time risk model with non-homogeneous conditions, author manuscript"
A = "Asmussen and Albrecher (2010), Ruin Probabilities, 2nd ed."
PL = "Picard and Lefèvre (1997), Scandinavian Actuarial Journal 1997(1), 58–69"
READING = {
    "D01": f"Lefèvre, handwritten course pp. 32–33 and {A}, XVI.1, p. 488 (zero fails there). For the strict deficit recursion see {C}, §2, (2.13)–(2.14).",
    "D02": f"{C}, Corollaries 2.2 and 2.4 and §3 on conditional distributions. Compare Lefèvre pp. 11–12 on the continuous case.",
    "D03": f"{C}, (2.16)–(2.17) for bracketing. See also {A}, XVI.2 on numerical methods, and the package discretize implementation in losses.py. Local moment weights are derived here.",
    "D04": f"{C}, §2, (2.16)–(2.17). The independent integral and cutoff check are classroom derivations.",
    "D05": f"{C}, §1, (1.1)–(1.3). The paper assumes nonnegative rates. The deterministic ledger and negative-rate check are teaching extensions.",
    "D06": f"Lefèvre, handwritten course p. 33. {C}, §4, (4.4)–(4.5) and the normal example. See also {A}, XVI.3, p. 511 on the exponential principle.",
    "D07": f"{C}, Proposition 4.1 and (4.1)–(4.3). Compare Lefèvre pp. 32–33 for the homogeneous case.",
    "D08": f"Lefèvre p. 34 and {A}, XIII for dependence context. Original exchangeable example. The independent-increment proof in Castañer et al., Proposition 4.1, needs a conditional check here.",
    "D09": f"Lefèvre pp. 29–31. Rullière and Loisel, Another look at the Picard-Lefèvre formula for finite-time ruin probabilities, preprint, Theorems 1 and 9. {PL}, §2.",
    "D10": f"{PL}, (1.2)–(1.3), §2. Rullière and Loisel, preprint, §2. The two plateau conventions are a separate package comparison.",
    "D11": f"{PL}, Theorem 2.1, (2.6)–(2.9) and Corollary 3.4. Compare the inventory recursion in Rullière and Loisel, preprint, Theorem 1.",
}
VIEWS = {}
DEFENCE = {}


def _case(code, key, label, slider, instruction, task, hint, solution, defense, answer):
    VIEWS.setdefault(code, {})[key] = Case(
        label, slider, instruction, task, hint, solution, defense
    )
    DEFENCE[key] = answer


_case(
    "D01",
    "review",
    "First failure",
    ("Review n", 2, 7, 1, 3),
    "Keep the original cohort for the two curves. Condition on reaching the start of year n for your calculation.",
    "Among those solvent through n−1, what fraction first fail at n?",
    "Subtract consecutive cumulative risks, then change the denominator.",
    "Divide the increase in cumulative risk by one minus the preceding cumulative risk.",
    "Can the conditional rate fall while cumulative risk rises?",
    "Yes. Only the conditional rate uses the shrinking pool at risk. Each extra date adds a disjoint event to cumulative risk.",
)
_case(
    "D01",
    "tie",
    "Zero balance",
    ("Years", 1, 7, 1, 3),
    "Now a supervisor proposes failure at zero. Apply this only at reviews.",
    "Among paths surviving the strict deficit test, what fraction would the new rule remove?",
    "Every survivor of the new rule survives the original one.",
    "Divide the extra failure probability by the original survival probability.",
    "Why can you implement this change by removing one unit of opening capital?",
    "All balances are integers. A balance at most zero becomes strictly negative after subtracting one. There is no opening review.",
)
_case(
    "D02",
    "repair",
    "Guarantee",
    ("Review n", 3, 9, 1, 4),
    "Pay 1 only when the first deficit occurs at n and exceeds 1. See Notes for the new failure mass.",
    "Compute the expected payment per original policy in €1,000.",
    "The only possible deficits are 1 and 2.",
    "Multiply the new failure mass by one minus the conditional deficit CDF at 1.",
    "Could the guarantee be priced from the conditional median alone?",
    "No. A median of 1 is compatible with several probabilities of deficit 2. Frequency also matters.",
)
_case(
    "D02",
    "resetfund",
    "Top up",
    ("Review n", 2, 8, 1, 3),
    "Among survivors only, top up every balance below 2 to exactly 2.",
    "Find the average transfer per survivor in €1,000.",
    "Count balances at zero twice and balances at one once.",
    "Add the two conditional surplus CDFs at 0 and 1. The first group receives both units.",
    "Should you pay this amount for every initial policy?",
    "No. Multiply by survival through n. A policy that failed and recovered has already left the account.",
)
_case(
    "D04",
    "refine",
    "Grid width",
    ("Subdivisions per unit", 1, 16, 1, 4),
    "Use step 1/m for the displayed number m. Use the two risk curves. Use the midpoint of the two risks.",
    "What is the largest absolute probability error certified by this interval for its midpoint?",
    "Find the distance to the more distant endpoint.",
    "The midpoint is equidistant from both endpoints. Half the interval width is a deterministic guarantee.",
    "Must every successive row improve the enclosure?",
    "No. Dividing a unit into m and m+1 pieces usually gives non-nested grids. Doubling m gives nested grids and a pathwise improvement.",
)
_case(
    "D04",
    "benchmark",
    "Integral check",
    ("Opening funds (€)", 0, 3000, 250, 1000),
    "Replace opening capital by the slider amount. Keep step 0.25 and the same two independent losses.",
    "Calculate the exact two-review failure probability for the unrounded law.",
    "With funds a and b at the reviews, integrate the chance of a second failure over first payments from 0 to a.",
    "First failure has probability exp(−a). The second contributes a exp(−b), with a = u + 1.25 and b = a + 1.25.",
    "Why is the missing tail harmless only with an adequate cutoff?",
    "If even a rounded-down omitted payment beats every possible boundary it kills every surviving path. A smaller cutoff could remove solvent paths.",
)
_case(
    "D05",
    "accrue",
    "Timing",
    ("Annual rate (%)", 0, 20, 1, 10),
    "Compare second closing balances. Continue the arithmetic even after failure.",
    "Find the year-two closing balance if each premium arrives halfway through its year, in €1,000.",
    "Use a half-year factor twice, once in each period.",
    "Put a = 1 + i. The answer is (a + √a − 2)a + √a − 1.2.",
    "Why is the midpoint balance bracketed here?",
    "Every premium accumulates for more time than under end receipt and less than under beginning receipt. The rate is nonnegative.",
)
_case(
    "D05",
    "buffer",
    "Capital injection",
    ("Annual rate (%)", 0, 20, 1, 6),
    "Collect at year end. Compare unrestricted discounted balances before support.",
    "What is the least extra opening capital needed to survive every review in €1,000?",
    "An opening injection adds the same amount to each discounted balance.",
    "Take the positive part of minus the smallest discounted balance across all three dates.",
    "Does a positive third balance certify survival?",
    "No. At zero interest the balances are 0, −0.2 and 0.8. The second review already triggers the event.",
)
_case(
    "D07",
    "premium",
    "Weak year",
    ("Year-two premium (€)", 700, 1500, 50, 900),
    "The two curves use all three years. The package returns one when a required root is absent. See Notes for the local exponents.",
    "Add a fourth independent year with the same loss law and premium 0.85. Find the least total premium increase in €1,000 across all four years to certify exponent 0.3. No cuts allowed.",
    "Use D06 to invert the moment inequality for each individual receipt.",
    "Each receipt must reach p = log(0.6 + 0.4 exp(0.6))/0.3. The two full premiums suffice. Add p − 0.85 and the positive part of p minus the selected premium.",
    "Which hypothesis fails at a premium of 0.8?",
    "The period drift vanishes. Strict convexity leaves no positive root. This case is outside the positive-loading proposition.",
)
_case(
    "D07",
    "capital",
    "Certification",
    ("Capital (€)", 0, 4000, 250, 1000),
    "Fix the middle premium at 0.9. The one-year root is log(1.5). Find the smaller positive root from Notes or solve the equation.",
    "How many extra €250 blocks does the three-year bound require to certify at most 50% risk?",
    "First solve the continuous inequality, then round the shortfall up.",
    "Use max(0, ceil(4(log(2)/R − u))) with the minimum period root R and u in thousands.",
    "Could a normal root simply replace R in the guarantee?",
    "No. Check every original exponential moment at the proposed root. Matching the first two moments cannot certify the required inequality.",
)
_case(
    "D08",
    "cluster",
    "Shared shock",
    ("Common regime (%)", 0, 100, 5, 50),
    "With probability w use one shared Bernoulli(0.4) for all years. Otherwise draw independently. K counts high years.",
    "Compute Var(K), measured in squared counts.",
    "Each pair has covariance 0.24w.",
    "Sum three marginal variances and twice three covariances. This gives 0.72 + 1.44w.",
    "Why does this change risk with unchanged annual laws?",
    "Ruin occurs exactly when the first two losses are high. Their joint chance changes with the covariance.",
)
_case(
    "D08",
    "spread",
    "Dispersed years",
    ("Balanced regime (%)", 0, 100, 5, 50),
    "With probability w take K = 1 or 2 with chances 0.8 and 0.2, otherwise use independent years. Given K, choose the positions uniformly.",
    "Given a high first loss, calculate the chance of a high second loss.",
    "Condition on the first high year, whose probability remains 0.4.",
    "Divide (1−w)0.16 + w(0.2/3) by 0.4. Only one of the three pairs puts both hits first.",
    "Does exchangeability justify multiplying marginal probabilities?",
    "No. It makes configurations equally likely given the count. Only the binomial count here restores the independent joint law.",
)
_case(
    "D09",
    "clock",
    "Review bias",
    ("Deadline (years)", 2, 9, 1, 3),
    "Compare annual reviews with continuous monitoring of exactly the same paths.",
    "Among continuous failures, what fraction escapes all annual reviews?",
    "Every annual failure is also a continuous failure.",
    "Divide the risk difference by continuous risk. A strict deficit can disappear before an annual close.",
    "Why do the inventory dates also fall on integers here?",
    "Income reaches the next integer at each year end. Check just before the new level becomes safe. Annual reviews accept equality at the new level.",
)
_case(
    "D09",
    "ballot",
    "Zero reserve",
    ("Rate per 100 years", 40, 160, 10, 100),
    "Change the claim rate to the selected value divided by 100. Fix T = 3 and c = 1.",
    "Given continuous survival, find the chance of exactly one claim by year three.",
    "Condition on the Poisson count. For one claim its date must be at least one.",
    "Set m = 3λ. Cancel the Poisson zero mass from numerator and denominator to get (2m/3)/(1 + 2m/3 + m²/6).",
    "Why is the survival contribution from three claims zero?",
    "The third would have to arrive exactly at the deadline or later. Conditional arrival dates have continuous laws.",
)
_case(
    "D10",
    "flat",
    "Equality",
    ("Pause (months)", 0, 12, 1, 6),
    "Let d be the pause in years. Compare failure below zero with failure at or below zero.",
    "Allow the Poisson rate to vary over all positive values. What is the largest possible probability gap between the rules for this pause?",
    "Exactly one arrival must fall in the plateau and none elsewhere. Optimise that probability over the rate.",
    "The gap is λd exp(−2.5λ). Its maximum is d/(2.5e) at λ = 0.4. For a zero pause every rate gives zero.",
    "Why can deterministic equality affect a continuous Poisson clock?",
    "The plateau lasts for a positive interval. A single isolated equality date would have arrival probability zero.",
)
_case(
    "D10",
    "slope",
    "Faster clock",
    ("Rate per 100 years", 40, 160, 10, 100),
    "Fix a six-month pause. Set λ to the selected rate divided by 100. For the stricter rule a unit is safe only after time 1.5.",
    "Find the derivative of stricter-rule ruin risk with respect to λ at this rate.",
    "Only zero arrivals or one sufficiently late arrival can survive.",
    "Differentiate 1 − exp(−2.5λ)(1 + λ). The result is exp(−2.5λ)(1.5 + 2.5λ).",
    "Does the derivative have to be positive?",
    "Yes here. Adding arrivals by independent superposition can only increase risk, and the explicit derivative is strictly positive.",
)
