"""Reading sequence, assumptions and two assessments per interactive lesson."""

from ._contract_text import Case

UNIT = {
    "A01": (
        "Renewal arrivals",
        "Replace F02’s exponential clock. How much does a quiet year tell you about the next payment?",
    ),
    "A02": (
        "Phase-type claim sizes",
        "Return to U05’s Poisson clock. Put the phases inside a bill, then take A03 and A04 below.",
    ),
    "A03": (
        "Matrix-exponential claims",
        "Can a signed vector produce exactly the same claims as a Markov chain?",
    ),
    "A04": (
        "Counting renewals by a deadline",
        "Put A02’s phases back into A01’s waiting times. Account for all the missing mass.",
    ),
    "A05": (
        "Counting processes with ordered arrivals",
        "Keep the annual count law fixed. Take V02 and A06 below before switching the direction of cash flow.",
    ),
    "V02": (
        "Reaching a target before ruin",
        "Distinguish a race between exits from staying inside a corridor. Complete A06 below before opening A07.",
    ),
    "A06": (
        "Ordered arrival times",
        "Combine A05 and V02. Condition on the final count and recover both barriers.",
    ),
    "A07": (
        "The dual risk model",
        "Reverse F01’s cash flow. Separate the first possible failure from the density. Download A08 below.",
    ),
    "A08": (
        "Random intensity in the dual model",
        "An investor pools firms. Can one observed failure fraction identify their gain rates?",
    ),
    "A09": (
        "Capital injections",
        "Restore downward insurance claims. Decide which state is needed to price a rescue.",
    ),
}
NAMES = dict(
    zip(
        UNIT,
        (
            "renewal_arrivals",
            "phase_type_claims",
            "matrix_exponential",
            "renewal_counts",
            "ordered_counts",
            "target_before_ruin",
            "ordered_dates",
            "dual_risk",
            "mixed_dual",
            "capital_injections",
        ),
        strict=True,
    )
)
LEVEL = {k: "M1" if k == "A01" else "PhD" if k in ("A08", "A09") else "M2" for k in UNIT}
PRACTICALS = {"A02": ("A03", "A04"), "A05": ("V02", "A06"), "V02": ("A06",), "A07": ("A08",)}
ARRIVALS = {k: v for k, v in UNIT.items() if k not in ("A03", "A04", "A06", "A08")}
MODEL = {
    "A01": "Independent gaps in years. Compare Exp(1) with Erlang(2, rate 2), both of mean one. A quiet spell starts at a renewal.",
    "A02": "A bill starts in stage one. It continues to stage two with probability p. Independent exponential stages each have rate 1+p. The mean bill stays at one.",
    "A03": "Compare the sum of independent exponentials of rates 1 and 2 with a signed diagonal representation. Use Poisson rate 1 and premium 2 per year.",
    "A04": "Start a fresh Erlang(2, rate 2) clock. At year 3 count only completed pairs of phases.",
    "A05": "Condition on three claims in one year. Compare Poisson processes with cumulative means 3t and 3t² for 0 ≤ t ≤ 1.",
    "V02": "Poisson rate 1, independent Exp(1) claims and premium 1.25 per year. Win at b, fail strictly below zero. No deadline.",
    "A06": "Start at 0.6 with premium 1 per year. Each claim costs 1. Stop on a strict exit from [0,1.8] by year 2. Compare Poisson clocks with cumulative means 1.5t and 0.75t².",
    "A07": "Start at 1 and spend 1 per year. Poisson gains have rate 1.5 per year and independent Exp(1) sizes. Stop at zero.",
    "A08": "Start at 1 with cost 1 per year and Exp(1) gains. Draw a permanent Poisson rate per firm, independent of its gains. Stop at zero.",
    "A09": "Start at zero without premiums. Claims and injections are independent Poisson streams of unit amounts. The claim rate is 1 per year. Fail strictly below zero.",
}
MODEL = {k: LEVEL[k] + " · " + v for k, v in MODEL.items()}
AA = "Asmussen and Albrecher (2010), Ruin Probabilities, 2nd ed."
GL = "Goffard and Lefèvre (2018), Duality in ruin problems for ordered risk models, HAL 01398910v2"
READING = {
    "A01": f"Lefèvre, handwritten notes p. 34. {AA}, VI.1, pp. 151–153. The residual-life comparison follows by conditioning.",
    "A02": f"{AA}, IX.1 and IX.3, especially Corollary 3.1. The equal-mean family is a teaching example.",
    "A03": f"{AA}, IX.6, pp. 277 ff. The positivity checks below use explicit scalar densities.",
    "A04": f"{AA}, IX.2 and IX.4. The paired Poisson check follows by grouping exponential stages.",
    "A05": f"{GL}, Definition 2.1 and examples in §2. Lefèvre, pp. 30–31, motivates conditioning in the classical model.",
    "V02": f"{AA}, II.2 p. 24 for the race and XI.3 Theorem 3.2 for the scale ratio. Here zero survives and we use a direct restart argument.",
    "A06": "Goffard, Two-sided exit problems in the ordered risk model, HAL 01528204v1 (2017), Proposition 3, (8). We use the inclusive terminal indicator and strict exits.",
    "A07": f"{GL}, Theorem 3.1 (9) and Corollary 3.2 (20).",
    "A08": f"{GL}, §2 example 3 and Corollary 3.2. The identification exercise is an independent extension.",
    "A09": f"{AA}, II.2 Proposition 2.1 for the embedded walk and VI.2 for signed jumps. Lefèvre p. 34 motivates the renewal extension. The finite race is derived here.",
}
VIEWS = {
    "A01": {
        "quiet": Case(
            "Quiet spell",
            ("Age (months)", 0, 36, 2, 12),
            "The current gap has lasted a months. Look six months ahead. The graph shows the chance of at least one claim.",
            "Under Erlang gaps, give the chance of a claim in the second quarter of this forecast, conditional on none in the first quarter.",
            "Put x = a/12. Compare survival at x+0.5 and x+0.25.",
            "With S(t)=(1+2t) exp(−2t), use 1−S(x+0.5)/S(x+0.25).",
            "Why does the Poisson forecast stay flat while the Erlang forecast increases?",
        ),
        "fatal": Case(
            "First claim",
            ("Opening funds (€)", 0, 1500, 100, 500),
            "Start a fresh gap. Collect 1 per year and pay 2 per claim. The curves show the probability that the first bill ruins the account.",
            "Under Erlang gaps, given that the first claim arrives by year 2, find the probability that it ruins the account.",
            "The first bill is fatal before 2−u, with u in thousands. The conditioning event is larger.",
            "Write F(t)=1−(1+2t) exp(−2t). Divide F(2−u) by F(2).",
            "Why is this only a lower bound for ultimate ruin?",
        ),
    },
    "A02": {
        "stage": Case(
            "Hidden stage",
            ("Continuation (%)", 0, 100, 5, 50),
            "Set p to the selected fraction. Compare P(X>1) with a single Exp(1) bill.",
            "Given X>1, what is the probability of being in stage two at amount 1?",
            "At rate r=1+p, exactly one phase transition must have occurred and the bill must have continued.",
            "The two transient masses are exp(−r) and pr exp(−r). Divide the second by their sum.",
            "Why does a larger continuation probability leave the mean unchanged?",
        ),
        "layer": Case(
            "Excess cost",
            ("Attachment (€)", 0, 3000, 100, 1000),
            "Fix p=0.5. The graph shows survival above attachment d in thousands under the two equal-mean laws.",
            "Given X>d in the two-stage model, compute the expected excess in thousands.",
            "Integrate survival from d to infinity, then divide by survival at d.",
            "With r=1.5, the conditional excess is (1+p+prd)/(r(1+prd)).",
            "Why can the survival curves cross even when the expected excess above d is lower for every d>0?",
        ),
    },
    "A05": {
        "first": Case(
            "First report",
            ("Elapsed months", 1, 11, 1, 6),
            "Use t = months/12. Both curves give the probability that the first report has arrived, given three by year end.",
            "Under the quadratic clock, given at least one by t and three in all, find the chance of exactly one by t.",
            "Each unordered date falls before t with probability t².",
            "Set q=t². Divide 3q(1−q)² by 1−(1−q)³.",
            "Why are the three sorted dates dependent?",
        ),
        "median": Case(
            "Second report",
            ("Elapsed months", 1, 11, 1, 6),
            "The curves give the chance that the second report has arrived by t = months/12, given three this year.",
            "Assume equal prior weights on the clocks. Given three reports and the second by t, find the posterior weight of the quadratic clock.",
            "The annual count likelihood is common. Use a binomial tail under each clock.",
            "For B(q)=3q²−2q³ the posterior is B(t²)/(B(t)+B(t²)).",
            "Would the count alone also cancel if the annual means differed?",
        ),
    },
    "V02": {
        "goal": Case(
            "Target",
            ("Target (€)", 1250, 5000, 250, 3000),
            "Start at 1. Compare winning with the sufficient event that no claim occurs before the target.",
            "Among winners, what fraction experienced a claim before reaching the target?",
            "Use the uninterrupted crossing time (b−1)/1.25 in years.",
            "Divide exp(−(b−1)/1.25) by the win probability and subtract from one.",
            "Why can we restart exactly at b?",
        ),
        "restart": Case(
            "After winning",
            ("Opening funds (€)", 0, 3000, 250, 1000),
            "Fix b=3. Compare winning with avoiding ruin forever. Continue the business after reaching the target.",
            "Among paths eventually ruined, what fraction reached 3 first?",
            "Multiply the win probability by the ultimate risk starting at 3.",
            "For ψ(x)=0.8 exp(−0.2x) use win × ψ(3)/ψ(u).",
            "Why is winning compatible with later failure?",
        ),
    },
    "A07": {
        "runway": Case(
            "First possible exit",
            ("Opening funds (€)", 250, 3000, 250, 1000),
            "Vary initial capital v in thousands. The earliest exit is at v years. Compare the mass there with a slower gain rate of 1.",
            "At rate 1.5, conditional on at least one gain before v, find the chance of exactly one in the original window.",
            "Continue to use the original deadline after the gain.",
            "Use 1.5v exp(−1.5v)/(1−exp(−1.5v)).",
            "Why does the size law drop out of the first atom?",
        ),
        "later": Case(
            "Later exits",
            ("Deadline (months)", 13, 48, 1, 24),
            "Restore v=1. Compare the full failure CDF with the first atom alone at T = months/12.",
            "Find the probability of failure by T conditional on surviving strictly past year 1.",
            "Remove the atom from both the failure event and the original population.",
            "Compute (F(T)−exp(−1.5))/(1−exp(−1.5)).",
            "Why can integrating the density over all time still give less than one minus the atom?",
        ),
    },
    "A09": {
        "race": Case(
            "First failure",
            ("Injections per 10 years", 1, 20, 1, 10),
            "Set annual injection rate r to the selected number divided by ten. Compare failure by year 1 with failure on event one by year 1.",
            "Among failures by year 1, find the fraction occurring exactly on event three.",
            "The first three marks must be injection, claim, claim. Event dates and types separate.",
            "Multiply r/(1+r)³ by P(Poisson(1+r) ≥ 3) and divide by cumulative failure.",
            "Derive the first-hit weight for event 2j+1 and bound the truncation error at event 31.",
        ),
        "memory": Case(
            "Renewal stress",
            ("Age (months)", 0, 36, 2, 12),
            "Fix injection rate 1. Replace claim gaps by Erlang(2, rate 2). Condition on zero funds and elapsed claim age. Plot the probability the next event is a claim.",
            "At this age, given the claim wins the race, what is the posterior probability only one claim phase remained at observation?",
            "Before the race the weights for one and two phases left are 2x and 1, up to scale, for age x in years. Each phase beats injection with probability 2/3.",
            "Normalise 2x(2/3) by 2x(2/3)+(2/3)². Assume only the gap age is observed about its progress.",
            "Disprove a reserve-only kernel. Build a Markov state for visible phases and certify a balance cutoff B.",
        ),
    },
}
DEFENCE = {
    "quiet": "Exp(1) has a constant hazard. For Erlang the hazard 4t/(1+2t) rises as an unobserved first phase becomes more likely to have ended.",
    "fatal": "A later payment can still cause the first deficit. Here the mean cost rate exceeds premium, so ultimate failure is certain.",
    "stage": "The number of stages has mean 1+p. Each stage has mean 1/(1+p). The continuation decision is independent of the first duration.",
    "layer": "Pointwise survival dominance with a strict interval would contradict equal means. Mean excess averages the remaining tail relative to its starting height.",
    "first": "Once the first date exceeds t, so must the other two. Independence applies before sorting.",
    "median": "Different annual means usually give different probabilities of three. Weight each prior by that likelihood before using the date evidence.",
    "goal": "Cash accumulates continuously between downward jumps. The first upward passage has no overshoot, and future Poisson increments are fresh.",
    "restart": "Winning only resolves the first race. From b the insurer still has positive risk ψ(b).",
    "runway": "Every strictly positive gain postpones exhaustion. A gain of size zero would invalidate the no-arrival equivalence.",
    "later": "Mean income exceeds cost. A positive fraction never exhaust their funds. The finite-time law has both a point mass and a continuous part.",
    "race": "Reflect at the first deficit to remove bad bridges. This leaves C(2j,j)/(j+1) nonnegative bridges. Multiply by rʲ/(1+r)^(2j+1) and the probability of at least 2j+1 events by year one. Beyond 31 events the Poisson tail is below 4 × 10⁻²² on this grid.",
    "memory": "At identical funds the next mark depends on age. For visible stages track (balance, stage). Support adds one without resetting the stage. Completing stage two costs one and restarts the clock. From zero, exceeding B needs at least B+1 injections. Their Poisson tail bounds the absolute error.",
}
