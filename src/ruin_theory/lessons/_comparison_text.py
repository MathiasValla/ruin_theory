"""Questions for B01–B05. All comparisons use synthetic portfolios."""

from ._ultimate_text import BOOK, View

COMPARISONS = {
    "B01": (
        "The adjustment coefficient",
        "Return to F06 and U03. Keep the 25% loading. Which positive rate can describe a lifetime tail?",
    ),
    "B02": (
        "Lundberg’s inequality",
        "Use B01’s exponential model. Revisit U04’s 10% ceiling with a sufficient capital rule.",
    ),
    "B03": (
        "The Cramér–Lundberg approximation",
        "Compare B02’s exponential account with U05’s two groups. Separate a bound from an equivalent.",
    ),
    "B04": (
        "Ordering risks with identical means",
        "Set aside the exponential laws. Return to F04’s two bills, keeping the rate and premium of U03.",
    ),
    "B05": (
        "Four insurers with the same expected surplus",
        "Restore F08’s deadline. Keep the mean, premium, frequency and opening reserve identical across four insurers.",
    ),
}
PROMPT = {
    "B01": "When does a positive adjustment root exist? Start with exponential payments of mean €1,000 and one arrival per year on average.",
    "B02": "How much extra capital does a guarantee require here? Keep mean claims of €1,000 per year and premium of €1,250.",
    "B03": "How accurate is the leading exponential term? Keep €1,250 in annual premium and €1,000 in expected payments.",
    "B04": "Can we rank lifetime risk at every reserve? Compare a €1,000 bill with equally likely €500 and €1,500 bills.",
    "B05": "Can equal expected balances hide different ruin risks? Follow matched histories and count the first strict deficit by the deadline.",
}
READING = {
    "B01": "Claude Lefèvre, handwritten course, pp. 13–16 and 18. "
    + BOOK
    + "IV.5 (5.1), Example 5.1 and IV.6.",
    "B02": "Claude Lefèvre, handwritten course, pp. 14–17. "
    + BOOK
    + "IV.5, Theorem 5.2. The capital grid is a classroom constraint.",
    "B03": "Claude Lefèvre, handwritten course, pp. 14–16. "
    + BOOK
    + "IV.5, Theorem 5.3 (5.5) and Example 5.4. The mixture is the U05 example.",
    "B04": "Claude Lefèvre, handwritten course, pp. 21–25. "
    + BOOK
    + "IV.8, Proposition 8.2 and Corollary 8.4. The coupled experiment uses IV.2 and XV.2.",
    "B05": "Claude Lefèvre, handwritten course, pp. 18–25. "
    + BOOK
    + "V.1 (1.6), X.1–2 and XV.1. Wilson (1927), pp. 209–210. The matched design is a teaching experiment.",
}
U = ("Capital (€)", 0, 20000, 100, 3000)
Q = ("Ceiling (%)", 1, 40, 1, 10)
X = ("Threshold (€)", 0, 2000, 50, 1000)
VIEWS = {
    "B01": {
        "root": View(
            "Exponential",
            ("Trial r × 1,000", 0, 320, 1, 200),
            "Start at r = 0. Move to 0.20. Both sides agree twice. Keep r below the pole at 1.",
            "λ(Mₓ(r) − 1) = cr,   0 < r < 1",
            "The derivative of the left side at zero is λμ = 1, below c = 1.25. Strict convexity and divergence at the pole give exactly one positive crossing. Here γ = 1 − λ/c = 0.20 per €1,000.",
            "Which crossing predicts decay?",
            ("Zero", "0.20", "1", "Both"),
            1,
            "Look for strict positivity inside the moment domain.",
            "Zero solves the equation for every premium. Only the positive crossing gives a decreasing exponential.",
        ),
        "poles": View(
            "Mixture",
            ("Trial r × 1,000", 0, 140, 1, 93),
            "Restore U05’s 20% specialist share. Compare 0.092 and 0.093. The chart zooms in below the first pole.",
            "Mₓ(r) = 0.8 × 2/(2 − r) + 0.2/(1 − 3r)",
            "An independent group is drawn at every payment. The €3,000 specialist mean puts a pole at 1/3. Only γ ≈ 0.092542 is admissible. A second quadratic solution outside the moment domain cannot be used.",
            "Where does the moment domain end?",
            ("0.20", "2", "1/3", "1"),
            2,
            "Use the larger payment mean.",
            "The specialist moment diverges at 1/3 even though only one fifth of claims come from that group.",
        ),
        "pareto": View(
            "Pareto",
            ("Threshold (€)", 1000, 100000, 1000, 40000),
            "Use F03’s Pareto claim. Keep r = 0.20 and increase the threshold x. Look for growth without limit.",
            "log Mₓ(r) ≥ rx − 1.5 log(3x),   x ≥ 1/3",
            "Restrict the expectation to X > x. For every r > 0 the linear term eventually dominates the logarithm. This proves divergence for this law. A failed numerical search alone proves nothing.",
            "Which fact rules out a root here?",
            ("Finite mean", "A failed search", "Positive profit", "Divergent MGF"),
            3,
            "Take x to infinity at fixed positive r.",
            "The moment generating function is infinite at every positive argument. The mean is still one.",
        ),
    },
    "B02": {
        "risk": View(
            "Ruin",
            U,
            "At €3,000 compare the two curves. Then try zero and €10,500. Both curves concern the unlimited horizon.",
            "ψ(u) = 0.8 exp(−0.2u) ≤ exp(−0.2u)",
            "At the positive root the exponential of minus γ times the reserve is a nonnegative martingale. Stop at ruin or a fixed time, then increase that time. The exact curve comes from U03.",
            "At zero, what does the bound give?",
            ("100%", "80%", "20%", "0%"),
            0,
            "Substitute zero in the upper curve.",
            "The upper curve gives one. The exact risk is 80%, since a positive record need never occur.",
        ),
        "budget": View(
            "Target",
            Q,
            "Set a 10% ceiling. Read the continuous minima before considering whole euros or approved blocks.",
            "u exact = log(0.8/q)/0.2,   u bound = −log(q)/0.2",
            "The slider keeps q below 0.8. The sufficient reserve exceeds the exact minimum by log(1/0.8)/0.2 in model units. That constant gap relies on exponential payments.",
            "How does the continuous gap vary?",
            ("Doubles", "Shrinks", "Stays fixed", "Vanishes"),
            2,
            "Subtract the two logarithms.",
            "The target cancels. The gap here is approximately €1,115.72.",
        ),
        "blocks": View(
            "Blocks",
            Q,
            "Apply U04’s €500 blocks to both continuous amounts. Check the preceding block in each case.",
            "b × ceil(u / b),   b = 0.5",
            "At a 10% ceiling, €10,500 meets the exact criterion. The smallest certified block using only the inequality is €12,000. Failure of the bound to certify a choice leaves its feasibility open.",
            "Does €11,000 meet the actual 10% ceiling?",
            ("Never", "Yes", "Only at zero", "Unknown law"),
            1,
            "Calculate 0.8 times exp(−2.2).",
            "Actual risk is about 8.86%. The bound exceeds 10%. The actual decision can be checked here because U03 gives the exact answer.",
        ),
    },
    "B03": {
        "single": View(
            "One rate",
            U,
            "Compare both curves from zero upward. Recall that the upper bound in B02 has coefficient one.",
            "ψ(u) ∼ C exp(−γu),   C = (c − λμ)/(λM′ₓ(γ) − c)",
            "For a positive interior root and finite tilted first moment in this classical model, the ratio tends to one. For a single exponential C equals ρ and the expression is exact at all reserves.",
            "Which coefficient makes the formula exact here?",
            ("1", "0.2", "0.8", "1.25"),
            2,
            "Evaluate at zero.",
            "The mass of a positive maximum is 0.8. The single exponential tail has this prefactor.",
        ),
        "mixed": View(
            "Two rates",
            U,
            "Restore the U05 mixture. At zero compare the missing amount. Repeat at €3,000 and €10,500.",
            "ψ(u) = A exp(−γu) + B exp(−r₂u)",
            "The mean-one mixture has payment means 0.5 and 3, with respective probabilities 0.8 and 0.2. Both weights in its ruin curve are positive. Dropping the faster term underestimates risk here.",
            "What is missing at moderate reserves?",
            ("Faster term", "Higher premium", "New deadline", "Different mean"),
            0,
            "Look back at the two U05 decay rates.",
            "The slower term has coefficient A ≈ 0.73624. At zero both terms sum to 0.8.",
        ),
        "ratio": View(
            "Ratio",
            U,
            "Read the ratio near zero and at €3,000. The vertical scale is magnified. Use the CSV for small differences.",
            "relative shortfall = 1 − equivalent / exact",
            "The ratio tends to one. Absolute error uses probability units. Relative error divides by exact risk. An asymptotic equivalent alone offers no finite-capital guarantee.",
            "Which quantity tends to one?",
            ("Ruin probability", "Absolute error", "Relative error", "Approximation / exact"),
            3,
            "Use the definition of equivalence.",
            "Convergence is relative. Vanishing absolute error alone would also hold for the zero approximation.",
        ),
    },
    "B04": {
        "tails": View(
            "Bills",
            X,
            "Compare strict exceedance at €500 and €1,000. Open circles show the value just before a jump.",
            "P(X > x) versus P(Y > x)",
            "X is one. Y takes 0.5 or 1.5 with equal chances. The ordinary tails cross, so neither claim dominates the other in usual stochastic order.",
            "Which bill has the larger tail at €1,000?",
            ("Fixed", "Spread", "Equal", "Neither pays"),
            1,
            "Strict inequality excludes a payment of exactly €1,000.",
            "Only the €1,500 bill strictly exceeds the threshold. Its probability is one half.",
        ),
        "excess": View(
            "Excess",
            X,
            "Apply the same retention to both. At €1,000 the fixed payment leaves nothing above it.",
            "E[(X − x)₊] ≤ E[(Y − x)₊]",
            "The positive part is convex. Jensen’s inequality and X = E[Y] give this ordering for every retention. With equal means this is convex order. Dividing by the common mean gives U01’s record-height tails.",
            "Which argument works for every retention?",
            ("Higher variance", "A few points", "Jensen’s inequality", "One simulation"),
            2,
            "Apply a convex function to the mean.",
            "The positive part of amount minus retention is convex for each fixed retention.",
        ),
        "order": View(
            "Ruin",
            ("Capital (€)", 0, 6000, 100, 3000),
            "Compare 50,000 matched geometric sums. Use zero to check the common record count. Seed 404.",
            "H fixed = V,   H spread = max(V, 2V − 0.5)",
            "Use the same uniform V for each pair of heights and the same independent count K in both accounts. Every spread sum is at least its fixed counterpart. Each interval describes a single marginal probability.",
            "Why is equality forced at zero?",
            ("Equal ρ", "Equal variance", "No claims", "Equal heights"),
            0,
            "Both types of height are strictly positive almost surely.",
            "Both sums exceed zero exactly when K is positive. Both population probabilities equal 0.8.",
        ),
    },
    "B05": {
        "reserve": View(
            "Reserve",
            ("Capital (€)", 0, 20000, 500, 3000),
            "Use 20,000 matched ten-year histories. Compare €3,000 and €10,500. Check the exponential benchmark below the graph.",
            "R(t) = u + 1.25t − S(t),   E[R(t)] = u + 0.25t",
            "All means equal one. Use Exp(1), lognormal with log mean −0.72 and log SD 1.2, Weibull shape 0.6 with scale 1/Γ(1+1/0.6), and Pareto I with shape 1.5 and minimum 1/3. Only the unrestricted balance has this expectation.",
            "What is common across the four accounts?",
            ("Ruin probability", "Variance", "Largest claim", "Expected balance"),
            3,
            "Compare the means before stopping at ruin.",
            "The mean annual outflow is €1,000 in each account. The unrestricted balance has expected annual growth of €250.",
        ),
        "years": View(
            "Deadline",
            ("Years", 0, 20, 1, 10),
            "Hold capital at €3,000. Increase the deadline on the same histories. Count only the first strict deficit.",
            "ψ(u,T) = P(τ ≤ T)",
            "The four laws share Poisson arrival dates and uniform ranks within each history. Histories are independent. Changing T reuses first failure times. A deficit that recovers before the deadline still counts.",
            "Which change can reduce the true risk?",
            ("More years", "More capital", "More paths", "A new seed"),
            1,
            "Keep one payment history fixed.",
            "Adding capital raises the whole path. A longer deadline can only add failures.",
        ),
        "precision": View(
            "Precision",
            ("Histories", 1000, 20000, 1000, 10000),
            "Keep €3,000 and ten years. Each point uses a longer prefix of the same sample. Read the 95% Wilson intervals below.",
            "p̂ = failures / histories",
            "Seed 505. Intervals are pointwise, with no simultaneous or sequential guarantee. For two laws on matched histories estimate uncertainty from the paired indicator differences. See the notebook.",
            "How should a matched gap be analysed?",
            ("Add both errors", "Rank the means", "Pair indicators", "Ignore dependence"),
            2,
            "Both accounts use the same event dates and ranks.",
            "Compute the sample variance of within-history differences and divide by the number of histories for the variance estimate.",
        ),
    },
}


def position(mode, value):
    """Convert the displayed slider units to the horizontal plotting units."""
    return value if mode in ("budget", "blocks", "years") else value / 1000
