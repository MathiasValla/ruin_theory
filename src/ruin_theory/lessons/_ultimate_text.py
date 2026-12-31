"""Questions and reading for the three experiments in each Ultimate ruin lesson."""

from dataclasses import dataclass

ACCOUNT = "Time is in years and money in thousands of euros. Payments arrive at Poisson rate λ = 1 per year. Their amounts are independent of each other and of arrival times. Each has mean μ = 1. Premium accrues continuously at c = 1.25 per year. Thus ρ = λμ/c = 0.8. The baseline uses exponential payments and u = 3."
RULE = "Watch R(t) = u + ct − S(t) continuously. Write M for the largest net loss S(t) − ct over all t ≥ 0, including zero. The first strict deficit can occur at any future payment. Its probability is ψ(u) = P(M > u). Lefèvre writes φ(u) for survival, so ψ(u) = 1 − φ(u)."
BOOK = "S. Asmussen and H. Albrecher, Ruin Probabilities, 2nd edition (2010), "
READING = {
    "U01": "Claude Lefèvre, handwritten course, pp. 4–6 and 8. "
    + BOOK
    + "III.5 and IV.2, Theorem 2.1, pp. 75–76.",
    "U02": "Claude Lefèvre, handwritten course, pp. 5–6. "
    + BOOK
    + "IV.2, Theorem 2.1 and equation (2.2), pp. 75–76.",
    "U03": "Claude Lefèvre, handwritten course, pp. 7–8. "
    + BOOK
    + "IV.3b, Corollary 3.2, p. 78 and V.1, Proposition 1.3, equation (1.6).",
    "U04": "Inversion exercise derived from Claude Lefèvre, handwritten course, pp. 7–8 and "
    + BOOK
    + "IV.3b, Corollary 3.2, p. 78. The capital blocks are classroom constraints.",
    "U05": "Claude Lefèvre, handwritten course, p. 9. "
    + BOOK
    + "IV.3b, equation (3.1), p. 78 and IX.3, Example 3.2. The matched means are a separate classroom example.",
}
PROMPT = {
    "U01": "Which claim sizes matter most when a payment sets a new loss record?",
    "U02": "How many times will the insurer set a new loss record if we remove the deadline?",
    "U03": "Why does a profitable insurer starting with zero capital have a chance of survival?",
    "U04": "What is the smallest opening reserve that keeps ultimate ruin within budget?",
    "U05": "Will €10,500 still meet a 10% target if one claim in five comes from a costlier group?",
}


@dataclass(frozen=True)
class View:
    label: str
    slider: tuple
    instruction: str
    formula: str
    explanation: str
    question: str
    options: tuple
    correct: int
    hint: str
    answer: str


X = ("Threshold (€)", 0, 4000, 100, 1000)
K = ("Record count k", 0, 40, 1, 4)
U = ("Capital (€)", 0, 20000, 500, 3000)
Q = ("Target (%)", 1, 90, 1, 10)
P = ("Costly group (%)", 5, 50, 5, 20)
VIEWS = {
    "U01": {
        "bills": View(
            "Two bills",
            X,
            "Recall F04’s equally likely €500 and €1,500 bills. Compare the curves at €500 and €1,000.",
            "P(H > x) = E[(X − x)₊] / μ",
            "Choose a payment in proportion to its size, then choose a uniform point along its length. H is the remaining length. This construction gives the law of a record increment conditional on a new record in this model. The step curve uses strict exceedance.",
            "What share of all payments by value is excess over €1,000 per bill?",
            ("One half", "One quarter", "Three quarters", "Zero"),
            1,
            "Line up one bill of each size. Keep only the excess on each.",
            "Only €500 of the larger bill remains above the threshold. Divide by the €2,000 paid in total. Half the bills exceed the threshold.",
        ),
        "memory": View(
            "Exponential",
            X,
            "Restore F10’s mean €1,000 exponential payment. Move the guide and inspect the two table columns.",
            "∫ₓ^∞ exp(−t/μ) dt = μ exp(−x/μ)",
            "Divide the integrated survival by the mean. The two tails agree at every x. The solid line is visible between the dashes. This identity will simplify the record sum in U02.",
            "Why do the curves coincide everywhere?",
            ("Equal means alone", "Large capital", "Exponential law", "High premium"),
            2,
            "Integrate the exponential tail once.",
            "Integration multiplies this exponential by μ and normalization cancels it. Equal means across payment models alone do not ensure this identity.",
        ),
        "pareto": View(
            "Pareto",
            X,
            "Use F03’s Pareto type I with shape 1.5 and minimum €1,000/3. Double the threshold from €1,000 to €2,000.",
            "P(H > x) = (2/3)(3x)⁻¹ᐟ² for x ≥ 1/3",
            "The mean is one and the second moment diverges. Below the minimum payment the equilibrium survival is 1 − x. Above it the power drops from 1.5 to 0.5. U02 returns to exponential payments.",
            "Which condition normalizes the integrated tail?",
            ("Finite variance", "Bounded claims", "Positive loading", "0 < μ < ∞"),
            3,
            "The whole area under claim survival equals the mean.",
            "The finite positive mean gives total mass one. The second moment controls the mean of H, which can be infinite.",
        ),
    },
    "U02": {
        "count": View(
            "Counts",
            K,
            "Count strict new maxima above the initial loss of zero. Try k = 0, then k = 4. The range ends at 40.",
            "P(K = k) = (1 − ρ)ρᵏ,  k = 0, 1, …",
            "After each record the future loss increments start afresh. Another record occurs with probability ρ. The chance of stopping is 1 − ρ. Thus E[K] = ρ/(1 − ρ) = 4.",
            "What does K = 0 mean?",
            ("No claims ever", "No new record", "Ruin at opening", "One record"),
            1,
            "Net loss subtracts earned premium from payments.",
            "Claims still arrive. The loss never rises above its initial maximum of zero. This happens with probability 0.2.",
        ),
        "sum": View(
            "Sum",
            K,
            "Hold capital at €3,000. Include up to k records. Raise k from 4 to 40 and watch the gap close.",
            "M = H₁ + ⋯ + Hₖ given K = k",
            "The Pollaczek–Khinchine formula represents M as a geometric sum of independent equilibrium heights. Each height has a mean-one exponential law here. Weight each Erlang(k, 1) tail at 3 by P(K = k). The empty sum gives zero. Adding P(K > k) to the partial sum covers every omitted case.",
            "What bounds the missing probability after k terms?",
            ("P(K = k)", "Mean count", "P(K > k)", "One height"),
            2,
            "Which counts have been left out?",
            "All omitted events belong to K > k. Their total contribution is at most ρ raised to k + 1.",
        ),
        "paths": View(
            "Samples",
            ("Capital (€1,000)", 0, 6, 1, 3),
            "Compare F08’s 2,000 histories with 20,000 independent geometric sums. Try €3,000 and €5,000.",
            "max₀≤ₜ≤₁₀ L(t) ≤ M",
            "The ten-year sample uses seed 108. A separate simulation uses seed 202 and draws K, then K independent heights. Each point counts strict exceedances at that capital. The samples are independent. U03 supplies exact benchmarks.",
            "Would more ten-year paths remove the deadline effect?",
            ("Yes", "Only at zero", "Only with profit", "No"),
            3,
            "Distinguish the event from its sampling error.",
            "More paths improve precision for ten years. A later first deficit remains outside the event. Independent estimates can even reverse the true ordering by chance.",
        ),
    },
    "U03": {
        "risk": View(
            "Ruin",
            U,
            "Compare all accounts with those whose net loss ever becomes positive. Start at €3,000 and move to zero.",
            "ψ(u) = ρ exp(−γu),  γ = (1 − ρ)/μ",
            "U02 gives P(M = 0) = 1 − ρ. Conditional on M > 0, the geometric mixture of Erlang sums is exponential with rate γ = 0.2 per €1,000. Multiply that conditional tail by ρ.",
            "What is ψ(0) for this account?",
            ("20%", "80%", "100%", "0%"),
            1,
            "Recall the empty sum in U02.",
            "Starting at zero is safe. A later deficit occurs precisely when K is positive. Its probability is ρ = 0.8.",
        ),
        "log": View(
            "Log scale",
            U,
            "Add €1,000 at two different starting balances. Compare the changes in the natural logarithm.",
            "log ψ(u) = log ρ − γu",
            "The two lines have the same slope. Conditioning removes the atom at zero and raises the intercept to zero. On the probability scale, adding one unit multiplies either curve by exp(−0.2).",
            "What changes by a constant for each extra €1,000?",
            ("Log probability", "Probability", "Claim rate", "Mean payment"),
            0,
            "Read a vertical difference between adjacent capitals.",
            "The log probability falls by 0.2. The probability itself falls by a constant proportion, about 18.13%.",
        ),
        "years": View(
            "Deadline",
            ("Deadline (years)", 0, 100, 1, 10),
            "Fix capital at €3,000. Begin at F08’s ten years. Increase the deadline while keeping continuous observation.",
            "ψ(u,T) ↑ ψ(u) as T → ∞",
            "The blue curve evaluates the finite-time formula by numerical integration. As T increases, the events of a first deficit by T are nested. Their union is eventual ruin. F08’s 29.4% is a simulation estimate.",
            "Which event accounts for the gap at year 10?",
            ("Late first ruin", "Recovery", "No claim by 10", "A second deficit"),
            0,
            "Subtract the smaller event from the larger.",
            "The gap counts a first deficit after year 10 at some finite time. Recovery after an earlier deficit cannot contribute.",
        ),
    },
    "U04": {
        "free": View(
            "Any amount",
            Q,
            "Start with a 10% ceiling. Follow the target to the curve. Then raise the ceiling to 85%.",
            "u* = max{0, log(ρ/q)/γ}",
            "Use U03’s ψ(u) = ρ exp(−γu) with γ = (1 − ρ)/μ = 0.2 per €1,000. With target q expressed as a probability, solve ψ(u) ≤ q. Positive loading makes γ positive. The app allows 1% to 90%. The unrestricted answer is a real amount. Keep its full precision.",
            "Which target permits a zero reserve?",
            ("10%", "50%", "80%", "75%"),
            2,
            "Evaluate ψ at the left endpoint.",
            "ψ(0) is 80%. A ceiling of 80% or higher permits zero. A zero probability ceiling would require unbounded capital.",
        ),
        "large": View(
            "€500",
            Q,
            "Return to 10%. Buy capital in blocks of €500. Compare the highlighted point with the preceding block.",
            "u₅₀₀ = 0.5 ⌈u*/0.5⌉",
            "Read the grid in thousands. The first acceptable block has risk at most q. Whenever it is positive the block just below it must violate q. Only the dots are eligible.",
            "Which €500 choice first meets a 10% ceiling?",
            ("€10,000", "€10,500", "€11,000", "€9,500"),
            1,
            "Substitute €10,000 into U03’s formula.",
            "At €10,000 the risk is about 10.83%. At €10,500 it is about 9.80%. Monotonicity rules out every smaller block.",
        ),
        "small": View(
            "€100",
            Q,
            "Keep 10% and change the permitted block to €100. Compare the previous feasible choice of €10,500.",
            "u₁₀₀ = 0.1 ⌈u*/0.1⌉",
            "Every multiple of €500 is also a multiple of €100. Finer blocks can reduce the required capital. The underlying risk curve is unchanged. U05 retests the €500 decision.",
            "At 10%, how much capital does this save?",
            ("€500", "€0", "€50", "€100"),
            3,
            "Find the first eligible point in both grids.",
            "€10,400 is enough on the finer grid. The saving relative to €10,500 is €100. Rounding the continuous result down would break the limit.",
        ),
    },
    "U05": {
        "claims": View(
            "Claims",
            P,
            "Compare one payment with the baseline. As the costly share p falls, its mean rises to preserve the overall mean.",
            "m₁ = 0.5,  m₂ = (1 + p)/(2p)",
            "Each arrival independently selects group 2 with probability p, then draws a single exponential with that group’s mean. The two group means are measured in thousands. The overall mean is (1 − p)m₁ + pm₂ = 1.",
            "At p = 20%, what is the costly mean?",
            ("€1,000", "€3,000", "€5,000", "€2,500"),
            1,
            "Subtract 0.8 × €500 from €1,000.",
            "Group 2 contributes €600 to the unconditional mean. Divide by its probability 0.2 to get €3,000.",
        ),
        "heights": View(
            "Heights",
            P,
            "Return to U01. Compare a share of claim counts with the same group’s share of paid volume.",
            "v₂ = pm₂/μ = (1 + p)/2",
            "Integrating each exponential multiplies it by its mean. Normalizing gives volume weights. Within each group the conditional record height still has that group’s exponential law.",
            "With 20% costly claims, what is their equilibrium weight?",
            ("20%", "40%", "60%", "80%"),
            2,
            "Weight by the expected amount paid.",
            "One fifth times three gives 0.6 of the mean. Thus the group supplies 60% of the equilibrium mixture.",
        ),
        "ruin": View(
            "Ruin",
            P,
            "Use U04’s €10,500 reserve and 10% ceiling. Compare both curves there and at zero.",
            "ψ(0) = ρ,  ψ(u) = A exp(−r₁u) + B exp(−r₂u)",
            "Here A + B = ρ. The two positive decay rates come from the geometric sum transform. The package finds its poles and residues numerically. They differ from the payment rates and weights. The notebook verifies an independent textbook example.",
            "Which quantity stays the same for both models?",
            ("Ruin at zero", "Ruin at €10,500", "Variance", "Largest payment"),
            0,
            "The probability of one more record depends on the mean.",
            "Both have ρ = 0.8. At €10,500 with p = 20%, the two-rate risk is about 27.86%. U04’s ceiling fails under that law.",
        ),
    },
}
