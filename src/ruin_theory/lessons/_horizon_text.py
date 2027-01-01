"""Teaching prompts for the five interactive first-passage practicals."""

from ._contract_text import Case

UNIT = {
    "H01": (
        "Finite-time exponential calculation",
        "Recover the F08 benchmark from U03 and the finite-time integral.",
    ),
    "H02": (
        "The timing of ruin",
        "Start with the H01 notebook below. Track when each account first becomes negative.",
    ),
    "H03": (
        "The claim that causes ruin",
        "Freeze the first deficit. Separate what the insurer had, what it paid and what it lacked.",
    ),
    "H04": (
        "Discounted penalties at ruin",
        "Combine the failure time from H02 and the deficit from H03. Keep survivors in the denominator.",
    ),
    "H05": (
        "Time below zero",
        "Continue H03’s account after ruin. A second claim may arrive before the first recovery.",
    ),
    "H06": (
        "Area of the deficit",
        "Use H05’s exact crossings to measure the cost of financing the negative balance.",
    ),
    "H07": (
        "Sensitivity to starting capital",
        "Return to H01. Does differentiating a path indicator recover the derivative of a probability?",
    ),
}
HORIZONS = dict(list(UNIT.items())[1:-1])
NAMES = (
    "finite_time_integral",
    "timing_of_ruin",
    "fatal_claim",
    "discounted_penalties",
    "time_below_zero",
    "deficit_area",
    "capital_sensitivity",
)
ACCOUNT = "Use years and €1,000. Start at 3 with annual premium 1.25, Poisson rate 1 and independent exponential bills of mean 1. Observe continuously. Zero is safe."
SAMPLE = "The cohort has 4,000 independent accounts continued for 20 years, seed 602. Reuse the same histories across deadlines."
LEDGER = "The fixed case pays 5.5, 1.25 and 3 at years 1, 1.5 and 4. The premium is 1.25 per year. Follow the balance for six years."
MODEL = {
    "H01": ACCOUNT,
    "H02": "Opening balance 3, premium 1.25, Poisson rate 1 and mean-one exponential bills. Compare first failures with 4,000 histories.",
    "H03": LEDGER + " The other views return to H02’s cohort.",
    "H04": "Use H02’s 4,000 accounts and exponential theory. A failure at time τ with deficit D incurs a payment discounted by exp(−δτ).",
    "H05": LEDGER + " The final view shifts every path in H02’s cohort.",
    "H06": LEDGER + " One unit of area means €1,000 outstanding for one year.",
    "H07": ACCOUNT,
}
BOOK = "Asmussen and Albrecher, Ruin Probabilities, 2nd edition (2010), "
LOISEL = "S. Loisel (2005), Differentiation of some functionals of risk processes, and optimal reserve allocation, Journal of Applied Probability 42, Theorems 1, 5 and 7."
READING = {
    "H01": "Lefèvre, handwritten course, pp. 29–31, especially the zero-reserve formula. "
    + BOOK
    + "V.1, Proposition 1.3, (1.6) and the scaling on p. 119.",
    "H02": "Lefèvre pp. 29–31. "
    + BOOK
    + "V.1, Propositions 1.2–1.3. The conditional mean follows by differentiating (1.3).",
    "H03": "Lefèvre pp. 11–12 on deficit at zero capital. "
    + BOOK
    + "V.1 and XII.1. The finite deadline result here uses exponential memorylessness.",
    "H04": "Lefèvre p. 34. "
    + BOOK
    + "XII.1 (1.1) and V.1 (1.3). The finite transform follows by integration by parts.",
    "H05": "Lefèvre pp. 11–12 and 34 motivate the extension beyond the first crossing. " + LOISEL,
    "H06": "Lefèvre p. 34 and "
    + BOOK
    + "XII.1 describe first-event penalties. For the integrated cost see "
    + LOISEL,
    "H07": "Lefèvre pp. 29–31 and "
    + BOOK
    + "V.1 (1.6) supply the reference. S. Loisel and N. Privault (2009), Sensitivity analysis and density estimation for finite-time ruin probabilities, JCAM 230, 107–120. See §4, Proposition 5 of the preprint for the negative infimum density.",
}
VIEWS = {}
DEFENCE = {}


def add(code, mode, label, slider, instruction, task, hint, solution, defense, proof):
    VIEWS.setdefault(code, {})[mode] = Case(
        label, slider, instruction, task, hint, solution, defense
    )
    DEFENCE[mode] = proof


T = ("Deadline (years)", 1, 20, 1, 10)
U = ("Opening reserve (€)", 0, 6000, 250, 3000)
add(
    "H02",
    "bins",
    "Years",
    ("Year ending", 1, 20, 1, 5),
    "Bars use every insurer. Survivors at year 20 appear below the bars.",
    "Using the exact series, find the chance of failure in this year given survival to its start. Enter a proportion.",
    "Sum previous exact bins in the CSV to recover the population still at risk.",
    "Divide this year’s exact mass by one minus the cumulative mass of all earlier bins. Include every account with no previous failure.",
    "Why would normalising the bars over observed failures answer a different question?",
    "The observed failures are selected by τ ≤ 20. Their denominator excludes survivors, including accounts that fail later. A yearly hazard instead conditions on survival to the beginning of that year.",
)
add(
    "H02",
    "timing",
    "Means",
    T,
    "The first curve averages observed failure times. The other conditions on eventual ruin. Notes gives the exact cumulative risk.",
    "Among eventual failures, what fraction occur after this deadline? Use the model.",
    "U03 gives the denominator. The two events are nested.",
    "Subtract the finite risk from 0.8 exp(−0.6) and divide by that lifetime risk.",
    "How can the unconditional time have infinite mean here?",
    "With probability 1−0.8 exp(−0.6) ruin never occurs. Giving these paths time infinity forces the unconditional extended mean to be infinite.",
)
add(
    "H02",
    "restricted",
    "Censoring",
    T,
    "Observed time is min(τ,T). The failure term averages τ times the failure indicator over all accounts.",
    "Recover the empirical proportion that failed by T using just these two means.",
    "Subtract the means. Each surviving account contributes T to the difference.",
    "One minus the difference divided by T is the empirical cumulative probability of ruin.",
    "Prove the derivative of the expected observed time equals survival at continuity points.",
    "Integrate the indicator of τ > t over [0,T] and exchange the nonnegative integral and expectation. Differentiating the resulting integral gives P(τ>T).",
)

add(
    "H03",
    "jump",
    "Jump",
    ("Opening reserve (€)", 0, 4000, 250, 3000),
    "At year 1, freeze the selected path just before and just after the fixed bill of 5.5.",
    "Replace only this first bill by an independent Exp(1) amount. Given its date, compute the probability that it causes ruin.",
    "Condition on the reserve immediately before the jump.",
    "The available balance is u+1.25. Exponential survival at that level is exp(−u−1.25).",
    "Would equality at the threshold count as failure? What changes for a discrete bill?",
    "A payment equal to the prior reserve leaves zero and is safe. For a discrete law the difference between > and ≥ is the probability mass at that exact reserve.",
)
add(
    "H03",
    "excess",
    "Tails",
    ("Threshold (€)", 0, 4000, 250, 1000),
    "Condition on failure by year 10. Compare the fatal payment and the amount missing after payment.",
    "For the theoretical deficit D, find E[D 1{D>x} | τ≤10] in €1,000 at the selected threshold x.",
    "Separate x times a probability from the residual excess.",
    "The excess retains an exponential mean of one. Multiply 1+x by exp(−x).",
    "Why does the observation deadline preserve the deficit law?",
    "Given the history and each possible crossing time, an exponential bill exceeding the available balance leaves an independent Exp(1) excess. Integrating over histories and eligible dates preserves that law.",
)
add(
    "H03",
    "fatal",
    "Selection",
    T,
    "Means use the same failed accounts. Open Notes for the sample size and the standard deviation of paired differences.",
    "Estimate the standard error in euros for the difference between the two sample means.",
    "Each fatal payment minus its prior reserve is a deficit. Use the paired sample.",
    "Divide the sample standard deviation of deficits by the square root of the number of failures. Convert from thousands of euros.",
    "Why can a fatal bill have a different mean from an ordinary bill?",
    "Crossing selects bills above a random hurdle. The conditional bill is the prior balance plus an independent excess. Its mean exceeds one for this continuous model.",
)

add(
    "H04",
    "discount",
    "Timing",
    ("Annual rate (%)", 0, 20, 1, 5),
    "Take a unit penalty. At rate zero each transform reduces to the risk on its own horizon.",
    "Compute the expected lifetime discount factor conditional on eventual failure.",
    "Which probability is the missing denominator?",
    "Divide the lifetime transform by 0.8 exp(−0.6). At zero discount the conditional value is one.",
    "Why does differentiating this ratio at zero recover a negative time?",
    "The derivative of exp(−δτ) at zero is −τ for each finite τ. The conditional mean exists and dominates the right difference quotient, giving −13.6 years.",
)
add(
    "H04",
    "cap",
    "Limit",
    ("Deficit cap (€)", 250, 5000, 250, 1500),
    "At 5% discount and ten years, pay min(D,b). Use the exact ten-year unit transform in Notes.",
    "Compute the expected discounted amount removed by the cap, in €1,000 per original account.",
    "Apply L03’s excess transform to the independent deficit.",
    "The discarded payment is (D−b)₊. Its conditional mean exp(−b) multiplies the finite unit transform.",
    "Explain why this factorisation could fail for the fatal claim itself.",
    "The full claim includes the prior reserve. That reserve need not be independent of time. Memorylessness separates the overshoot alone.",
)
add(
    "H04",
    "omitted",
    "Cutoff",
    T,
    "Pay the entire deficit at 5% discount. The lifetime formula includes failures beyond the simulation.",
    "Give the upper bound in €1,000 on the omitted mean from discounting every late failure at T. Use Notes.",
    "Bound only the discount. Use the conditional mean of the deficit and the probability of a late failure.",
    "Multiply exp(−0.05T) by the difference between lifetime and finite ruin risk, since E[D | late failure] = 1.",
    "Would increasing the cohort size remove the missing tail?",
    "A larger cohort reduces sampling error around the same truncated expectation. Extending the horizon or supplying a tail calculation changes the target.",
)

add(
    "H05",
    "spells",
    "Spells",
    U,
    "Change u while preserving every jump. The shaded intervals mark strict deficits.",
    "Compute the time spent below zero from year 4 to year 6, in years.",
    "Find the balance immediately after the final claim and truncate its recovery at year 6.",
    "At year 4 the balance is u−4.75. Divide its negative part by 1.25 and cap at two years.",
    "Why may the number of claims while negative differ from the number of spells?",
    "The second payment can deepen the existing deficit. A new spell requires entry from a nonnegative balance. At u = 3 only the first and third payments start spells.",
)
add(
    "H05",
    "cut",
    "Deadline",
    ("Quarter ending", 1, 24, 1, 8),
    "Use u = 3. Quarter 8 ends at year 2. At a claim date take the balance after payment.",
    "If no further claims arrive, how many more years after the deadline are needed to clear the current deficit?",
    "Compute the closing balance using only claims already paid.",
    "Divide the negative part of the closing balance by 1.25. This gives a deterministic recovery scenario.",
    "Why can the required recovery time jump when measured occupation stays continuous?",
    "A jump has zero duration. Occupation changes by at most the length of the extra time interval, but the closing balance can jump by the full payment.",
)
add(
    "H05",
    "exposure",
    "Portfolio",
    ("Opening reserve (€)", 0, 6000, 500, 3000),
    "Compare 20 years on common paths with infinite-horizon expected occupation. Use U03 for ultimate risk.",
    "Find lifetime expected total time in red, conditional on eventual ruin. Use the analytic curve.",
    "On paths that never fail, total time in red is zero.",
    "Divide 16 exp(−0.2u) by 0.8 exp(−0.2u). The result is independent of u.",
    "Why is this longer than the expected duration of the first negative spell?",
    "The mean initial deficit is one and recovery drift is 0.25, giving four years for one spell. After recovery the probability of another crossing is 0.8. The expected number of spells after the initial crossing, counting that first spell, is five.",
)

add(
    "H06",
    "shortfall",
    "Area",
    U,
    "Shade the shortfall over six years. Compare its area with a tangent at u = 3. The tangent may be negative.",
    "Compute the reduction in area from adding €500 to the selected capital, in €1,000 × years.",
    "Integrate the smaller of 0.5 and the current deficit on every segment.",
    "Subtract the area at u+0.5 from the area at u. The ledger in Notes lets you integrate each linear piece, including values beyond the grid.",
    "Why is the first-order saving an upper bound?",
    "At each date the deficit is the maximum of zero and an affine function of u. Its integral is convex, hence it lies above every tangent. The linear saving cannot underestimate the reduction.",
)
add(
    "H06",
    "slope",
    "Slopes",
    ("Step (€)", 50, 2000, 50, 500),
    "Hold the ledger fixed. The central difference uses reserves 3±h and the derivative is minus H05 occupation.",
    "Compute the forward slope at 3 using this same h, in years. Keep the sign.",
    "Recalculate area after shifting only upwards. The starting area is 3.1.",
    "Subtract 3.1 from the area at 3+h and divide by h in thousands. The forward slope is at least the derivative by convexity.",
    "When can the central slope be exact at a nonzero step?",
    "With an unchanged crossing pattern the area is locally quadratic. A symmetric difference differentiates that quadratic exactly. A larger step can change the active segments.",
)
add(
    "H06",
    "budget",
    "Allocation",
    ("Book A (€)", 0, 6000, 250, 3000),
    "Split 6 between A and B. Use lifetime areas. B changes only the arrival rate from 1 to 0.75. See Notes.",
    "Find the derivative of total area with respect to A’s reserve, preserving the total budget. Enter years.",
    "An extra unit in A removes one from B. Each area derivative equals minus its own occupation.",
    "Take 0.4 times B’s expected area minus 0.2 times A’s. At the endpoints use the feasible one-sided derivative.",
    "Must the minimum equalise marginal costs in the interior?",
    "The derivative increases but is still negative at 6 since 3−16 exp(−1.2) < 0. Under only the stated constraints the minimum assigns all six to A. An interior equality would violate feasibility.",
)

for _key in ("H01", "H02", "H03"):
    MODEL[_key] = "M1 · " + MODEL[_key]
