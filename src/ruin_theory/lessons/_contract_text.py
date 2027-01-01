"""L01–L06. Each app pairs an unseen numerical target with a proof or decision."""

from dataclasses import dataclass

import numpy as np
from ._contracts import BILLS, annual, payments, price, stress, treaty

UNIT = {
    "L01": (
        "Counting laws beyond Poisson",
        "Return to F04. A portfolio with two expected claims can have many quiet years.",
    ),
    "L02": (
        "VaR and tail value at risk",
        "Keep L01’s finite portfolio. A capital committee asks for the worst 5% of years.",
    ),
    "L03": (
        "Deductibles, limits and franchise coverage",
        "Return to F03. Separate the gross bill, insurer payment and policyholder residual.",
    ),
    "L04": (
        "Reinsurance and retained losses",
        "Combine B01, B04 and L03. A reinsurer offers two ways to cede the same expected amount.",
    ),
    "L05": (
        "Annual stop-loss",
        "Recover L01’s annual account. Decide whether the attachment resets at each claim.",
    ),
    "L06": (
        "Reinsurance by rank",
        "Replace L04’s fixed contractual attachment by a random order statistic.",
    ),
}
CONTRACTS = dict(list(UNIT.items())[:5])
NAMES = (
    "counting_laws",
    "tail_value_at_risk",
    "coverage",
    "retained_losses",
    "annual_stop_loss",
    "rank_reinsurance",
)
ACCOUNT = "Four independent exposures each pay zero with probability 1/2, 0.5 or 1.5 with probability 1/4 each. S is their annual sum."
MODEL = {
    "L01": "Claims are independent of N and equally likely to be 0.5 or 1.5. Compare Bin(4, ½), Poisson(2) and failures before two successes with success chance ½.",
    "L02": ACCOUNT,
    "L03": "Six equally weighted losses of 0.5, 1, 1, 1.5, 2 and 3. Start with deductible 1, payout limit 1.5 and price index 100. Each tab varies one term.",
    "L04": "Lefèvre’s example uses Poisson rate 1, independent bills of 1 or 2 with equal chances and continuous premium 2 per year. Both loadings start at one third.",
    "L05": ACCOUNT + " Compare unlimited layers with a common attachment d.",
    "L06": "Start with four gross payments of 0.5, 1, 1.5 and 3. Cover two ranks. For pricing, specify a new probabilistic model explicitly.",
}
BOOK = "S. Asmussen and H. Albrecher, Ruin Probabilities, 2nd ed. (2010), "
READING = {
    "L01": "Claude Lefèvre, handwritten course, pp. 29 and 35–38. "
    + BOOK
    + "XVI.2c, Proposition 2.4, equations (2.10)–(2.12).",
    "L02": "Lefèvre p. 29 and "
    + BOOK
    + "XVI.2c give the aggregate law. For the upper tail use C. Acerbi and D. Tasche, On the coherence of Expected Shortfall (2002), Proposition 3.2 and (3.3), applied to profit −S at tail probability 1−α.",
    "L03": "Companion exercise to Lefèvre pp. 26–28 and "
    + BOOK
    + "XVI.4. The primary contract definitions and equality convention follow ruin_theory.coverage_transform.",
    "L04": "Claude Lefèvre, handwritten course, pp. 26–28. "
    + BOOK
    + "XVI.4, Lemma 4.3 and Proposition 4.6, and IV.5. The price stress is an extension.",
    "L05": "Lefèvre pp. 26–29 and "
    + BOOK
    + "XVI.4, equation (4.1), Proposition 4.4 and Remark 4.5. The common-attachment experiment uses a different constraint from the theorem.",
    "L06": "J. Beirlant and J. L. Teugels (1992), Modeling large claims in non-life insurance, Insurance: Mathematics and Economics 11, 17–29, §4.2, p. 25. For the fixed layer see Lefèvre pp. 26–28 and "
    + BOOK
    + "XVI.4.",
}


@dataclass(frozen=True)
class Case:
    label: str
    slider: tuple
    instruction: str
    task: str
    hint: str
    solution: str
    defense: str


VIEWS = {
    "L01": {
        "tails": Case(
            "Annual tail",
            ("Threshold (€)", 0, 6000, 500, 2000),
            "Use strict exceedance. The Poisson and negative binomial tails include all mass beyond 6.",
            "Compute the binomial portfolio’s expected excess above this threshold in €1,000.",
            "Integrate the steps to the right, including the selected interval.",
            "Each half-unit interval costs half the strict tail at its left end. Add through 5.5. Equivalently weight each excess by its annual probability.",
            "Prove why an ordering of variance cannot order every tail here. Use equal means and the zero atoms.",
        ),
        "dispersion": Case(
            "Variance",
            ("Half-spread (€)", 0, 1000, 50, 500),
            "Replace the bills by 1 ± h, with h in thousands. The count laws stay fixed.",
            "A fourth portfolio has annual variance 5 in squared model units and mean count 2. Infer its negative binomial size r.",
            "At mean 2 the count variance is 2 + 4/r. First remove the severity component.",
            "Conditioning gives 5 = 2h² + 2 + 4/r. Thus r = 4/(3 − 2h²). The success probability must also change to r/(r+2).",
            "Would this inversion identify frequency dispersion if severity and claim count were dependent?",
        ),
        "silent": Case(
            "Zeros",
            ("Zero chance (%)", 0, 100, 5, 50),
            "Independently suppress each bill with probability z. The chart counts years with no payment.",
            "Under negative binomial counts compute E[N | S = 0], including suppressed bills.",
            "Weight count n by z raised to n. Differentiate the count generating function.",
            "With G(z) = (2−z)⁻² the conditional mean is zG′(z)/G(z) = 2z/(2−z). At z = 0 only zero counts survive.",
            "Explain why observing only positive payments can confound frequency and the deductible.",
        ),
    },
    "L02": {
        "quantile": Case(
            "Tail budget",
            ("Confidence (%)", 80, 99, 1, 95),
            "Use the first grid point q with F(q) ≥ α. The strict tail may contain too few years.",
            "Compute the fraction of the probability atom at q needed for the worst 1−α. Enter a proportion.",
            "Use the annual mass table in Notes. Distinguish the mass taken from its fraction of the atom.",
            "The strict tail contributes 1−F(q). Divide the remaining F(q)−α by P(S=q). Including the whole atom generally overfills the budget.",
            "Show how to randomise inclusion at the boundary without changing expected shortfall.",
        ),
        "objective": Case(
            "Minimum",
            ("Trial amount (€)", 0, 6000, 250, 4500),
            "Minimise H(t) = t + E[(S−t)₊]/0.05. Its slopes can jump.",
            "Compute the right derivative of H at this trial amount. A negative answer is possible.",
            "For an increment to the right, losses equal to t add no excess.",
            "H′₊(t) = 1 − 20 P(S>t). The left derivative replaces > by ≥. Zero between these slopes certifies a minimum.",
            "If confidence equals a cumulative probability, prove why an interval of minimisers can appear.",
        ),
        "shock": Case(
            "Stress",
            ("Transfer (bp)", 0, 400, 10, 100),
            "Move probability from 0 to 6. One basis point is 0.0001. Keep confidence at 95%.",
            "Find the local increase in TVaR per additional basis point, in euros. Use the right derivative.",
            "Hold the optimal threshold locally fixed. Differentiate the expected excess.",
            "For fixed q the excess rises by (6−q)/10000 per bp. Multiply by 20 and then 1000. At a switch the larger minimiser gives the right slope.",
            "Find the first whole basis point that changes VaR. Explain why TVaR remains continuous.",
        ),
    },
    "L03": {
        "deductible": Case(
            "Threshold",
            ("Deductible (€)", 0, 2500, 125, 1000),
            "Ordinary cover pays capped excess. Franchise cover pays the capped bill only above d.",
            "For franchise cover find the upward jump in mean payment if d is lowered infinitesimally. Use €1,000.",
            "Count bills exactly equal to d. Payments are capped at 1.5.",
            "The gain is min(d,1.5) times the mass at d. At zero use the zero gain convention. Ordinary payments are continuous in d.",
            "At a mass point, which empirical derivative would a symmetric finite difference misrepresent?",
        ),
        "limit": Case(
            "Limit",
            ("Limit (€)", 250, 3250, 125, 1250),
            "Keep d = 1. The limit caps the payment after the deductible rule.",
            "By how much does ordinary mean payment rise per extra unit of limit, locally from the right?",
            "A bill already exactly at the cap cannot use a higher cap.",
            "For limit b only bills strictly above 1+b gain from an infinitesimal increase. Divide their count by six.",
            "Derive the left derivative and use the gap to reconstruct mass at the cap.",
        ),
        "inflation": Case(
            "Inflation",
            ("Price index", 80, 140, 2, 100),
            "Scale bills by index/100 before applying the fixed terms. At index 100 two bills tie the deductible.",
            "After an additional one index point, what is the increase in mean franchise payment in euros?",
            "Reprice every bill at both indices. A newly eligible bill receives its full capped value.",
            "Subtract the two means of min(index × X/100, 1.5) times the strict eligibility indicator and convert to euros. At 100 two claims enter together.",
            "Show when indexing every monetary term would restore proportional scaling.",
        ),
    },
    "L04": {
        "match": Case(
            "Match cost",
            ("Ceded share (%)", 0, 90, 5, 40),
            "Match quota share q to an excess layer with attachment d. Both cede 1.5q on average.",
            "Compute the retained quota-share variance minus the retained layer variance, per bill in squared model units.",
            "Each two-point variance equals one quarter of the squared gap. Cap each bill separately.",
            "The quota variance is (1−q)²/4. The layer variance is [min(2,d)−min(1,d)]²/4. Equal prices alone do not prove a risk order.",
            "Give a convex-order proof for every convex test function using the crossing of the retained laws.",
        ),
        "rates": Case(
            "Roots",
            ("Ceded share (%)", 0, 90, 5, 40),
            "Both loadings equal one third. Premium after reinsurance is 2(1−q).",
            "Find the extra premium per year in €1,000 the layer could cost before its root falls to the quota root.",
            "At the quota root r, find the layer premium income needed to solve its own equation.",
            "Let Y = min(X,d). The required net premium is E[exp(rY)−1]/r. Subtract it from 2(1−q). Use the unrounded root for the calculation.",
            "Does a higher adjustment coefficient alone prove a lower ruin probability for every initial reserve?",
        ),
        "price": Case(
            "Stress",
            ("Loading (%)", 25, 85, 2, 45),
            "Fix q = 60%. Only the reinsurer loading η changes. A positive root requires strict positive drift.",
            "Compute the supremum feasible ceded share for this loading over the full interval [0,1]. Enter a proportion.",
            "Use the margin as a function of share. Check the endpoint of full cession separately.",
            "With ceded share s, margin is 0.5−1.5ηs. The supremum is min(1,1/(3η)). At full cession no random retained bill remains.",
            "At 60% cession derive the exact loading boundary and classify the case of equality.",
        ),
    },
    "L05": {
        "split": Case(
            "One year",
            ("Attachment (€)", 0, 6000, 250, 1000),
            "Two bills of 0.5 and 1.5 arrive. Apply d once to the total or once to each claim.",
            "Among all splits of total 2 into two nonnegative bills, find the smallest possible per-claim recovery in €1,000.",
            "Apply Jensen to the convex positive part. Exhibit a split attaining equality.",
            "The lower bound 2(1−d)₊ is attained by equal bills. Concentrating all loss in one bill attains the upper bound (2−d)₊.",
            "Characterise all splits at each bound and extend to n bills.",
        ),
        "annual": Case(
            "Pricing",
            ("Attachment (€)", 0, 6000, 250, 1000),
            "Return to the random annual account. Both pure premiums use the same numerical attachment.",
            "Find the smallest annual attachment in €1,000 that matches the displayed per-claim pure premium.",
            "Invert the piecewise linear annual stop-loss price using the mass table in Notes.",
            "Locate neighbouring annual prices bracketing the local budget. Interpolate linearly because the strict tail is constant between atoms. At zero budget choose the largest loss.",
            "Prove that a matched annual attachment is at least d on this grid. Which objective does equal cost allow you to compare?",
        ),
        "slope": Case(
            "Slopes",
            ("Attachment (€)", 0, 6000, 250, 2000),
            "Compare absolute one-sided slopes of the annual pure premium. At zero extend the formula to negative d.",
            "Compute the central second difference of the annual premium at step 0.25, divided by the squared step.",
            "Integrate the change in slope across the two adjacent intervals. The lattice spacing is 0.5.",
            "The finite difference is P(S=d)/0.25. Only a kink at the centre contributes. Kinks exactly at endpoints have zero weight.",
            "Explain the limiting behaviour of the difference at an atom and away from atoms.",
        ),
    },
}


def target(mode, v):
    """Correct number for an allowed slider position, with model units as prompted."""
    a = annual()
    t = v / 1000
    if mode == "tails":
        return price(t)[0]
    if mode == "dispersion":
        return 4 / (3 - 2 * t * t)
    if mode == "silent":
        return 2 * v / (200 - v)
    if mode == "quantile":
        q = a.ppf(v / 100)
        return (a.cdf(q) - v / 100) / a.pmf[a.grid == q].item()
    if mode == "objective":
        return 1 - 20 * a.survival(t)
    if mode == "shock":
        b = stress(v)
        q = b.grid[np.searchsorted(b.cdf_values(), 0.95, side="right")]
        return 2 * (6 - q)
    if mode == "deductible":
        return min(t, 1.5) * np.mean(BILLS == t)
    if mode == "limit":
        return np.mean(BILLS > 1 + t)
    if mode == "inflation":
        return 1000 * np.mean(
            payments(index=v + 1, franchise=True) - payments(index=v, franchise=True)
        )
    if mode in ("match", "rates"):
        d, _, r, _ = treaty(v)
        if mode == "match":
            return ((1 - v / 100) ** 2 - (min(2, d) - min(1, d)) ** 2) / 4
        return max(0, 2 * (1 - v / 100) - np.expm1(r * np.minimum([1, 2], d)).mean() / r)
    if mode == "price":
        return min(1, 100 / (3 * v))
    if mode == "split":
        return 2 * max(1 - t, 0)
    if mode == "annual":
        prices = np.array([price(x)[0] for x in a.grid])
        return np.interp(-price(t)[1], -prices, a.grid)
    if mode == "slope":
        return 4 * a.pmf[a.grid == t].sum()
    raise ValueError("Unknown exercise.")


# These arguments remain hidden until the student requests a worked solution.
DEFENCE = {
    "tails": "The integral of each strict tail is the same mean, 2. At zero the three tails differ and they stay different over an interval. Global dominance would therefore force unequal means.",
    "dispersion": "For conditionally iid marks, the second variance term becomes Var(N E[X | N]). A change in the conditional bill size can mimic a change in count variability.",
    "silent": "Under Poisson thinning only λ(1−z) is identified from positive counts. For example, λ = 2 with z = 0 and λ = 4 with z = 0.5 generate the same observed count law.",
    "quantile": "Take every loss above q. At q, draw a uniform number independently and include the loss if the number is below your computed fraction. The event has exactly the required probability and its conditional mean equals the upper quantile average.",
    "objective": "When F(t) = α between two successive support points the slope is zero there. Convexity makes the entire closed interval optimal. For example, use α = 243/256 between 4 and 4.5.",
    "shock": "Solve 251/256 − b/10000 = 0.95. At 304.6875 bp the lower quantile still applies. At 305 bp it jumps to 5. The minimum of the finitely many affine objectives stays continuous.",
    "deductible": "A symmetric quotient across a positive franchise jump divides a nonzero change by a vanishing step. For ordinary cover it can instead average two different finite slopes.",
    "limit": "The left slope counts Z ≥ d+b. Subtract the right slope to obtain the probability of equality. At b = 1 the difference is 1/6.",
    "inflation": "Multiply every amount, the deductible and the cap by the same positive factor. Eligibility is unchanged. The minimum and the positive part are homogeneous of degree one.",
    "match": "Below the cap, the put on the capped loss equals the put on the gross loss, which is no larger than the put on the quota retention. Equal means turn this into a call inequality. Above the cap the first call vanishes. These inequalities give convex order.",
    "rates": "Exponential claims with loss ratio 0.9 and mean 0.1 give rate 1. Ratio 0.5 and mean 1 give rate 0.5. At zero capital the first insurer has greater risk. For matched retentions use the additional convex order and common premium to invoke B04.",
    "price": "At 60% cession, margin is 0.5−0.9η. Equality at 5/9 leaves a zero derivative at the origin. Strict convexity makes the cumulant positive at every positive rate.",
    "split": "For n bills summing to s, Jensen gives minimum (s−nd)₊ whenever all bills are on one side of d. The maximum is (s−d)₊. For s>d>0 it requires one positive bill. For s≤d or d=0 every split attains the maximum.",
    "annual": "Annual recovery dominates path by path at the same d. Its price decreases strictly up to 6, hence the matched annual attachment is no smaller. Equal means then allow a convex-order comparison of annual retained losses by the capped-loss argument.",
    "slope": "At a positive mass the second difference divided by h² grows like mass/h. Away from this finite support the transform is locally affine and the difference eventually vanishes.",
}

for _key in ("L01", "L02", "L03"):
    MODEL[_key] = "M1 · " + MODEL[_key]
