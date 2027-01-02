"""Interest, capital targets and dividends. V02 is shared with the A sequence."""

from . import _arrival_text as bridge
from ._contract_text import Case

UNIT = {
    "V01": (
        "Interest on reserves",
        "Keep U03’s business. Change only how the reserve earns interest between claims.",
    ),
    "V02": (
        bridge.UNIT["V02"][0],
        "Switch off investment income for V02–V06. If you have completed V02 in A, check the target convention and go to V03.",
    ),
    "V03": (
        "Maximum before default and its hazard",
        "Start at zero. Turn V02’s race into a distribution with mass at infinity.",
    ),
    "V04": (
        "A horizontal dividend barrier",
        "Keep the target as a permanent ceiling. Take V05 and V06 below before opening V07.",
    ),
    "V05": (
        "Why dividend payments recur",
        "Count visits to the barrier and prove when a new cycle starts.",
    ),
    "V06": (
        "Lifetime dividend amounts",
        "From the number of visits recover the full payout distribution, including zero.",
    ),
    "V07": (
        "Interest at a reflecting barrier",
        "Restore V01’s force. Reconcile cash paid, accumulation within visits and the first payment.",
    ),
}
NAMES = dict(
    zip(
        UNIT,
        (
            "interest_on_reserves",
            bridge.NAMES["V02"],
            "maximum_before_default",
            "horizontal_barrier",
            "payment_periods",
            "lifetime_dividends",
            "interest_at_barrier",
        ),
        strict=True,
    )
)
LEVEL = {k: "PhD" if k == "V07" else "M2" for k in UNIT}
PRACTICALS = {"V04": ("V05", "V06")}
DIVIDENDS = {k: v for k, v in UNIT.items() if k not in PRACTICALS["V04"]}
BASE = (
    "Independent Exp(1) claims arrive at Poisson rate 1. Premium is 1.25 per year. Zero survives."
)
MODEL = {
    "V01": BASE + " No dividends. Reserves earn a constant annual force δ.",
    "V03": BASE
    + " Start at zero without interest. M is the greatest level approached before ruin, infinite on perpetual survival.",
    "V04": BASE
    + " Start at 1 without interest. At the barrier pay the entire premium until the next claim. Discount continuously at 5% per year.",
    "V05": BASE
    + " Start at 1. Reflect at 3. Count every positive payment period until ruin. No interest or discounting.",
    "V06": BASE
    + " Start at 1 and pay 1.25 per year while at 3. Count every visit. No interest or discounting.",
    "V07": BASE
    + " Start at 1 and reflect at b. The reserve earns force δ. While at b the full flow d = 1.25 + δb is distributed. No external discount.",
}
MODEL = {k: LEVEL[k] + " · " + v for k, v in MODEL.items()}
MODEL["V02"] = bridge.MODEL["V02"]
AA = bridge.AA
THESIS = "S. Loisel (2004), Lyon 1 doctoral thesis, Part I, Chapter 2"
READING = {
    "V01": f"Lefèvre, handwritten course p. 34 for state-dependent premium income. {AA}, VIII.2, Proposition 2.1 and Corollary 2.4, equation (2.2).",
    "V02": bridge.READING["V02"],
    "V03": f"{THESIS}, §2.3, Theorems I.14–I.15, equations (2.5)–(2.6), and Propositions I.2–I.3. We specialise to zero interest.",
    "V04": f"{AA}, VIII.1, pp. 220–221 for the fixed policy and discounted objective. The calculation below solves the exponential first-claim equation for this policy.",
    "V05": f"{THESIS}, §2.5.1, p. 73 for the displayed count law and p. 74 for the restart. Each initial visit is counted here.",
    "V06": f"{THESIS}, §2.5.1, Proposition I.8, equation (2.21). We specialise to exponential periods without interest and invert the transform directly.",
    "V07": f"{AA}, VIII.1–2 and {THESIS}, §2.5.1, pp. 73–74, Propositions I.7 and I.8. The comparison of payment conventions is an independent derivation.",
}
VIEWS = {
    "V01": {
        "force": Case(
            "Capital equivalent",
            ("Annual force (%)", 0, 12, 1, 5),
            "Start at 1. Compare ultimate ruin with a zero-interest account. Convert the selected percentage to δ by dividing by 100.",
            "How much extra initial capital, in thousands, would the zero-interest account need to match the invested risk?",
            "At zero force use ψ₀(x) = 0.8 exp(−0.2x). Invert at the invested probability.",
            "The required increment is 5 log(ψ₀(1)/ψδ(1)). The account receiving the increment earns no interest.",
            "Does matching one ultimate probability also match the risk of ruin on the first claim?",
        ),
        "growth": Case(
            "Before a claim",
            ("Waiting time (months)", 3, 36, 3, 12),
            "Start at 1. Fix δ = 0.05. Each curve gives the chance the first bill is fatal conditional on its arrival at time t.",
            "Find the largest bill, in thousands, payable at time t under investment without causing ruin.",
            "Convert months to years. Solve x′=1.25+0.05x, x(0)=1.",
            "The available funds are 1+26 expm1(0.05t). A bill equal to these funds leaves zero.",
            "Why does applying D05’s annual factor to a whole year of premiums misprice this account?",
        ),
    },
    "V02": bridge.VIEWS["V02"],
    "V03": {
        "defect": Case(
            "Infinite maximum",
            ("Level (€)", 0, 8000, 250, 3000),
            "Use x in thousands. Compare the chance of reaching x with that chance conditional on eventual failure.",
            "Among paths that ever reach x, what fraction will never fail?",
            "Use perpetual survival 0.2 and S(x)=P(M≥x). All perpetual survivors reach x.",
            "Divide 0.2 by S(x). The result equals φ(x)=1−0.8 exp(−0.2x), by restarting at x.",
            "Why would integrating the full survival curve give an infinite mean?",
        ),
        "hazard": Case(
            "A finite interval",
            ("Lower level (€)", 0, 6000, 250, 2000),
            "Use x in thousands. The curves show the chance of failing before reaching x+1 after reaching x, in the full cohort and among eventual failures.",
            "Compute the integrated hazard over [x,x+1] for the full cohort.",
            "The conditional chance of crossing the interval is S(x+1)/S(x).",
            "Take minus the natural log of one minus the full-cohort failure probability. Equivalently use log(φ(x+1)/φ(x)).",
            "Why does a declining level hazard not describe ageing in calendar time?",
        ),
    },
    "V04": {
        "delay": Case(
            "First cheque",
            ("First claim (months)", 21, 60, 3, 36),
            "Fix b=3. Given the first claim date t in years, the initial payment interval starts at 1.6 and ends at t. Ignore later visits.",
            "What fraction of the nominal first payment is lost to discounting?",
            "Discount at the actual payment dates, including the initial wait.",
            "Use 1−[exp(−0.05×1.6)−exp(−0.05t)]/[0.05(t−1.6)].",
            "Why does discounting the total at the claim date produce a different value?",
        ),
        "policy": Case(
            "Repeated visits",
            ("Barrier (€)", 1000, 6000, 250, 3000),
            "Vary b in thousands. Compare expected present values for the first visit and for all visits, including the possibility of no payment.",
            "Infer the discounted restart factor from the two values. Use the unrounded CSV for ratios.",
            "Starting at b, each successive visit carries the same expected discount factor including the chance of no return.",
            "If total value is V and first-period value is F, then V=F+gV. Thus g=1−F/V.",
            "Why is this factor smaller than the probability of another visit?",
        ),
    },
    "V07": {
        "basis": Case(
            "Two valuations",
            ("Annual force (%)", 0, 30, 2, 10),
            "Fix b=3. Each curve gives a mean per visit. Cash is paid continuously. The other ledger accumulates each payment to that visit’s end.",
            "For the same cash flow, what is the relative increase in expected payment under accumulation? Give a fraction.",
            "With Δ exponential of rate 1, compare dΔ and d times the integral of exp(δs) from zero to Δ.",
            "The two means are d and d/(1−δ), giving a relative uplift δ/(1−δ). This ratio compares expectations.",
            "For which positive forces is the accumulated payment mean finite but its variance infinite?",
        ),
        "boundary": Case(
            "Boundary identity",
            ("Barrier (€)", 1000, 5000, 250, 3000),
            "Set δ=0.05. Both lifetime curves count the first visit. Use d=1.25+0.05b. The independent barrier hit probability is in Notes.",
            "From the cash value and hit probability recover the uncontrolled level hazard at b per €1,000.",
            "Let h be first hit probability and β the probability of another payment period. The generator at b gives d φ′(b)=φ(b)(1−β).",
            "Expected cash is h d/(1−β). Hence φ′(b)/φ(b)=h divided by expected cash in thousands. Use Notes or the CSV to convert units.",
            "Explain why a factor β appears if the initial payment is removed and why this cannot stand in for accumulation.",
        ),
    },
}
DEFENCE = {
    "force": "No. The first-claim threshold is an entire time-dependent curve. At very short waits the additional initial cash is already there, while future interest has barely accrued. At δ=0 the accounts coincide.",
    "growth": "Premium arrives continuously. Each instalment earns only for its remaining time. Applying a full-year factor treats every instalment as already collected at the start.",
    **{k: bridge.DEFENCE[k] for k in bridge.VIEWS["V02"]},
    "defect": "S(x) tends to 0.2. The integral diverges. Conditioning on eventual failure removes this mass and changes the hazard.",
    "hazard": "The denominator is the population reaching a capital level. The variable is capital, measured in thousands, not years of operation.",
    "delay": "Continuous payments arrive before the first claim. Discounting all of them at the end understates their present value for a positive discount force.",
    "policy": "The next visit requires a positive waiting time. The expected discounted indicator of a return is strictly smaller than the expected indicator itself.",
    "basis": "The squared accumulated amount has a leading exponential with exponent 2δ. For rate one the mean is finite and the variance infinite on [0.5,1). At δ=1 even the mean diverges.",
    "boundary": "Removing the first payment subtracts h times one mean reward from the geometric sum. It multiplies either valuation by β. Accumulation instead changes the reward on every visit.",
}
