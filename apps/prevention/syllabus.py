"""Prevention decisions. P02 is a notebook practical."""

LESSONS = {
    "P01": (
        "Constant prevention in the Gauchon model",
        "Begin with a fixed payment law. Reduce the arrival rate by spending part of the continuous "
        "premium.",
    ),
    "P02": (
        "Testing a prevention response",
        "Notebook practical. Investigate thresholds, caps and misleading numerical diagnostics.",
    ),
    "P03": (
        "Profit versus solvency",
        "Keep the threshold-free case from P02. Effectiveness is twice P01’s, so both competing decisions lie "
        "inside the budget.",
    ),
    "P04": (
        "Targeting large claims",
        "Keep P03’s premium and initial expected cost. Split claims into two streams and protect only the "
        "costly one.",
    ),
}
DISCLAIMER = "Preliminary teaching material · Developed with AI assistance · Independent human review pending."
COMMON = (
    "Time is in years. One money unit is €1,000. Gross premium c = 1.25 and prevention p are annual rates. The "
    "reserve starts at u and earns c − p continuously. Independent Poisson arrivals cause immediate payments. "
    "Ruin means a strictly negative reserve at any future time. Zero is safe. Positive drift requires expected "
    "annual cost m below c − p. Relative loading is θ = (c − p)/m − 1."
)
PROMPT = {
    "P01": "How much of the €1,250 annual premium should pay for prevention? Observe the reserve continuously, "
    "starting at zero.",
    "P03": "Does maximizing the expected balance also minimize eventual ruin? Compare the same spending choices "
    "with €3,000 at opening.",
    "P04": "When does targeted prevention pay at zero capital? Then test the same decision at a positive "
    "reserve.",
}
FORMULAS = {
    "P01": (
        "λ(p) = exp(−p)   ·   μ = 1",
        "ρ(p) = λ(p)μ / (1.25 − p)",
        "ψ(0,p) = min{1, ρ(p)}",
    ),
    "P03": (
        "λ = exp(−2p)   ·   ρ = λ/(1.25 − p)",
        "θ = 1/ρ − 1   ·   κ = 1 − ρ",
        "ψ(u,p) = ρ exp(−κu)",
    ),
    "P04": (
        "λ₁ = 0.8   ·   λ₂ = 0.2 exp(−ap)",
        "−3λ₂′(0) > m(0)/c   ⇔   a > 4/3",
        "0.8/(2 − κ) + λ₂/(1/3 − κ) = 1.25 − p",
        "ψ(u,p) = A exp(−κu) + (ρ − A) exp(−ru)",
    ),
}
NOTES = {
    "P01": (
        "The prevention contract",
        "One Poisson stream. Independent payments have mean one. Prevention takes effect immediately and "
        "reduces only the arrival rate. The app allows p from 0 to 1. The premium left for claims is always "
        "positive.",
        "Which amounts are profitable?",
        "Positive drift requires ρ < 1. At zero reserve the loss ratio is then the probability of eventual "
        "ruin. Elsewhere ruin is certain. The derivative of log ρ is −1 + 1/(1.25 − p). Its sign changes at "
        "0.25. Pink marks nonpositive drift.",
        "Proposition 1, equations (1)–(4) and (10)–(11). Gauchon, Loisel, Rullière & Trufin (2020), "
        "Insurance: Mathematics and Economics 91, 202–208. DOI 10.1016/j.insmatheco.2020.02.003.",
    ),
    "P03": (
        "The time change",
        "One independent exponential payment of mean one arrives per claim. On a clock running at the claim "
        "rate, net premium per arrival is (c − p)/λ. Increasing it improves ultimate survival at every "
        "capital. With this fixed law it also increases the positive adjustment coefficient κ.",
        "A different mandate",
        "The expected unrestricted reserve at T is u + T(c − p − λ). Only its annual drift matters for this "
        "objective. The calculation continues the account hypothetically after a deficit.",
        "Proposition 1, Corollary 2 and §2.2. Gauchon, Loisel, Rullière & Trufin (2020), Insurance: "
        "Mathematics and Economics 91, 202–208. DOI 10.1016/j.insmatheco.2020.02.003.",
    ),
    "P04": (
        "One contract, two streams",
        "Routine claims average €500. Costly claims average €3,000. Both laws are exponential and "
        "independent of arrivals. At p = 0 their weighted mean is €1,000. Spending changes the group "
        "weights. Here a measures frequency response per unit of annual spending. The loss ratio ρ equals "
        "ψ(0,p). Its initial derivative is negative precisely when the reduction in expected cost per extra "
        "unit exceeds the initial loss ratio. Convexity turns this into a zero-capital decision. A test at "
        "zero alone does not solve a positive-capital problem.",
        "Capital and the decision",
        "Changing p changes the mixture weights. Both the coefficient A and the two exponential terms "
        "matter at finite u. At u = 0 maximizing relative loading θ minimizes ρ. For large u the slower "
        "exponential rate dominates. The notebook derives the full expression and checks the search. "
        "Routine arrivals average 0.8 per year. Exponential payment means are 0.5 and 3. The second "
        "positive decay rate r exceeds 1/3. It lies beyond the domain of the claim moment generating "
        "function. Only κ is the adjustment coefficient. In Capital and Gap we fix a = 2 and compare all "
        "three policies at the selected reserve.",
        "Propositions 4–7, equations (19)–(21), (32) and (33). Gauchon, Loisel, Rullière & Trufin (2021), "
        "Scandinavian Actuarial Journal 2021(4), 323–334. DOI 10.1080/03461238.2020.1844791.",
    ),
}
VIEWS = {
    "P01": [
        (
            "rate",
            "Arrivals",
            "Increase annual spending from €0 to €250. Compare the frequency with the premium left for "
            "payments.",
            "What does €250 of prevention leave for claims each year?",
            ["€750", "€1,000", "€1,250", "€250"],
            1,
            "Subtract the spending rate from gross premium.",
            "Premium accrues at €1,250 − €250 = €1,000 a year.",
        ),
        (
            "rho",
            "Loss ratio",
            "Locate the minimum. Compare €250 with €750. The pink region starts where drift vanishes.",
            "Which spending rate minimizes the loss ratio?",
            ["€0", "€100", "€250", "€1,000"],
            2,
            "Set the derivative of log ρ to zero.",
            "At €250 the relative decline in claims matches that in net premium. Spending more then raises the "
            "ratio.",
        ),
        (
            "risk",
            "Ruin",
            "Move to €1,000. Net premium remains positive. Compare expected annual payments with that income.",
            "What is the chance of eventual ruin at €1,000 of annual spending?",
            ["100%", "147%", "80%", "Zero"],
            0,
            "Probabilities cannot exceed one.",
            "The insurer expects about €368 of claims against €250 of income. Drift is negative. Eventual ruin "
            "is certain.",
        ),
    ],
    "P03": [
        (
            "rho",
            "Loss ratio",
            "At a = 2, compare €350 with €750. The table keeps both exact optima. The dot shows your spend.",
            "Which quantity increases when the loss ratio falls?",
            ["Claim cost", "Frequency", "Gross premium", "Relative loading"],
            3,
            "Use θ = 1/ρ − 1.",
            "Lower ρ raises θ. The mean-one exponential law also gives κ = 1 − ρ.",
        ),
        (
            "drift",
            "Drift",
            "Locate the peak in expected annual surplus. Compare it with the loading optimum.",
            "Which spend maximizes drift?",
            ["€0", "About €347", "€750", "€850"],
            1,
            "Set 2 exp(−2p) equal to one.",
            "The marginal saving equals one at log(2)/2. A ten-year horizon multiplies the drift by ten.",
        ),
        (
            "risk",
            "Ruin",
            "Keep €3,000 at opening. Compare the loss in solvency from selecting the drift optimum.",
            "Which choice minimizes ultimate ruin?",
            ["€347", "€0", "€750", "€850"],
            2,
            "The equilibrium payment law stays fixed.",
            "The same spend maximizes loading and κ for this fixed exponential law.",
        ),
    ],
    "P04": [
        (
            "rho",
            "At zero",
            "Move a from 2.0 to 1.2. The dot marks the best zero-capital choice. Spending is capped at €500.",
            "What is the strict condition for a positive optimum?",
            ["a > 4/3", "a > 0", "a ≥ 1", "a < 4/3"],
            0,
            "Initial expected savings are 0.6a per unit.",
            "The initial loss ratio is 0.8. The test is 0.6a > 0.8.",
        ),
        (
            "risk",
            "Capital",
            "Here a returns to 2. Compare the three marked choices at €0, €3,000 and €30,000.",
            "At zero capital, which objective gives minimum ruin?",
            ["Largest κ", "Largest θ", "Largest drift", "Lowest rate"],
            1,
            "At zero capital ψ equals ρ.",
            "Maximizing θ minimizes ρ. The severity mix matters as soon as capital is positive.",
        ),
        (
            "regret",
            "Gap",
            "Keep a = 2. At €3,000 read the extra risk in basis points relative to the minimum at this "
            "capital.",
            "At €3,000, which proxy costs less in extra risk?",
            ["Loading", "Same gap", "Coefficient", "Neither"],
            2,
            "Compare the two dots above the minimum.",
            "The coefficient choice costs about 3.6 basis points. The loading choice costs about 78. One basis "
            "point is 0.0001 in probability.",
        ),
    ],
}

LESSONS.update(
    {
        "P05": (
            "Equal expected savings from different claims",
            "Keep P04’s initial expected cost. Replace the two severity laws and match the savings from two frequency reductions.",
        ),
        "P06": (
            "Seasonal prevention",
            "Move from claim types to times of year. Return to P01’s exponential response. Spend a fixed €250 over two half-years.",
        ),
        "P07": (
            "Choosing the size of a seasonal budget",
            "Keep P06’s calendar and include the cost of prevention in the decision. A ceiling may leave money unused.",
        ),
        "P08": (
            "Delay between spending and effect",
            "Restore P06’s required €250. Keep the two seasons and delay protection by one half-year in a repeating calendar.",
        ),
    }
)
PROMPT.update(
    {
        "P05": "If both policies remove €160 of expected claims for €80 a year, does it matter which claims we prevent?",
        "P06": "The first half accounts for 80% of expected claims. How should the insurer split €250 across the year?",
        "P07": "If every euro spent comes from premium income, should the insurer still use all €250?",
        "P08": "The risk peaks in the first half. When should the insurer pay if protection takes six months to start?",
    }
)
SEASON = "Two equal half-years. Premium income is €625 in each. Baseline expected claims are €800 and €200. A spending rate of one means €1,000 per year, or €500 in a half-year. Rates range from zero to one. Each active rate p multiplies the corresponding expected claims by exp(−p)."
SEASON_REF = "Minier, Valla and Lefèvre, Seasonal prevention in ruin theory (working manuscript). Two-period teaching example. See the notebook for assumptions and source details."
NOTES.update(
    {
        "P05": (
            "A controlled comparison",
            "Independent Poisson streams each average 0.5 claims a year. Payments are independent of arrivals and have mean €1,000 in each stream. One is Lomax with shape 2.5 and scale 1.5 in thousands, the other exponential. Cut one frequency to 0.34 and pay €80 annually. Both policies keep €1,170 for claims.",
            "How to read the three views",
            "Heights compares a single equilibrium increment at threshold x. Ruin uses opening capital u. Gap subtracts targeting Lomax from targeting exponential. It uses independent samples and an approximate pointwise normal interval. Seed 505 fixes the simulations. Equal means alone give no general ordering.",
            "Asmussen and Albrecher (2010), IV.2 and IV.8. See finite_mean_iso_loss_ruin in ruin_theory. This is a finite-mean illustration.",
        ),
        "P06": (
            "Amounts and annual rates",
            SEASON,
            "Fixed total",
            "Spending x euros in the first half sets p₁ = x/500. Spending the remainder sets p₂ = (250 − x)/500. A marginal benefit measures the decrease in expected claims for one more euro locally. At the corner, only transfers back to the second half are feasible. This criterion does not evaluate first passage.",
            SEASON_REF,
        ),
        "P07": (
            "A different objective",
            SEASON,
            "The last euro",
            "For any required budget up to €500, the first half still has the larger marginal saving even if it receives everything. Now minimize expected claims plus the amount actually spent. The free solution spends until the marginal saving equals one. The ceiling view permits unused funds.",
            SEASON_REF,
        ),
        "P08": (
            "A repeating contract",
            SEASON,
            "A lead time of six months",
            "First-half spending protects the second half. The previous year’s second half protects this year’s first half. The table assumes this schedule is already running. A new insurer without prior spending starts from a different state. Charge each payment in its own season.",
            SEASON_REF,
        ),
    }
)
FORMULAS.update(
    {
        "P05": (
            "ρ = 0.84 / 1.17   ·   P(K ≥ k) = ρᵏ",
            "P(Hᴸ > x) = (1 + x/1.5)⁻¹·⁵",
            "P(Hᴱ > x) = exp(−x)",
            "ψ(u) = P(H₁ + … + Hₖ > u) with random K",
        ),
        "P06": (
            "p₁ + p₂ = 0.5",
            "L = 800 exp(−p₁) + 200 exp(−p₂)",
            "Marginal savings = 1.6 exp(−p₁), 0.4 exp(−p₂)",
        ),
        "P07": (
            "L(b) = 800 exp(−b/500) + 200",
            "J(b) = b + L(b)",
            "b* = 500 log(1.6) euros",
            "Spend under ceiling C = min(C, b*)",
        ),
        "P08": (
            "Active rates = (p₂, p₁)",
            "L = 800 exp(−p₂) + 200 exp(−p₁)",
            "First margin = 625 − 500p₁ − 800 exp(−p₂)",
        ),
    }
)
VIEWS.update(
    {
        "P05": [
            (
                "height",
                "Heights",
                "Move x from zero to €3,000. Compare the tails of one record height, in thousands of euros in the formulas.",
                "Which height is more likely to exceed €3,000?",
                ["Exponential", "Lomax", "Equal", "Neither"],
                1,
                "Compare the two integrated tails.",
                "The Lomax equilibrium tail is about 19.25% against 4.98%. Both ordinary claims have the same mean.",
            ),
            (
                "ruin",
                "Ruin",
                "Set opening capital to zero. Then try €3,000. The two samples are independent, even when exact risks agree.",
                "What agrees exactly at zero capital?",
                [
                    "Simulated counts",
                    "All three risks",
                    "Both targeted risks",
                    "Claim tails",
                ],
                2,
                "At zero capital only the chance of a positive record matters.",
                "Both targeted policies have the same ρ. Their simulated estimates may differ.",
            ),
            (
                "gap",
                "Gap",
                "Try €3,000. The interval describes simulation error at one reserve. Positive values favour targeting Lomax.",
                "What does the interval measure?",
                [
                    "Monte Carlo error",
                    "Parameter error",
                    "All reserves jointly",
                    "Model bias",
                ],
                0,
                "The contract is fixed. Only histories are sampled.",
                "The pointwise interval uses the sum of two independent sampling variances.",
            ),
        ],
        "P06": [
            (
                "parts",
                "Seasons",
                "Start with €125 in each half. The slider controls the amount in the first half and the rest goes to the second.",
                "What is the first annualized rate with €125 in six months?",
                ["0.125", "0.25", "0.5", "1"],
                1,
                "Divide the amount in thousands by half a year.",
                "€125 in six months corresponds to €250 per year, or 0.25.",
            ),
            (
                "loss",
                "Loss",
                "Slide from €125 to €250 in the first half. Compare your total expected claims with the equal split.",
                "Where is the minimum?",
                ["€0 first", "€125 first", "€200 first", "€250 first"],
                3,
                "Follow the annual total to the right endpoint.",
                "At €250 in the first half, expected claims fall to €685.22.",
            ),
            (
                "saving",
                "Marginal",
                "Compare the two savings at €250. Ask which transfers remain possible.",
                "Why can unequal marginal savings be optimal?",
                [
                    "Only at zero risk",
                    "No money left to move into the first half",
                    "Premium is zero",
                    "Savings are equal",
                ],
                1,
                "Which half still has money to give up?",
                "The second half cannot spend a negative amount. Moving funds back raises expected loss.",
            ),
        ],
        "P07": [
            (
                "trade",
                "Last euro",
                "Change the required annual amount. Even at €500 it all goes into the first half. Compare claims saved with the cost.",
                "When should a free interior budget stop increasing?",
                [
                    "Loss is zero",
                    "All funds are spent",
                    "Next euro saves €1",
                    "Claims equal spending",
                ],
                2,
                "Compare the marginal benefit with one euro of cost.",
                "At the interior optimum the derivative of total outflow vanishes.",
            ),
            (
                "outflow",
                "Total",
                "Compare €235 with €250. Read the table for the small difference in total annual outflow.",
                "Which required budget is closest to the free minimum?",
                ["€235", "€250", "€0", "€500"],
                0,
                "Solve 1.6 exp(−b/500) = 1.",
                "The continuous minimizer is about €235.002. Spending €250 adds about €0.22.",
            ),
            (
                "cap",
                "Ceiling",
                "Now read the slider as a maximum. Try €100 and €400 and compare the required and ceiling rows.",
                "How much remains unused with a €400 ceiling?",
                ["€0", "€235", "€400", "About €165"],
                3,
                "A ceiling permits unspent funds.",
                "Spend about €235 and retain about €165 of the allowance.",
            ),
        ],
        "P08": [
            (
                "timing",
                "Timing",
                "Increase the first-half amount to €250. Identify which earlier spending actually protects the first half.",
                "Which payment protects the first half?",
                [
                    "Previous second half",
                    "Current first half",
                    "Next first half",
                    "Both current halves",
                ],
                0,
                "Look six months back across the year boundary.",
                "The schedule repeats. The second half of the previous year supplies the protection.",
            ),
            (
                "lag",
                "Loss",
                "Compare the two endpoints. Use the immediate curve from P06 as a benchmark for the delayed policy.",
                "Which split minimizes expected claims with the delay?",
                ["€250 first", "€0 first", "€125 first", "Any split"],
                1,
                "Protection must be active in the high season.",
                "Spend €250 each second half so the next first half is fully protected under this budget.",
            ),
            (
                "cash",
                "Cash",
                "At €250 in the first half, separate the current debit from the protection already in place.",
                "What is the first expected margin under that naive split?",
                ["€140", "€0", "−€425", "−€175"],
                2,
                "Subtract current spending and the unprotected €800 of claims from €625.",
                "€625 − €250 − €800 gives −€425. A mean balance change is not a first-passage probability.",
            ),
        ],
    }
)

LESSONS.update(
    {
        "P09": (
            "Evaluating a calendar by finite-time ruin",
            "Return to P06’s immediate effect and €250 budget. Follow the reserve continuously for one whole year.",
        ),
        "P10": (
            "Seasonal adjustment coefficients",
            "Keep P09’s claim frequencies and immediate effect. Change the payment mix and study the annual adjustment equation.",
        ),
        "P11": (
            "Spending across several years",
            "Return to P06’s expected claims criterion. Pool two annual budgets and move some exposure into year two.",
        ),
        "P12": (
            "Prevention under very heavy tails",
            "Return to one repeating €250 budget. Replace finite means by a Pareto tail and compare two ways to reduce large losses.",
        ),
    }
)
PROMPT.update(
    {
        "P09": "Does the calendar with the lowest expected claims also produce fewer failures by year-end than an equal split?",
        "P10": "Will the split that minimizes expected claims still maximize the adjustment coefficient when the quieter season has larger claims?",
        "P11": "With €500 for four half-years, how much should the insurer hold back for next year’s larger peak?",
        "P12": "When the mean payment is infinite, should the insurer prevent arrivals or reduce the size of each payment?",
    }
)
CONTRACT = {
    "P09": "One year of continuous observation. Ruin occurs at the first strictly negative reserve. Opening capital is in euros. There is no delay.",
    "P10": "The annual premium is €1,250. The required budget is €250. Immediate protection in two equal half-years leaves €1,000 in net annual income.",
    "P11": "Plan once at the start of two years. Annual premiums remain €1,250. Allocate €500 across four halves with immediate effects. Expected claims are the only objective.",
    "P12": "New contract. In thousands of euros, gross annual capacity is 25.25, annual prevention costs 0.25 and opening capital is 100. The schedule repeats with no delay.",
}
NOTES.update(
    {
        "P09": (
            "Same budget, same histories",
            "The annual premium is €1,250. Poisson rates are 1.6 and 0.4 per year before prevention. Independent exponential payments average €1,000. Equal spending uses rates (0.25, 0.25) and P06 uses (0.5, 0). Each rate p reduces arrivals by exp(−p) and reduces the premium rate immediately by p in thousands.",
            "How to compare",
            "Generate the same candidate claims, dates and acceptance uniforms for both policies within a phase. For each history subtract the P06 failure indicator from the equal-split indicator. Report the sample mean and its standard error. The normal interval is approximate and pointwise. Seeds 909 and 910 cover the high and low starts separately.",
            "Asmussen and Albrecher (2010), VII.6 and XV.1. See compare_seasonal_prevention. The one-year comparison is a teaching experiment.",
        ),
        "P10": (
            "A change of law",
            "Uncontrolled annualized Poisson rates remain 1.6 and 0.4. Every payment is independent and exponential. First keep the common €1,000 mean. Then use €750 and €2,000. Uncontrolled annual expected claims remain €1,000. Use x euros first and €250 − x second. Rates are x/500 and (250 − x)/500.",
            "Why the decision changes",
            "Divide the annual log moment equation by its positive root κ. A and B below are retained expected claims by half in thousands. With the new means the domain ends at 0.5. The second component receives more weight as κ rises. The root alone gives neither a one-year ruin estimate nor a uniform bound over phases.",
            "Minier, Valla and Lefèvre, seasonal manuscript, §2.4, equation (21) for common severity. The heterogeneous calculation follows optimize_seasonal_lundberg.",
        ),
        "P11": (
            "Where the exposure moves",
            "Before spending, expected claims in the four halves are €600, €150, €1,000 and €250. This preserves P06’s two-year total. A payment of z euros multiplies claims in that half by exp(−z/500). Each half allows at most €500.",
            "Work backwards",
            "The terminal cost is zero. At each date choose the debit that minimizes current expected claims plus the best future cost at the remaining budget. The future exposures are known. The state contains no reserve information. Repeating P06 spends €250 in each high season.",
            "Finite-horizon teaching extension of optimize_dynamic_prevention_calendar. See Asmussen and Albrecher (2010), XIV.2 for control context.",
        ),
        "P12": (
            "Change the tail assumption",
            "Each independent Pareto payment Z has minimum 0.04 and tail index 0.5 in thousands. Expected counts before control are 0.6 and 0.4 per half. Spend x euros first and €250 − x second. At rate p either multiply frequency by exp(−p) or multiply each severity by exp(−p).",
            "Keep the clocks separate",
            "The annual tail constant C controls the leading term of the expected time to the first negative year-end balance at large net capacity. Actual ultimate ruin is certain. The final view instead uses a continuous-time one-big-jump integral over one year, high season first. It is a heuristic at the chosen reserve.",
            "Valla et al., heavy-tail working manuscript, §5, Proposition 3, Theorem 3 and Corollary 2. See optimize_heavy_tail_prevention_calendar.",
        ),
    }
)
FORMULAS.update(
    {
        "P09": (
            "Premium rate after spending = 1.25 − p",
            "D = I(equal fails) − I(P06 fails)",
            "SE = sample SD of D / √n",
        ),
        "P10": (
            "Common law · κ = 1 − (A + B)",
            "Seasonal · A = 0.6 exp(−p₁), B = 0.4 exp(−p₂)",
            "A/(1 − 0.75κ) + B/(1 − 2κ) = 1",
            "0 < κ < 0.5 for the seasonal law",
        ),
        "P11": (
            "V₅(b) = 0",
            "Vₜ(b) = min over 0 ≤ z ≤ b of",
            "wₜ exp(−z/500) + Vₜ₊₁(b − z)",
        ),
        "P12": (
            "k = 1 for frequency, k = ½ for severity",
            "C = 0.12 exp(−kp₁) + 0.08 exp(−kp₂)",
            "Leading annual mean time = 25/(πC²)",
        ),
    }
)
VIEWS.update(
    {
        "P09": [
            (
                "high",
                "Ruin",
                "Set opening capital to €1,000. Start just before the high season and compare failure by year-end.",
                "Which event is counted?",
                [
                    "Negative final balance only",
                    "Any deficit by year-end",
                    "A touch of zero",
                    "A claim above capital",
                ],
                1,
                "A later recovery cannot undo the first deficit.",
                "Both policies are observed at claim times. Between claims the reserve increases under these rates.",
            ),
            (
                "gain",
                "Gain",
                "Read the difference and its pointwise interval at €1,000. Move the reserve without redrawing the histories.",
                "Why use paired indicators?",
                [
                    "To remove all noise",
                    "To avoid premiums",
                    "To estimate ultimate ruin",
                    "To keep their covariance",
                ],
                3,
                "The same candidate events feed both policies.",
                "The variance of the difference includes their covariance. Sharing events can reduce noise.",
            ),
            (
                "phase",
                "Start",
                "Keep the P06 policy. Compare two start dates, each covering twelve months.",
                "Why can risk differ across starts?",
                [
                    "The order of cash flows changes",
                    "Total budget changes",
                    "Annual loss doubles",
                    "Payment sizes change",
                ],
                0,
                "Consider the time available to build capital.",
                "The annual total has the same law, but a deficit may occur before income from the other half arrives.",
            ),
        ],
        "P10": [
            (
                "same",
                "Common",
                "Return to P06’s common payment law. Try €250 first. Compare the coefficient with annual expected claims.",
                "Which split maximizes κ here?",
                ["€0 first", "€125 first", "€250 first", "Any split"],
                2,
                "The common mean is one and net annual income is one.",
                "The root is one minus expected annual claims in thousands. P06 already minimized those claims.",
            ),
            (
                "claims",
                "Claims",
                "Switch to €750 and €2,000 mean claims. Inspect the minimum and compare it with P06.",
                "Which first-half amount minimizes seasonal loss?",
                ["About €226", "€250", "€0", "About €158"],
                0,
                "Compare the seasonal loss column.",
                "Integrated baseline losses are now €600 and €400. The new minimum is inside the budget.",
            ),
            (
                "root",
                "Root",
                "Use the same seasonal means. Compare the maxima and minima in the table. The chart uses the positive root.",
                "Why does the second season get more protection?",
                [
                    "More arrivals",
                    "A larger premium",
                    "A longer season",
                    "Greater weight on large payments",
                ],
                3,
                "Look at the denominator 1 − 2κ.",
                "The adjustment equation weights the second season more strongly than the mean-loss calculation does.",
            ),
        ],
        "P11": [
            (
                "future",
                "Future",
                "Move the first debit. The insurer optimizes the remaining three payments using what is left.",
                "What state is carried forward?",
                [
                    "Current reserve",
                    "Remaining budget",
                    "Last claim",
                    "Ruin probability",
                ],
                1,
                "Start from €500 and subtract each payment.",
                "The date and unspent budget determine future choices. No observations of claims enter the rule.",
            ),
            (
                "plan",
                "Total",
                "Start with €250. Move towards €120 and compare with the grid solution in the table.",
                "Where does most spending go?",
                ["Year 1 low", "Year 2 low", "Year 2 high", "Year 1 high"],
                2,
                "Which season begins with €1,000 of expected claims?",
                "The larger peak is in year two. The €1 grid reserves €378 for it.",
            ),
            (
                "error",
                "Gap",
                "Compare your first debit with the exact €1 grid decision. A finer grid is available in the notebook.",
                "What does the plotted gap measure?",
                [
                    "Extra expected claims",
                    "Extra ruin probability",
                    "Extra spending",
                    "Sampling error",
                ],
                0,
                "Every full plan costs €500.",
                "Subtract the minimum expected claims on the €1 grid. This is a decision cost in euros.",
            ),
        ],
        "P12": [
            (
                "pressure",
                "Tails",
                "Compare both mechanisms at €125 first. Then try €225 and €250. The curves show C, not a probability.",
                "Why does scaling severity by h multiply its tail constant by √h?",
                ["Finite variance", "Tail index ½", "Mean one", "A positive root"],
                1,
                "Evaluate the original tail at x/h.",
                "For a Pareto tail proportional to x to the power −½, the new factor is h to the power ½.",
            ),
            (
                "scale",
                "Time",
                "Compare the two leading mean times at fixed net capacity. Read the frequency optimum in the table.",
                "What is being approximated?",
                [
                    "A guaranteed lifetime",
                    "Finite mean severity",
                    "Mean time to a year-end deficit",
                    "A solvency bound",
                ],
                2,
                "The annual process is inspected only at year-end.",
                "This is a large-capacity asymptotic for the mean first deficit year. It does not prevent eventual ruin.",
            ),
            (
                "jump",
                "One jump",
                "Keep the €100,000 reserve and one-year horizon. Compare this continuous-time calculation with the annual scale.",
                "How should this curve be used?",
                [
                    "As an exact probability",
                    "As an upper bound",
                    "As a simulated frequency",
                    "As a heuristic",
                ],
                3,
                "The path in the integral ignores earlier losses.",
                "Several earlier losses may matter. The integral is an illustration of large-claim pressure, not a guaranteed bound on ruin.",
            ),
        ],
    }
)
