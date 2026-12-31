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
        "Return to P01. Double the effectiveness of prevention so the two competing decisions both lie "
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
