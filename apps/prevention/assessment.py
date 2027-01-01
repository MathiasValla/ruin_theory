"""Fixed assessment accounts, independent of the exploratory sliders."""

import math
from shiny import ui, reactive, render

CASES = {
    "P01": (
        "Audit the feasible set",
        "For λ(p)=exp(−p), mean bill 1 and income 1.25−p, find the upper break-even spending level on [0,1] in thousands.",
        0.8012179735153754,
        "Solve 1.25−p−exp(−p)=0 by bisection.",
        "The drift decreases strictly for p>0, starts at 0.25 and ends negative. Its unique zero bounds the profitable interval.",
        "The log loss ratio has derivative −1+1/(1.25−p). Its minimum at 0.25 lies strictly inside the profitable interval. At break-even "
        "positive drift is lost.",
    ),
    "P03": (
        "When objectives separate",
        "Use λ(p)=exp(−2p), unit mean and income 1.25−p. Compute the solvency-optimal spend minus the drift-optimal spend in €1,000 per "
        "year.",
        0.40342640972002736,
        "Differentiate both the loss ratio and the drift.",
        "The log ratio has derivative −2+1/(1.25−p), giving 0.75. Drift has derivative −1+2 exp(−2p), giving log(2)/2.",
        "The log ratio is strictly convex and drift strictly concave. Both policies are profitable. The exponential ultimate probability "
        "increases with the ratio for each fixed reserve.",
    ),
    "P04": (
        "Price a proxy at two reserves",
        "At a=2, coefficient-policy regret in probability units is 0.0021939457 at capital 1 and 0.0003592994 at 3. Loading regret is "
        "0.0030426450 and 0.0077967955. For equal portfolio weights compute the average regret saved by switching proxies from loading to "
        "coefficient, in basis points.",
        41.430977,
        "Compute the difference within each reserve before averaging.",
        "Multiply 0.5 × [(0.0030426450−0.0021939457)+(0.0077967955−0.0003592994)] by 10,000.",
        "The coefficient wins at both specified reserves. At zero the loading rule minimises risk. These comparisons do not license a "
        "universal ranking.",
    ),
    "P05": (
        "Design a paired comparison",
        "In a new coupled simulation of 2,000 pairs, 105 failures occur only under exponential targeting and 65 only under Lomax "
        "targeting. Give the standard error of the estimated gap in percentage points.",
        0.6505471587847429,
        "Use the first and second moments of the paired indicator difference.",
        "The mean is 0.02 and the second moment 0.085. Multiply √((0.085−0.02²)/1999) by 100.",
        "Share the geometric count and height uniforms across policies with the correct marginal inverse laws. Positive covariance "
        "reduces the variance. The original independent samples cannot be paired retrospectively by sorting.",
    ),
    "P06": (
        "Test the corner",
        "Keep the €250 budget but replace the half-year weights by €600 and €400. Find the optimal first debit in euros.",
        226.3662770270411,
        "Equalise marginal savings, then project onto [0,250].",
        "For weights A,B the solution is 125+250 log(A/B) clipped to the interval. The second derivative is strictly positive.",
        "With the original ratio four the unconstrained value exceeds 250. At 250 the derivative is negative and only leftward transfers "
        "are feasible. Equal marginal savings would be inappropriate.",
    ),
    "P07": (
        "Price a binding ceiling",
        "At a €200 ceiling find the marginal reduction in optimised total cost per extra euro of ceiling. Include spending in cost.",
        0.07251207365702306,
        "Differentiate b+800 exp(−b/500)+200 at the constrained optimum.",
        "The unconstrained optimum is 500 log(1.6), above 200. The saving is 1.6 exp(−0.4)−1.",
        "Below the switch the marginal saving is positive. Above it the chosen spend stays fixed and the shadow price is zero. Both "
        "one-sided derivatives agree at the switch.",
    ),
    "P08": (
        "Value delayed protection",
        "A new insurer has no inherited protection. Include next year’s first-half expected claims at weight 0.25. With a €250 budget, "
        "find the optimal first debit in euros.",
        125,
        "Only the second half of this year and the first half of next year respond.",
        "Minimise 800+200 exp(−x/500)+0.25×800 exp(−(250−x)/500). The two weights coincide, giving 125.",
        "Without terminal credit the optimum is 250. Under cyclic repetition it is zero. The initial and terminal conditions determine "
        "which spending affects the objective.",
    ),
    "P09": (
        "Protect the evaluation sample",
        "Choose a calendar on an independent training sample. For five held-out capital thresholds, bound the absolute errors of paired "
        "gains simultaneously at 95% using Hoeffding. Each difference lies in [−1,1]. Find the smallest common sample size for half-width "
        "0.02.",
        26492,
        "For each threshold use 2 exp(−n ε²/2). Apply a union bound.",
        "Solve 10 exp(−n × 0.02²/2) ≤ 0.05 and round up.",
        "Condition on the training data. Independent evaluation paths suffice, even when thresholds share paths. The bound concerns the "
        "selected policy against a fixed benchmark. Regret relative to the best candidate requires simultaneous coverage across "
        "candidates too. On fresh data bound all eight risks at five thresholds using 40 individual intervals and Bonferroni. "
        "Simultaneous absolute error δ implies error at most 2δ in a selected risk minus the pointwise minimum. For independent histories "
        "and binary losses choose n ≥ log(80/0.05)/(2δ²).",
    ),
    "P10": (
        "Differentiate the root",
        "For exponential means 0.75 and 2, evaluate the first debit in euros minimising the divided moment at trial exponent 0.2. Use "
        "baseline costs 0.6 and 0.4 and budget €250.",
        139.28960345998715,
        "Reweight each cost by 1/(1−mean × exponent).",
        "Use 125 + 250 log(1.5 × 0.6/0.85) and check the endpoints.",
        "Write F(x,r) as the sum of reweighted residual costs minus one. Since Fᵣ>0 for 0<r<0.5, implicit differentiation gives "
        "r′=−Fₓ/Fᵣ. A trial exponent still needs the root condition. Increasing r increases every adjusted cost. At the root-maximising "
        "allocation their minimum equals one. Check endpoints by the one-sided derivative whenever the projected solution hits a "
        "constraint.",
    ),
    "P11": (
        "Test state sufficiency",
        "Two periods remain with €100 to spend in €100 blocks. Costs are 300 now and 100 or 600 next period, equally likely. A forecast "
        "reveals which before spending. Each debit z multiplies its cost by exp(−z/500). Find the value of the forecast in euros.",
        18.12692469220182,
        "Compare expected savings from the best fixed date with conditional savings.",
        "Without information target the next period with expected cost 350. With information target 300 or 600, averaging 450. Multiply "
        "the difference by 1−exp(−0.2).",
        "At the same date and budget the action changes with the signal. Add the forecast to the state and condition the Bellman "
        "continuation value on it. A forecast received after the decision has no such value. With remaining budget b and signal s, "
        "minimise current cost plus the conditional expected continuation at b minus the debit. At the final date force the remaining "
        "debit. A history-dependent forecast requires its predictive state as well.",
    ),
    "P12": (
        "Control the approximation",
        "A one-year no-claim path gives integrated intensity I=0.15 for individually fatal Pareto claims. Find the excess of I over the "
        "exact probability of at least one such claim in percentage points.",
        1.0707976425057804,
        "Use Poisson thinning and expm1.",
        "Compute 100 × (0.15 + expm1(−0.15)). The linearisation error lies between zero and 100 I²/2.",
        "The Poisson event implies ruin. Several smaller claims can also ruin the insurer. The linearisation error does not bound the "
        "full ruin error. Justify rare-event scaling separately from any annual infinite-mean limit. For fixed horizon, bounded premium "
        "income and Pareto index 1/2, scaling opening funds by four halves the leading single-claim intensity as capital grows. This uses "
        "uniform convergence of the bounded path divided by opening capital to one. It gives no finite-capital bound on the contribution "
        "of multiple smaller claims.",
    ),
}


def assessment(code):
    title, question, _, hint, _, _ = CASES[code]
    return ui.tags.section(
        ui.h2("Assessed case · " + title),
        ui.p("Use the separate inputs below. Give your derivation and state one limitation."),
        ui.p(question),
        ui.input_text("calculation", "Answer to three decimals", width="100%"),
        ui.input_action_button("grade_case", "Check calculation", class_="btn-primary"),
        ui.input_action_button("solve_case", "Show derivation"),
        ui.output_ui("case_feedback", aria_live="polite"),
        ui.tags.details(ui.tags.summary("Hint"), ui.p(hint)),
        class_="panel practice",
        style="padding:22px;margin-top:18px",
    )


def bind_case(code, input, output):
    _, _, answer, hint, steps, reason = CASES[code]
    status = reactive.value(None)

    @reactive.effect
    @reactive.event(input.calculation, input.reset)
    def clear_case():
        status.set(None)

    @reactive.effect
    @reactive.event(input.reset)
    def reset_case():
        ui.update_text("calculation", value="")

    @reactive.effect
    @reactive.event(input.grade_case)
    def evaluate_case():
        try:
            v = float(input.calculation().strip().replace(",", "."))
        except ValueError:
            v = math.nan
        status.set("Correct" if math.isfinite(v) and abs(v - answer) <= 0.000500001 else "Retry")

    @reactive.effect
    @reactive.event(input.solve_case)
    def reveal_case():
        status.set("Solution")

    @output
    @render.ui
    def case_feedback():
        result = status.get()
        if result is None:
            return None
        if result == "Retry":
            return ui.p("Try again. " + hint, class_="retry")
        return ui.div(
            ui.strong(f"{result} · {answer:.8g}"),
            ui.p(steps),
            ui.p(reason),
            class_="result success",
        )
