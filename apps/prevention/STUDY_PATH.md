# Prevention decisions · Study path

**What is the insurer trying to improve?** Start every comparison by writing down the payment rule, observation dates, objective and source of uncertainty. Work in order. The apps open at their own reference settings, so a slider value from the previous lesson never carries over. Each notebook contains its own setup and solutions.

## Before you begin

A reserve starts at u, receives premiums and pays claims. With immediate payment of claims and a constant prevention rate p it earns c − p before claims. A deficit requires a strictly negative reserve. Zero is safe. Use years and thousands of euros in the formulas unless an example explicitly switches units. The app controls show actual euros.

In the classical model the ratio ρ is annual expected claims divided by the premium left after prevention. Positive drift requires ρ below one. Relative loading θ is 1/ρ − 1. In that case the all-time maximum loss is a sum of independent equilibrium heights. The number of heights can be zero and has probability ρ of being positive. The equilibrium tail is the integrated payment tail divided by the mean. This gives the starting point for P01. Review U01–U03 if these quantities are new.

| Lesson | Keep or change | What counts as evidence? |
|---|---|---|
| P01 | Spend from the same €1,250 premium. | Check the budget endpoints and positive drift. At zero reserve the ratio gives exact ultimate risk in the profitable region. |
| P02 | A threshold can waste the first euros. | Check the active branch against doing nothing. Finite samples cannot prove convexity. |
| P03 | Drop the threshold and keep effectiveness 2. | Separate expected wealth at T from survival over all time. |
| P04 | Only the costly stream responds. | Compare exact probabilities at the same capital. The positive root κ describes exponential decay. |
| P05 | Fix both the cost and the expected saving. | Order single record heights, then simulate the whole maximum. The policy samples are independent. |
| P06 | Replace claim types by half-years. Fix €250 per year. | Check the feasible marginal transfer between the two seasons. |
| P07 | Allow the insurer to retain unused money. | Minimize spending plus claims. Compare a ceiling with a required total. |
| P08 | Reinstate the fixed total. Delay the effect. | Debit today and protect the following half. Say whether the previous year already supplied protection. |
| P09 | Restore immediate effects. Observe one full year. | Use paired histories. Compare policies within each starting phase. |
| P10 | Replace the deadline question with a root question. | Verify the domain of the exponential moment and the annual equation. |
| P11 | Pool €500 over a two-year forecast. | Refine the budget grid. Check the continuous lower bound. |
| P12 | Change to a separate infinite-mean contract. | Separate a year-end time asymptotic from a continuous-time one-jump heuristic. |

## Three short bridges

**P04 and P10 · Positive roots.** For a light-tailed annual net loss Y, the equation E[exp(κY)] = 1 always has the zero solution. Seek a positive solution only in the moment domain. With mean m exponential payments the domain ends at 1/m. A coefficient by itself does not give a probability at a given capital. For the mixture in P04 the slower exponential rate is the admissible root. The other rate is outside the domain.

**P05 and P12 · What changes with the tail?** The P05 Lomax tail decays with power 2.5. Its finite mean permits equilibrium sampling, but it has no positive exponential moment. P12 has power 0.5 and infinite mean. Even an equilibrium distribution defined by dividing by the mean is then unavailable. A large individual payment is a useful diagnostic. Several payments can also cause ruin.

**P06–P11 · Time accounting.** A payment of €125 over a half-year is a rate of €250 per year, or 0.25 in model units. Its cost is €125. An integrated expected loss already includes the interval length. P08 shifts the benefit only. P09 reverses the order of both spending and exposures when the start date changes. P11 repeats the payment conversion four times. Annual observation misses some temporary deficits.

## Final case

An insurer claims that spending €250 in the first half is universally optimal because this minimizes expected claims in P06. Write a three-sentence response. Use one result about timing, one about a change of objective and one about a change of assumptions. Then explain why P05 adds variances while P09 uses the variance of a difference.

**Worked response.** With a repeating six-month delay, P08 minimizes expected claims by paying €250 in the second half. In P10, with two severity means, minimizing expected claims calls for €226.37 first, while maximizing the annual root calls for €158.13 first. With the P12 Pareto law the expected cost is infinite, so reducing a tail constant answers a different question.

P05 uses independent samples, so the covariance of the two sampling errors vanishes. P09 shares dates, marks and acceptance uniforms within each pair. The variance of the difference includes a covariance term, automatically retained by taking the sample variance of paired indicator differences. One percentage point equals 100 basis points. A reduction from 21% to 19% is 2 percentage points, 200 basis points or about 9.52% relative to the starting risk.

Preliminary teaching material · Developed with AI assistance · Independent human review pending.
