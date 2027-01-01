# Prevention decisions · Evidence and limits

Preliminary calculations prepared with AI assistance. This record supports scientific review. Independent verification by a human is pending. Numbering below follows the manuscripts consulted. Journal references are in [references.bib](references.bib).

## P01–P04 · Reading and model choices

* [Gauchon, Loisel, Rullière and Trufin (2020)](https://doi.org/10.1016/j.insmatheco.2020.02.003), manuscript dated 4 February 2020. P01 uses Proposition 1, (10)–(11) and Figure 1. P03 uses Corollary 2, (24), and §2.2, (41)–(42). P02 uses the flat then decreasing response of §3 and the comparison with zero in Proposition 8.
* [Gauchon, Loisel, Rullière and Trufin (2021)](https://doi.org/10.1080/03461238.2020.1844791), [author version](https://hal.science/hal-02314914v2). P04 uses Proposition 4, (19)–(21). The positive-capital discussion draws on Propositions 5–6 and their harmonic mean residual life order. Proposition 7 motivates the large-capital comparison, (32)–(33).
* Asmussen and Albrecher, *Ruin Probabilities*, second edition, Chapter IV, especially IV.2 and IV.3. We use the distribution of the all-time maximum, including its mass at zero, and exponential severity examples. The applications use the same reserve convention throughout.

The synthetic contract holds the gross premium fixed. Costs and spending are continuous annual rates. Claim severities are independent, with a fixed law within each independent Poisson stream. The decision is static. No seasonality, feedback, financing changes or parameter estimation enter the tests. All reported probabilities are ultimate. No Monte Carlo seed or confidence interval is needed for these deterministic evaluations.


## Assessment supplements

The numerical challenges use synthetic teaching scenarios. P09 uses seed 9011 for selection and 9012 for a separate evaluation. The simultaneous intervals follow the two-sided bounded-variable inequality in Hoeffding (1963), Theorem 2, applied to paired differences in [−1,1], followed by a union bound. P10 differentiates the classroom root. P11 compares two information sets. P12 holds the one-year clock fixed. These checks are independent exercises.

## P05–P08 · New experiments

The four additions are independent educational adaptations. No private inputs, human review decisions or unpublished source files are supplied. The numerical references below were checked against [the package at 9ffb19c](https://github.com/MathiasValla/ruin_theory/commit/9ffb19c2215ea6089288ef3302a92346abb4a19f). For the optional comparison use this revision and run `python checks/compare_package.py`. The standalone apps use NumPy and SciPy so the notebooks can also be studied independently.

### P05 · Match savings before comparing tails

The package benchmark is [finite_mean_iso_loss_ruin](https://github.com/MathiasValla/ruin_theory/blob/9ffb19c2215ea6089288ef3302a92346abb4a19f/src/ruin_theory/heavy_tail_prevention.py#L244), using the classical compound geometric representation in Asmussen and Albrecher, IV.2. The finite-mean example is derived explicitly here. The infinite-mean manuscript consulted for context does not establish this classroom comparison. The frequency mechanism is essential to the coupling argument.

Set both means to €1,000. The components start with equal annual frequencies 0.5. The Lomax shape 2.5 gives a finite mean and variance, while the equilibrium height has infinite variance. Ruin indicators remain bounded. Targeting cuts one frequency to 0.34 and costs €80 per year. Each controlled ratio is 84/117. The height distribution changes because record components are mixed by expected payment volume. For this particular pair of laws, the Lomax equilibrium tail dominates the exponential one and the one-record event yields strict inequality at each positive reserve.

Use independent child streams of NumPy SeedSequence(505) for baseline, Lomax targeting and exponential targeting. Use 100,000 maxima in each arm. At €3,000 the respective estimates are 49.212%, 35.522% and 37.690%. The last two differ by 2.168 percentage points with a pointwise approximate 95% normal interval of 1.746 to 2.590. This interval excludes model uncertainty and does not apply simultaneously over the curve. The package check reproduces the same draws at 201 reserves. It checks consistency. A separate quadrature check uses the Laplace transform of an equilibrium height, then the geometric generating function, at three positive arguments for each policy. Both transforms and zero-capital masses agree within five Monte Carlo standard errors.

### P06–P08 · One calendar, three decisions

Minier, Valla and Lefèvre, *Seasonal prevention in ruin theory* (working manuscript). The consulted draft gives the fixed-budget conditions in Theorem 3 and Corollary 1, (28)–(33), and the cyclic lag in (37)–(39). Terminology for free budgets follows [optimize_seasonal_prevention](https://github.com/MathiasValla/ruin_theory/blob/9ffb19c2215ea6089288ef3302a92346abb4a19f/src/ruin_theory/seasonal_prevention.py#L87). Draft numberings can differ. The two-season example, binding-ceiling exercise and finite-start extension are derived in the notebooks. We make no claim of reproducing an empirical storm calibration.

The integrated seasonal losses are €800 and €200. Each half-year has a maximum annualized prevention rate of one in thousands. A payment of x euros over a half-year therefore gives a rate of x/500. Spending reduces premium when paid. Only the claim effect is delayed.

| Lesson | Constraint | First and second amounts | Expected claims | Expected annual outflow |
|---|---|---|---:|---:|
| P06 | Equal split | €125 and €125 | €778.80 | €1,028.80 |
| P06 | Fixed optimum | €250 and €0 | €685.22 | €935.22 |
| P07 | Free optimum | €235.0018 and €0 | €700.00 | €935.00 |
| P07 | €100 ceiling | €100 and €0 | €854.98 | €954.98 |
| P08 | Naive with lag | €250 and €0 | €921.31 | €1,171.31 |
| P08 | Repeating lead calendar | €0 and €250 | €685.22 | €935.22 |

The free budget minimizes expected claims plus payments. The annual expected outflow differs by just €0.223 from P06 at the two optima. In P08 the annual loss curve reflects the immediate curve around the equal split. First-half expected balance changes from −€425 to +€139.78 when payment moves to the preceding second half. A one-year entrant with no inherited benefit and no terminal credit instead prefers to pay in the first half. Neither first passage nor an optimal ruin policy is inferred from this comparison.

The seasonal checks cover exact constraints, immediate and shifted schedules, amount versus rate conventions, six free or capped cases and an independent two-dimensional SLSQP comparison. The compact formulas take constant time per allocation. Six additional tests bring the total to 13. P01–P08 have 1,374 slider positions across 21 views. Browser checks cover the four viewport widths above and P01–P08 navigation. The first eight notebooks execute separately, with three more figures in each new notebook and 29 figures in total.

## P09–P12 · Evidence for the final four lessons

The new experiments are synthetic. Formulas use years and thousands of euros except where the objective is expressed directly in euros. Independent package checks refer to revision 9ffb19c. They do not depend on later changes to the package.

### P09 · Paired first passage

The simulator thins independent baseline Poisson processes with mean counts 0.8 and 0.2 per half-year. Conditional dates are sorted uniforms. Accepted marks are independent mean-one exponentials. Net drift between claims is positive in each half. Continuous monitoring therefore reduces to checking the jumps. Both policies use the same candidate claims and marks within a starting phase. Their maximum losses are reused across reserves. The phase samples use 200,000 histories each with seeds 909 and 910.

At €1,000 opening capital, starting before high exposure gives estimated failure probabilities 21.4715% and 19.2405%. The pointwise paired gain is 2.231 percentage points with standard error 0.0520 and approximate 95% limits [2.129, 2.333]. Before low exposure the probabilities are 17.1555% and 14.8175%. Gain is equal minus P06. A check using compare_seasonal_prevention with fresh seeds 1909 and 1910 and 20,000 pairs each gives gains of 2.00 and 2.54 points. The comparison allows five combined Monte Carlo standard errors and has no simultaneous coverage claim. The zero-capital bounds in the notebook use the contribution from exactly one accepted arrival. The comparison is restricted to two policies.

### P10 · The annual equation

Minier, Valla and Lefèvre, consulted seasonal draft §2.4, equation (21), supplies the common-severity annual equation. Conditioning by season gives the heterogeneous equation in the notebook. We use κ for the coefficient and reserve ρ for the loss ratio. See also Asmussen and Albrecher (2010), VII.6. For exponential means 0.75 and 2, the positive moment domain stops at 0.5. Annual baseline cost is preserved by changing both means at fixed frequencies.

Minimizing mean loss gives €226.3663 first and an annual root of 0.162637. Maximizing the root gives €158.1292 first, a root of 0.167140 and about €7.12 more expected claims. A bracketed root, the smaller quadratic root, scalar optimization and the nested package optimizer agree. The inner problem uses the logarithmic allocation from P06 at a trial coefficient. This argument makes no inference about the phase factor of continuous-time ruin.

### P11 · A finite allocation problem

A changed forecast shifts €250 of baseline expected exposure from year one to year two. A matched control repeats identical years. The state variable is unspent money at a specified date. The recursion uses known exposures and has no reserve feedback. Spending today lowers tomorrow’s budget by precisely the same amount. The €1 grid gives (122, 0, 378, 0) in euros and €1,339.63342 expected claims. Repeating P06 gives €1,370.44906. With identical years the repeated plan is optimal. The nested meshes €100, €50, €25, €5 and €1 give excess costs of approximately €0.9342, €0.9342, €0.0138, €0.0099 and €0.00016 above the analytic optimum.

For the package comparison, optimize_dynamic_prevention_calendar expects base period lengths summing to one. Use the full two years as one time unit with four durations 0.25. Multiply the rate cap by two and divide response effectiveness by two. This preserves every debit and response exactly. The value tables and reconstructed allocations agree at all five resolutions. Asmussen and Albrecher XIV.2 provides context. The problem and analytic benchmark are teaching extensions.

### P12 · Infinite mean and two clocks

The consulted 15 June 2026 working draft by Valla, Rivoire, Minier, Guibert and Loisel gives the annual result in Proposition 1 and §5, Proposition 3, Theorem 3 and Corollary 2. The reference describes the version used here. It does not assert a final publication or authorship decision. The draft assumptions include independent annual aggregates, independent Poisson arrivals, independent marks and a common regularly varying tail index. The two exact Pareto laws after control satisfy the uniform tail relation. With a fixed repeating calendar and fixed reserve, the mean time equivalent concerns increasing net annual capacity. There is no finite-capacity error estimate.

The integrated weights 0.12 and 0.08 are tail coefficients. At equal expenditure, effectiveness is 1 under frequency control and 0.5 under severity scaling. Annual tail minimizers spend €226.37 and €250 first. The leading mean-time terms at net capacity 25 are 341.67 and 264.49 years. A different, continuous-time one-year heuristic with €100,000 opening capital gives about 1.4414% and 1.6419% at those splits. On a €1 grid the frequency heuristic attains its minimum at €240 first, illustrating a change of objective. Independent integration checks the heuristic calculation. The notebook derives an event lower bound using the exact Pareto law. Neither a probability guarantee nor an exact mean follows from the displayed scale.

### Full-unit checks

Run the commands in README.md. The 21 portable tests cover 2,136 slider positions in 33 views, including 762 positions in the final four apps. The notebook check runs 12 separate kernels with 41 figures in total. The browser check follows the whole sequence and opens the menu at mobile width, exercises the quiz and reset controls, compares all notebook downloads with their sources and checks CSV downloads. P02 has a notebook and a short web introduction. Its exercise is intentionally independent of Shiny. A human pedagogical trial and independent scientific review remain open.
