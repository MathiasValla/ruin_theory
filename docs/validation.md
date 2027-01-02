# Validation

Validation is organized around small reproducible numerical targets. The goal is
to make the package auditable for a software-paper submission and useful for
teaching.

## Validation Notebooks

The notebooks in `notebooks/validation/` reproduce methods that were previously
validated mainly by internal consistency checks:

- `markov_modulated_multirisk_reproduction.ipynb`
- `multirisk_ctmc_dividends_reproduction.ipynb`
- `loisel_privault_sensitivity_reproduction.ipynb`
- `inar_binar_byclaim_reproduction.ipynb`

Run the notebook code cells without requiring Jupyter:

```bash
python scripts/check_validation_notebooks.py
```

Regenerate the notebooks:

```bash
python scripts/create_validation_notebooks.py
```

## Reproduction Targets

The manuscript and supplementary material should include at least one compact
numerical result for each method family.

| Source family | Small reproducible result | Current artifact |
| --- | --- | --- |
| Dutang, Goulet and Pigeon; `actuar` notes | Adjustment coefficient `0.1667`; exponential ruin table starts at `0.6000` and ends near `1.237e-09`; Beekman-Panjer Pareto bounds match the R notes. | `tests/test_reference_actuar_examples.py`; `examples/r_actuar_package_python.py` |
| Classical Cramer-Lundberg / Asmussen-Albrecher | For `lambda=3`, `c=1`, exponential rate `5`, `psi(u)=0.6 exp(-2u)` and adjustment coefficient `R=2`. | `tests/test_formulas.py`; `examples/quickstart.py` |
| Phase-type and matrix-analytic methods | One-phase PH/ME representations reduce to the exponential formula; two-branch PH matches the hyperexponential formula `(24 exp(-u)+exp(-6u))/35`. | `tests/test_formulas.py`; `tests/test_matrix_analytic.py` |
| Goffard-Loisel-Pommeret orthogonal-polynomial ultimate ruin approximation | Exponential case with `lambda=3`, `c=1`, exponential rate `5`: order-0 Laguerre approximation equals exact values `[0.6, 0.0812011699, 0.0109893833, 0.00002723996]` at reserves `[0,1,2,5]`; compound-geometric moments are `[1.0,0.3,0.3]`. | `tests/test_polynomial_expansion.py`; `examples/orthogonal_polynomial_ruin.py` |
| Goffard-Sarantsev level-dependent Levy-driven convergence rates | Compound-Poisson gamma-claim example with safety loading `eta=0.1`, premium `2.2` and zero diffusion gives `lambda_star=0.0312707` and convergence rate `0.00319329`; gap bound at horizons `[0,1]` with moment `3` is `[4.0,3.98724721]`. | `tests/test_levy_driven.py`; `examples/levy_convergence_rate.py` |
| Goffard ordered exit and Goffard-Lefevre ordered/dual-risk models | Uniform order-statistic rectangle check gives `0.5`; deterministic ordered two-sided survival is `0.9997623443` in the Poisson example; Poisson-exponential dual-risk atom is `exp(-1)=0.3678794412` and the CDF at `t=1` equals the atom. | `tests/test_ordered_risk.py`; `examples/ordered_risk_models.py` |
| Seal/Takacs/Picard-Lefevre/De Vylder finite-time formulas | De Vylder deterministic-claim table: ruin probabilities `0.765864440648`, `0.039901595038`, `0.000692886838`, `0.000004740559`, `0.000000014338` for reserves `0,5,10,15,20`. | `tests/test_finite_discrete.py`; `examples/finite_time_discrete_ruin.py` |
| Rulliere-Loisel / Lefevre-Loisel boundary formulas | Boundary recursion and generalized Appell computation reproduce the linear-boundary inventory formula for the same claim PMF and horizon. | `tests/test_finite_discrete.py` |
| Non-homogeneous finite-horizon discrete-time recursions | Two-period hand check gives ruin probability `0.75`; discount factors `[1.0, 1.1, 1.32]` for interest rates `[0.1, 0.2]`. | `tests/test_finite_discrete_time.py`; `examples/finite_discrete_time_castaner.py` |
| Interest-force and win-first formulas | Positive interest-force exponential formula matches the Segerdahl-style integral to relative tolerance `1e-12`; win-first probability equals `phi(u)/phi(u+v)`. | `tests/test_interest.py` |
| Dividend-barrier formulas | Barrier period-count PMF with hit probability `0.6` and continuation probability `0.25` is `[0.4, 0.45, 0.1125, 0.028125, 0.00703125]`. | `tests/test_dividends.py`; `examples/barrier_dividends.py` |
| Red time and reserve allocation | Piecewise-linear path `[1,-1,-2,2]` over times `[0,1,2,3]` has time-in-red `2.0` and negative area `2.25`; exponential closed forms satisfy the Loisel derivative identity. | `tests/test_red_time.py`; `examples/red_time_allocation.py` |
| Gerber-Shiu discounted penalties | Default Gerber-Shiu penalty recovers ruin probability; exponential closed form matches ultimate ruin; Poisson first-claim probability is reproduced. | `tests/test_gerber_shiu.py`; `examples/gerber_shiu_diagnostics.py` |
| Markov-modulated multirisk common shocks | One-period two-line manual check gives `any_line=0.75`, `total=0.25`, `hybrid=0.25`; positive-dependence impact is `-0.25`. | `notebooks/validation/markov_modulated_multirisk_reproduction.ipynb`; `tests/test_markov_modulated.py` |
| Multirisk CTMC dividends and insolvency penalties | One-line barrier case has state count `2`, expected time to ruin `0.5`, ruin probability `1.0`, expected dividends `[1.5]`, expected deficit `[1.0]`. | `notebooks/validation/multirisk_ctmc_dividends_reproduction.ipynb`; `tests/test_multirisk_dividends.py` |
| Gauchon et al. (2020) constant prevention | Exponential-frequency optimum matches `c - 1/a`; expected-surplus optimum matches `log(a)/a` in the test parameterization. | `tests/test_prevention_optimization.py`; `examples/matrix_analytic_prevention.py` |
| Gauchon et al. (2021) two-claim prevention | Zero-surplus usefulness condition returns positive prevention and the optimized large-claim arrival rate decreases relative to no prevention. | `tests/test_prevention_optimization.py`; `examples/matrix_analytic_prevention.py` |
| Seasonal and dynamic prevention | No-seasonality case returns a flat calendar; lagged prevention shifts spending one period before the pressure peak; projected-log KKT rule is reproduced. | `tests/test_prevention_optimization.py`; `examples/matrix_analytic_prevention.py` |
| KLR worsening-risk and regular-variation asymptotics | KLR table for speeds `[0.01,0.02,0.05,0.1,0.2]`: shape values near `[0.497,0.351,0.222,0.157,0.111]`; scale values near `[0.124,0.147,0.185,0.220,0.262]`. | `tests/test_climate_change.py`; `tests/test_regular_variation.py` |
| Loisel-Privault sensitivity | IBP estimator for `d psi(u,T)/du` agrees with finite differences of the exact exponential finite-time formula at `u=[0.5,1.0,1.5]` within four Monte Carlo standard errors. | `notebooks/validation/loisel_privault_sensitivity_reproduction.ipynb`; `tests/test_simulation.py` |
| Panjer recursion and loss-model discretization | Degenerate severities reproduce exact binomial, Poisson-thinning, geometric and negative-binomial count laws; TVaR/quantile conventions are checked. | `tests/test_aggregate.py`; `tests/test_loss_utilities.py` |
| INAR/BINAR by-claim simulations | INAR expected by-claim counts for four periods are `[11.0, 11.1, 11.11, 11.111]`; BINAR expected counts match the matrix recursion. | `notebooks/validation/inar_binar_byclaim_reproduction.ipynb`; `tests/test_integer_byclaims.py` |
| Package-level public API and plotting | Public API smoke tests verify exported names; plotting tests ensure diagnostics return Matplotlib axes without requiring display backends. | `tests/test_public_api.py`; `tests/test_plotting.py` |

## Light tails and risk comparisons

See [B01–B05](ruin101.md#light-tails-and-risk-comparisons).
`tests/test_comparison_lessons.py` checks admissible roots, the minimal
capital blocks, the U05 two-rate formula and the B04 pathwise coupling.
For B05 the same 20,000 sets give both the ten-year peak and first
passage times from €3,000. Seed 505 is separate from the F08 cohort.
The B05 notebook checks the four ten-year estimates against independent
package simulations with seeds 605–608, 3,000 paths each. Five combined
standard errors provide a regression tolerance. The 95% Wilson intervals
are marginal and pointwise. The two matched contrasts use the sample
variance of the differences. No simultaneous coverage is claimed.

Run `python scripts/check_validation_notebooks.py`. With the comparisons
launcher running, use `node scripts/check_comparisons_browser.cjs` with
Chrome and Playwright installed for the linked browser check.

## Aggregate losses and insurance contracts

The L unit compares count conditioning with the package recursion, enumerates 256 ordered years for annual pricing and checks the conditional allocation of atoms. Retained roots are checked against the exponential moment equation. Rank premiums are independently computed by enumeration and binomial integration. Run `python -m pytest tests/test_contract_lessons.py`. Run the linked contracts unit and then `node scripts/check_contracts_browser.cjs` with Chrome and Playwright installed.

## Finite-time ruin and its consequences

The H unit audits the quadrature at zero reserve using the ballot identity, checks the three-claim ledger analytically and compares discounted penalties against finite and lifetime targets. H07 preserves a missed pointwise interval and verifies the weight by direct insertion. Run `python -m pytest tests/test_horizon_lessons.py`. Start the linked horizons unit and run `node scripts/check_horizons_browser.cjs` with Chrome and Playwright installed.

## Discrete time and lattice methods

Run `python -m pytest tests/test_lattice_lessons.py`. Compare period-end states with enumeration, nested rounding intervals with an integral, exponential moments with the original probabilities, and continuous monitoring with the ballot formula and explicit inverse dates. D11 also compares rational state polynomials with the inventory and studies near cancellation. Run `node scripts/check_lattice_browser.cjs` with Chrome and Playwright installed while the linked unit is running. Standalone checks take a lesson code as argument.

## Renewal arrivals and alternative risk models

Run `python -m pytest tests/test_arrival_lessons.py`. Independent checks
include a first-step integral for V02, a gamma series for dual exits and a
killed continuous-time walk for A09. In A06 the endpoint test is inclusive.
The notebooks include reproducible simulations, truncation diagnostics
and boundary counterexamples. Run `python scripts/check_validation_notebooks.py`
for the code cells. For the interactive tests launch `python -m ruin_theory.lessons arrivals`
and use `node scripts/check_arrivals_browser.cjs` with Playwright and Chrome.
For a standalone check, launch the individual app and pass its code to the script.

## Interest, targets and dividends

Use `python -m pytest tests/test_dividend_lessons.py`. Independent checks
include quadrature of the survival derivative in V01, integrated level hazards
in V03, a system retaining the claim convolution in V04, a bounded gamma
mixture in V06 and a boundary identity for cash at positive force in V07.
The notebooks include seeded checks using five-standard-error diagnostics.
Run `python scripts/check_validation_notebooks.py` to execute the code cells.
Launch `python -m ruin_theory.lessons dividends` and use
`node scripts/check_dividends_browser.cjs` with Playwright and Chrome.
For a standalone check, launch the individual app and pass its code to the script.
The A and V checks both exercise V02 with different navigation and downloads.

## By-claims and serial dependence

Run `python -m pytest tests/test_byclaim_lessons.py` and the two student
notebooks. [I01](labs/i01.md) checks payment conservation on each history
and a covariance of 1.8 using known means. [I02](labs/i02.md) checks
geometric transients, the effect of the last review and both first and
second moments under bivariate thinning. Its independent bill-by-bill
simulation checks the conditional gamma implementation.

With seed 2206, 200,000 histories and ten reviews the estimate at initial
capital 10 is 0.244045. The 99% Wilson interval is [0.241580, 0.246527].
The corresponding preprint cell is 0.244 with reported margin 0.00111.
Neither estimate is exact. See [the source notes](references.md#by-claims-and-discrete-dependence).

With `python -m ruin_theory.lessons byclaims` running, use
`node scripts/check_byclaims_browser.cjs` with Playwright and Chrome.
The check covers both modes of I01, three I02 views, responsive layouts,
navigation, downloads and the absence of grading controls in I02.

## Seasons and changing environments

Use `python -m pytest tests/test_season_lessons.py` and execute S01–S05.

- S01 checks annual first passage against an exact formula and paired simulations. The Early minus Late difference is 0.6/e.
- S02 compares exact inventory and boundary probabilities with independently integrated mark intensities. It distinguishes a boundary crossing from a review at the same time.
- S03 reconciles each fitted monthly loss to capped daily totals. Nine years train the model. The tenth is held out. The tests include an entirely quiet year.
- S04 checks row sums, the stationary law, a semigroup identity and simulated hidden returns.
- S05 verifies the forward recursion against backward conditioning, enumeration through four reviews and a closed form for first failure at review three. At 70% persistence and eight reviews, the stationary mixture has ruin probability 0.374404.

With `python -m ruin_theory.lessons seasons` running, use
`node scripts/check_seasons_browser.cjs` with Playwright and Chrome.
The checks cover the seven interactive views, the two shared seminar
controls, CSV units, navigation, downloads and mobile widths.

## Multiple portfolios

Run `python -m pytest tests/test_group_lessons.py` and execute G01–G05.

- G01 verifies all three stopping events by independent enumeration and checks the conditional targets on paths continued after a deficit.
- G02 compares the analytic formulas with sums of independent Poisson masses and with the package vector recursion. Check separate and pooled failure at a shared intensity of 0.6 against independence.
- G03 compares the projected analytic solution, an active-set search, a grid and a bounded scalar minimisation. It distinguishes the printed numbers in Loisel's 2004 thesis from the minima of its displayed unweighted formula.
- G04 checks undiscounted occupation rewards against 30,000 simulated paths with seed 404. Five Monte Carlo standard errors are used as a regression tolerance. Expected time is bounded by four years.
- G05 tests a second generator against the package with clipping, then records nonfatal boundary exits separately. At depth 32 and 48 years the midpoint error due to these two truncations is bounded by 0.000163 in thousands of euros at unit mesh. This excludes floating-point and drift discretisation error.

With `python -m ruin_theory.lessons groups` running, use `node scripts/check_groups_browser.cjs` with Playwright and Chrome. It covers seven views, desktop and mobile layouts, navigation, conditional grading, both seminar controls, CSV exports and all five notebook downloads.
