# ruin-theory

`ruin-theory` is a Python package for classical and renewal risk processes.

> **Development status.** This package is public but still under active
> scientific review. The current release should be treated as an alpha /
> research-preview implementation: APIs may change, validation notebooks are
> being expanded, and methods should be cited together with their original
> scientific sources.

> **AI/Codex assistance disclosure.** Parts of the code, documentation,
> validation planning and manuscript-support material were prepared with
> assistance from OpenAI Codex under Mathias Valla's supervision. Scientific
> responsibility, validation, review decisions and final manuscript content
> remain with the human authors/contributors.

[Ruin 101 student lessons](docs/ruin101.md) include Shiny for Python apps and notebooks with worked solutions. Install the optional tools with `python -m pip install -e ".[lessons,notebooks]"` and start with `python -m ruin_theory.lessons foundations`.

After Ultimate ruin, start [Light tails and risk comparisons](docs/ruin101.md#light-tails-and-risk-comparisons) with `python -m ruin_theory.lessons comparisons`.

Start [Aggregate losses and insurance contracts](docs/ruin101.md#aggregate-losses-and-insurance-contracts) with `python -m ruin_theory.lessons contracts`. L01–L05 have Shiny apps and notebooks. L06 is a notebook on rank reinsurance.

Start [Finite-time ruin and its consequences](docs/ruin101.md#finite-time-ruin-and-its-consequences) with `python -m ruin_theory.lessons horizons`. H01 and H07 are notebook practicals available from H02 and H06.

Start [Discrete time and lattice methods](docs/ruin101.md#discrete-time-and-lattice-methods) with `python -m ruin_theory.lessons lattice`. D03, D06 and D11 are notebook practicals available from D02, D05 and D10.

Start [Renewal arrivals and alternative risk models](docs/ruin101.md#renewal-arrivals-and-alternative-risk-models) with `python -m ruin_theory.lessons arrivals`. Use V02 between A05 and A06 for the two-sided exit calculation.

Start [Interest, targets and dividends](docs/ruin101.md#interest-targets-and-dividends) with `python -m ruin_theory.lessons dividends`. V02 is shared with A. Open V05 and V06 from V04.

[By-claims and serial dependence](docs/ruin101.md#by-claims-and-serial-dependence) pairs an M2 practical with a PhD research seminar. Run `python -m ruin_theory.lessons byclaims`.

[Seasons and changing environments](docs/ruin101.md#seasons-and-changing-environments) covers periodic ruin, storm calibration and Markov regimes. Run `python -m ruin_theory.lessons seasons` for three apps and five notebooks.

[Multiple portfolios](docs/ruin101.md#multiple-portfolios) covers common shocks, reserve allocation and group payments. Run `python -m ruin_theory.lessons groups` for three apps and five notebooks.

The first release focuses on a reliable computational core:

- Cramer-Lundberg and Sparre-Andersen reserve processes.
- Severity distributions with moment, survival, Laplace and MGF helpers.
- Prevention programs acting on claim frequency and/or claim severity.
- By-claims and independent capital injections in simulation.
- Loss moments, coverage transformations and lattice discretization.
- Aggregate-loss distributions by Panjer recursion, with VaR and TVaR helpers.
- Exact Cramer-Lundberg formulas where implemented; simulation otherwise.
- Orthogonal-polynomial ultimate ruin approximations for light-tailed
  Cramer-Lundberg models.
- Levy-driven and jump-diffusion finite-to-ultimate convergence-rate
  diagnostics.
- Ordered risk, order-statistic point processes and dual-risk ruin-time
  formulas.
- Monte Carlo estimators, trajectory simulation and plotting diagnostics.
- Loisel-Privault finite-time sensitivity estimates via integration by parts.

The package is being built from the notation and computational priorities in
Asmussen and Albrecher, *Ruin Probabilities*, Lefevre's ruin-theory notes, and
published actuarial software examples used as numerical reference checks.
Private reference PDFs, books and manuscript drafts are intentionally not part
of the public package or release artifacts.

## Minimal installation and first check

Python 3.10 or later is required. The runtime dependencies are NumPy, SciPy
and Matplotlib; pip installs them automatically, including their own dependencies.
No AI service, account, API key, Claude Code, Codex, ECC or Deep Clean / cleanse
tool is required to install, run or review this package.

From a source checkout, create a virtual environment and activate it:

```bash
git clone https://github.com/MathiasValla/ruin_theory.git
cd ruin_theory
python -m venv .venv
```

On macOS/Linux, activate with `source .venv/bin/activate`. On Windows PowerShell,
use `.venv\Scripts\Activate.ps1`. Use `python3` instead of `python` when needed
to select Python 3.10 or later.

```bash
python -m pip install -e .
python -m pip check
python examples/check_installation.py
```

The check prints dependency versions, checks an exponential reference case,
runs a small finite-horizon simulation and renders a plot in memory without
opening a window or writing files. Its final line should be `INSTALLATION OK`.
This checks the basic installation, not the scientific validity of every method.
No notebook, documentation or development extra is needed for this first step.

## Documentation

- [Feature documentation](docs/features.md): models, distributions, prevention,
  by-claims, formulas, simulation and plots, with arguments and minimal code
  examples.
- [Reproducing R actuar examples](docs/reproduce_r_actuar_package.md): Python
  reproductions of the ruin-theory examples in `R_actuar_package.pdf`.
- [Scientific references](docs/references.md): full citations and
  acknowledgments.
- [Validation plan](docs/validation.md): small reproducible numerical targets
  and paper-specific validation notebooks.
- [September 2026 code review](docs/code_review_2026_09.md): numerical corrections,
  measured performance, verification results and remaining scientific limitations.
- [Public release checklist](docs/public_release_checklist.md): PyPI, docs,
  coverage, Zenodo and private-resource checks before release.
- [INAR/BINAR by-claim examples](examples/inar_binar_byclaim_examples.py):
  reproducible discrete by-claim simulations and plots.
- [Gerber-Shiu diagnostics example](examples/gerber_shiu_diagnostics.py):
  finite-horizon discounted penalties with deficit/surplus plots.
- [Dividend-barrier diagnostics example](examples/barrier_dividends.py):
  barrier hitting probabilities, cumulative dividends and ruin-time plots.
- [Time-in-red allocation example](examples/red_time_allocation.py):
  Loisel red-time curves, negative-area criteria and reserve-allocation plots.
- [Markov-modulated common shocks example](examples/markov_modulated_common_shocks.py):
  finite-time multirisk recursion, solvency regions and dependence-impact plots.
- [Multirisk dividend-penalty example](examples/multirisk_dividend_penalties.py):
  CTMC approximation of dividends, insolvency penalties and ruin-state
  diagnostics.
- [Climate-change ruin example](examples/climate_change_ruin.py): worsening
  Pareto risk simulations, KLR asymptotics and inassurability diagnostics.
- [Infinite-mean regular-variation example](examples/infinite_mean_regular_variation.py):
  tail-ratio diagnostics, KLR one-big-jump approximations and premium-growth
  calibration.
- [Finite-mean regular-variation example](examples/finite_mean_regular_variation.py):
  Karamata equilibrium-tail equivalents, subexponential ruin asymptotics and
  tail-ratio diagnostics.
- [Matrix-analytic prevention example](examples/matrix_analytic_prevention.py):
  matrix-exponential ruin, PH renewal counts, closed Gerber-Shiu transforms,
  dynamic seasonal prevention and two-claim prevention plots.
- [2026 prevention reproductions](examples/prevention_paper_reproductions.py):
  fixed/free seasonal allocations, adjustment roots and annual heavy-tail
  experiments, with smoke and paper-sized modes.
- [Prevention validation scope](docs/prevention_2026_validation.md):
  source cases, independent numerical checks and private storm-data adapter.
- [Loisel-Privault sensitivity example](examples/loisel_privault_sensitivity.py):
  integration-by-parts infimum-density curves, exponential finite-difference
  validation and Pareto heavy-tail diagnostics.
- [Orthogonal-polynomial ruin example](examples/orthogonal_polynomial_ruin.py):
  Laguerre ultimate-ruin approximations and error plots against an exact
  exponential benchmark.
- [Levy convergence-rate example](examples/levy_convergence_rate.py):
  finite-to-ultimate exponential convergence rates for Levy-driven and
  jump-diffusion risk processes.
- [Ordered risk models example](examples/ordered_risk_models.py): two-sided
  ordered-model survival, win-first densities and dual-risk ruin-time
  densities.
- [Validation notebooks](notebooks/validation/README.md): compact notebooks
  for Markov-modulated multirisk, multirisk CTMC dividends, Loisel-Privault
  sensitivity and INAR/BINAR by-claims.

## Public Package Preparation

The repository includes the scaffolding needed for a public software-paper
package:

- PyPI-oriented metadata in `pyproject.toml`;
- a MkDocs documentation site (`mkdocs.yml`, `docs/`);
- GitHub Actions CI with tests, coverage, docs build and validation-notebook
  execution;
- `CITATION.cff` and `.zenodo.json` metadata templates;
- a contribution guide with the reviewer rubric:
  mathematical correctness, API/usability and teaching value.

Before a public release, confirm the repository URL, build artifacts, Zenodo
DOI, PyPI package name and private-resource exclusions using
`docs/public_release_checklist.md`.

## Quick start

```python
import numpy as np
from matplotlib import pyplot as plt
from ruin_theory import (
    CramerLundbergProcess,
    estimate_ruin_probability,
    exponential,
    simulate_terminal_reserves,
    ultimate_ruin_exponential,
)

claims = exponential(rate=5.0)
model = CramerLundbergProcess(
    initial_capital=2.0,
    premium_rate=1.0,
    claim_arrival_rate=3.0,
    claim_distribution=claims,
)

surplus = np.array([0.0, 1.0, 2.0])
estimate = estimate_ruin_probability(model, horizon=10.0, n_simulations=5_000, seed=123)
terminal_reserves = simulate_terminal_reserves(model, horizon=10.0, n_simulations=5_000, seed=123)
print(ultimate_ruin_exponential(model, u=surplus))
print(f"Estimated P(ruin by 10): {estimate.probability:.3f}")
print(f"5% terminal reserve quantile: {np.quantile(terminal_reserves, 0.05):.3f}")
```

The same pieces can be visualized with the plotting helpers:

```python
from ruin_theory import plot_path, plot_ruin_curve, plot_ruin_time_histogram, simulate_path

u = np.linspace(0.0, 8.0, 100)
probabilities = ultimate_ruin_exponential(model, u)
estimate = estimate_ruin_probability(model, horizon=10.0, n_simulations=5_000, seed=123)
path = simulate_path(model, horizon=10.0, seed=123)

_, axes = plt.subplots(1, 3, figsize=(12, 3.5), constrained_layout=True)
plot_path(path, ax=axes[0])
plot_ruin_curve(u, probabilities, ax=axes[1], label="ultimate")
plot_ruin_time_histogram(estimate, ax=axes[2])
plt.show()
```

## Current scope

This first development pass prioritizes a correct, extensible core over a broad
catalog of closed forms. Implemented formula paths currently cover classical
Cramer-Lundberg primary-claim models with linear severity scaling:

- ultimate ruin for exponential and hyperexponential severities;
- ultimate ruin for phase-type severities in the Cramer-Lundberg model;
- finite-time ruin for exponential severities;
- exact finite-time ruin for integer-valued claim sizes and real reserves by stable
  Seal/Takacs formulas, Picard-Lefevre's formula and inventory recursions;
- exact finite-time inventory recursions for deterministic increasing
  boundaries, automatic inverse crossing dates and non-homogeneous Poisson
  arrival means or interval claim-size intensity measures;
- finite-horizon non-homogeneous discrete-time ruin recursions with discounted
  premiums, lower/upper discretization bounds, dependent or exchangeable claim
  scenarios, surplus/deficit-at-ruin distributions and periodwise Lundberg
  bounds;
- Picard-Lefevre generalized-Appell base polynomials, coefficients and
  homogeneous finite-time boundary formulas;
- constant-interest exponential ruin, double-barrier win-first probabilities,
  maximum-before-default hazards and sensitivity plots;
- horizontal dividend-barrier analytics, geometric/renewal dividend
  distributions, path simulation and comparison plots;
- time-in-red and integrated-negative-part diagnostics, Loisel derivative
  identity checks, Poisson-exponential infinite-horizon closed forms and
  optimal reserve allocation by equalizing active-line red times;
- Markov-modulated multirisk finite-time recursions with common shocks,
  arbitrary solvency regions, statewise vector compound-Poisson increments and
  dependence-impact plots;
- multirisk dividend and insolvency-penalty CTMC approximations with branch
  barriers, status-dependent premium interactions, ruin-state distributions and
  convergence diagnostics;
- worsening-risk and climate-change Pareto models with shape or scale drift,
  KLR finite-capital asymptotics, finite-time Monte Carlo, time to
  inassurability and infinite-mean premium-growth asymptotics;
- infinite-mean regularly varying risk models, one-big-jump tail integrals,
  `beta > 1 / alpha` diagnostics and polynomial premium-growth calibration;
- finite-mean regularly varying tails with exact or quadrature equilibrium
  tails, Karamata integrated-tail equivalents, subexponential ruin asymptotics
  and comparison plots;
- matrix-exponential severity laws beyond standard phase-type representations,
  with validated density/survival grids and ultimate ruin probabilities through
  the Pollaczek-Khinchine matrix tail;
- orthogonal-polynomial/Laguerre approximations for ultimate ruin probabilities
  in light-tailed Cramer-Lundberg models, with reusable fitted coefficients and
  error plots against known benchmarks;
- phase-type inter-arrival convolutions, finite-horizon renewal count laws and
  Sparre-Andersen count-mixture ruin probabilities;
- level-dependent Levy-driven risk-process diagnostics, including compound
  Poisson, gamma-process and inverse-Gaussian subordinators, diffusion terms,
  optimized exponential convergence rates and finite-to-ultimate gap bounds;
- order-statistic point processes, ordered two-sided exit probabilities,
  ordered win-first density kernels for gamma-family severities and dual-risk
  ruin-time formulas for Poisson-exponential or mixed-Poisson profit arrivals;
- exponential closed-form Gerber-Shiu transforms for discounted ruin and
  deficit moments, plus the phase-type/matrix-exponential ultimate ruin
  transform as the zero-discount, unit-penalty matrix case;
- Lundberg adjustment coefficients, bounds and light-tail asymptotics;
- Pollaczek-Khinchine Monte Carlo via equilibrium claim sampling;
- discrete Pollaczek-Khinchine/Panjer approximations for ultimate ruin;
- limited moments, coverage transformations and severity discretization;
- Panjer aggregate distributions for Poisson, binomial, geometric and
  negative-binomial frequencies;
- constant prevention optimization for ruin probability, adjustment coefficient
  and expected surplus in the Gauchon et al. (2020) model, with custom convex
  decreasing prevention-response functions;
- periodic prevention calendars with projected-log KKT allocation for
  exponential responses, constrained optimization for custom response functions,
  lagged calendars, annual Lundberg/net-profit helpers and heavy-tail
  tail-pressure optimization;
- finite-horizon dynamic seasonal prevention calendars with arbitrary convex
  decreasing response functions and budget carry-over;
- two-claim-type prevention following Gauchon et al. (2021), where prevention
  acts on the large-claim frequency and optimizes zero-surplus, adjustment-root
  or heavy-tail large-claim objectives;
- discrete-time INAR/BINAR by-claim simulation, ruin estimation and
  diagnostics;
- Gerber-Shiu discounted penalty diagnostics with deficit-at-ruin and
  surplus-before-ruin plots;
- Loisel-Privault integration-by-parts density estimation for the running
  infimum, yielding direct finite-time ruin sensitivity
  `d psi(u,T) / du` without finite differences, with plots for density or
  derivative diagnostics;
- De Vylder three-moment approximation for supported severity families.

Sparre-Andersen arrivals, by-claims, INAR/BINAR dependent by-claims, capital
injections and nonlinear prevention are available in simulation and prevention
optimization.
Fully general discounted matrix-valued Gerber-Shiu penalties remain planned
beyond the current exponential closed form and matrix ultimate-ruin transform.
Premium-dependent finite-time dynamics and richer
matrix-valued dependence solvers remain planned beyond the current lattice
finite-time formulas; the detailed finite-time implementation roadmap is in
`docs/features.md`.
Jump-diffusion infimum-density formulas suggested by Loisel and Privault
remain future work because the article's representation still requires
additional bridge-density computation to become a practical package routine.
For ordered risk models, exact deterministic-claim two-sided recursions and
Monte Carlo conditional integration for continuous severities are implemented;
fully deterministic high-dimensional quadrature for arbitrary continuous
severities remains planned.

## Scientific references

Core references include Lundberg (1903, 1926), Cramer (1930, 1955), Sparre
Andersen (1957), Gerber (1979), Rolski et al. (1999), and Asmussen and
Albrecher (2010). Numerical validation examples and software comparisons cite
Dutang, Goulet and Pigeon (2008) and Goulet's `actuar` ruin-theory notes.
Finite-time discrete formulas follow Picard and Lefevre (1997, 1998),
Rulliere and Loisel (2004), Seal (1969), Takacs (1962), De Vylder (1999),
Ignatov, Kaishev and Krachunov (2001), and the finite-horizon reviews and
extensions by Lefevre and Loisel.
Finite-time sensitivity and infimum-density Monte Carlo follows Loisel and
Privault's integration-by-parts representation.
Orthogonal-polynomial ultimate-ruin approximations follow the Laguerre
expansion approach of Goffard, Loisel and Pommeret. Levy-driven convergence
diagnostics follow Goffard and Sarantsev. Ordered risk and dual-risk formulas
follow Goffard's ordered exit work and Goffard and Lefevre's ordered/dual-risk
duality results.
Time-in-red and reserve-allocation diagnostics follow dos Reis (1993), Gerber
(1988), Loisel (2005), and Dickson and dos Reis (1996).
Markov-modulated multirisk common-shock recursions and dependence diagnostics
follow Picard, Lefevre and Coulibaly (2003), Loisel (2004, 2005), and related
work by Cossette, Landriault and Marceau.
Multirisk dividend and insolvency-penalty approximations follow Asmussen and
Kella (2000), Frostig (2004), and Loisel's 2005 ISFA working paper on
Markov-modulated multirisk models with common shocks.
Worsening-risk and infinite-mean claim asymptotics follow Kortschak, Loisel
and Ribereau's climate-change ruin model. Finite-mean regular-variation
equilibrium-tail equivalents and tail-ratio diagnostics use Bingham, Goldie
and Teugels' Karamata theory and standard big-jump asymptotics.
Prevention features are guided by Ehrlich and Becker (1972), Gauchon et al.
(2020, 2021), Schmidli (2008), and the seasonal-prevention manuscript by
Minier, Valla and Lefevre, with heavy-tail periodic prevention following the
2026 manuscript by Valla et al.

Claude Lefevre's lecture notes and comments helped orient the mathematical
reading for this project; formal references cite the original scientific
sources. We thank Claude Lefevre for the notes, discussions and guidance.
