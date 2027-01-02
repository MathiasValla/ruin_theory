# ruin-theory

`ruin-theory` is a Python package for numerical and simulation work in ruin
theory. It is currently a public research preview: the API and documentation are
usable, but the package is still under active scientific review and should be
treated as under development.

The package includes classical Cramer-Lundberg formulas, finite-time discrete
recursions, prevention models, red-time diagnostics, Markov-modulated and
multirisk models, heavy-tail asymptotics, and reproducible validation examples.

[Ruin 101](ruin101.md) continues from Foundations and Ultimate ruin to [Light tails and risk comparisons](ruin101.md#light-tails-and-risk-comparisons).

[Aggregate losses and insurance contracts](ruin101.md#aggregate-losses-and-insurance-contracts) adds five interactive lessons and six practicals.

[Finite-time ruin and its consequences](ruin101.md#finite-time-ruin-and-its-consequences) adds five linked apps and seven practicals.

[Discrete time and lattice methods](ruin101.md#discrete-time-and-lattice-methods) adds eight interactive lessons and eleven practicals.

[Renewal arrivals and alternative risk models](ruin101.md#renewal-arrivals-and-alternative-risk-models) includes five apps and nine practicals, with V02 available as a separate bridge.

[Interest, targets and dividends](ruin101.md#interest-targets-and-dividends) includes five apps and seven practicals. V02 is shared with the alternative risk models unit.

[By-claims and serial dependence](ruin101.md#by-claims-and-serial-dependence) pairs an M2 practical with a PhD research seminar. Run `python -m ruin_theory.lessons byclaims`.

[Seasons and changing environments](ruin101.md#seasons-and-changing-environments) covers periodic ruin, storm calibration and Markov regimes. Run `python -m ruin_theory.lessons seasons` for three apps and five notebooks.

[Multiple portfolios](ruin101.md#multiple-portfolios) covers common shocks, reserve allocation and group payments. Run `python -m ruin_theory.lessons groups` for three apps and five notebooks.

## Status

- Development status: alpha / research preview.
- Target software-paper venue: Journal of Statistical Software, subject to
  review and fit.
- Validation approach: every implemented method should be tied to a source
  reference, a test, and a small reproducible numerical result.
- Private source PDFs and books are not part of the public package.

## Reviewer Rubric

Reviewers are asked to distinguish:

- mathematical correctness;
- API/usability;
- teaching value.

## Next Pages

- [Features](features.md)
- [Validation](validation.md)
- [Method Provenance](method_provenance_table.md)
- [References](references.md)
- [Public Release Checklist](public_release_checklist.md)
