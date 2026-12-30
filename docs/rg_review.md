# Romain's First Review: RG1/RG2

This note separates API conventions from numerical failures. No change to
authorship, educational material or release status is implied.

## 1. Prevention Without a Positive Safety Loading

The constant-prevention optimizer still returns the best loss ratio even if
the selected policy has no positive safety loading. It now emits a
PreventionResponseWarning explicitly stating that ultimate ruin is certain
for that policy. It does not claim that a numerical search proves global
infeasibility for an arbitrary user-defined response.

## 2. Weibull Adjustment Coefficient

The Weibull factory previously provided no MGF. It now integrates the
exponential-variable representation X = scale E^(1/shape). The integrand is
centered at its mode to limit overflow. Shape one uses the exponential
closed form. For shape below one the positive-argument MGF is infinite:
there is no positive classical adjustment coefficient. This is not a
missing optimizer result to be filled with a finite number.

## 3. Response Smoothness

The coarse-grid C2 warning incorrectly flagged a steep exponential. A
second grid now checks whether the apparent curvature jump decreases
under refinement before warning. This remains a diagnostic, not a
mathematical smoothness certificate. The existing kink regression is
retained. Python normally suppresses repeated identical warnings from
the same source location; this is not state retained by the optimizer.
Reviewers can use warnings.simplefilter("always") locally to see repeats.
The package does not change application-wide warning filters.

## 4. Initial Capital and the Two-Claim Objective

The default objective="zero_surplus" deliberately minimizes ruin at zero
capital. initial_capital sets the returned model's capital; it does not
change that objective. This explains the constant prevention amount.
A nonzero supplied capital now triggers an explanatory warning.

Use objective="ruin_probability" to minimize exact ultimate ruin at the
supplied capital for exponential components. The numerical objective uses
the equivalent diagonal phase-type representation to avoid fragile
hyperexponential residue evaluations near the feasibility boundary.
Other claim components are rejected explicitly for this new objective.
The adjustment_coefficient objective is asymptotic and is not generally
the finite-capital ruin optimum.

## 5. Adjustment Roots Close to an MGF Pole

Two exponential components admit a quadratic after factoring out the
zero root. The implementation uses its cancellation-resistant root
formula in a local 70-digit decimal context. Optimization minimizes the
logarithmic distance to the nearest active pole rather than maximizing
a float root that may round to the same value over many policies.
The returned root remains a float; it cannot encode arbitrarily small
distances to the pole. In Romain's comparison script M2 also needs to
be replaced with Mu_2.

## 6. Panjer After Two-Claim Optimization

The returned mixture already supplied a mean, CDF and MGF, but the
equilibrium-tail dispatcher did not recognize its distribution name.
Mixture metadata now retains component distributions, and its equilibrium
tail combines component equilibrium tails weighted by weight times mean,
divided by the mixture mean. Panjer therefore accepts the optimized model.
Grid discretization and tail truncation remain approximation errors.

## Regression Checks

tests/test_rg_review.py checks the six reports, including:

- independent quadrature for Weibull MGFs;
- repeated steep-response validation without spurious C2 warnings;
- independent bounded exact-ruin optimization at five capital values;
- five near-pole parameter cases against decimal reference optimization;
- finite, monotone Panjer results from an optimized two-claim model.

These are reproducible Python reference checks, not a rerun of Romain's
independent R implementation or a replacement for his scientific review.
