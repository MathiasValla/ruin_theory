# Validation Notebooks

These notebooks provide small, paper-specific numerical reproductions for
methods that were previously validated mostly through internal consistency
checks.

Each notebook asks reviewers to separate comments into three categories:

- mathematical correctness;
- API/usability;
- teaching value.

Current notebooks:

- `markov_modulated_multirisk_reproduction.ipynb`
- `multirisk_ctmc_dividends_reproduction.ipynb`
- `loisel_privault_sensitivity_reproduction.ipynb`
- `inar_binar_byclaim_reproduction.ipynb`

From the repository root, regenerate the notebooks with:

```bash
python scripts/create_validation_notebooks.py
```

Run a lightweight execution check without Jupyter using:

```bash
python scripts/check_validation_notebooks.py
```

## Ultimate ruin

Run the five apps with `python -m ruin_theory.lessons ultimate`. The two final practicals are available from U05.

- [U01 · The equilibrium claim](../../docs/labs/u01.md) · [Notebook](u01_equilibrium_claim.ipynb)
- [U02 · Ladder heights and the geometric sum](../../docs/labs/u02.md) · [Notebook](u02_ladder_heights.ipynb)
- [U03 · Ultimate ruin with exponential claims](../../docs/labs/u03.md) · [Notebook](u03_exponential_ruin.ipynb)
- [U04 · Choosing an initial reserve](../../docs/labs/u04.md) · [Notebook](u04_initial_reserve.ipynb)
- [U05 · Two types of exponential severity](../../docs/labs/u05.md) · [Notebook](u05_severity_mixture.ipynb)
- [U06 · A geometric sum by hand](../../docs/labs/u06.md) · Notebook practical · [Notebook](./u06_geometric_sum.ipynb)
- [U07 · A simulated event versus an ultimate probability](../../docs/labs/u07.md) · Notebook practical · [Notebook](./u07_simulating_ultimate_ruin.ipynb)

## Light tails and risk comparisons

Run `python -m ruin_theory.lessons comparisons` after U07.

- [B01 · The adjustment coefficient](../../docs/labs/b01.md) · [Notebook](b01_adjustment_coefficient.ipynb)
- [B02 · Lundberg’s inequality](../../docs/labs/b02.md) · [Notebook](b02_lundberg_inequality.ipynb)
- [B03 · The Cramér–Lundberg approximation](../../docs/labs/b03.md) · [Notebook](b03_cramer_lundberg.ipynb)
- [B04 · Ordering risks with identical means](../../docs/labs/b04.md) · [Notebook](b04_convex_order.ipynb)
- [B05 · Four insurers with the same expected surplus](../../docs/labs/b05.md) · [Notebook](b05_four_insurers.ipynb)

## Aggregate losses and insurance contracts

Run L01–L06 in order or independently. Each contains three experiments, a doctoral extension and worked solutions. L06 is available from the L05 app. All scenarios are synthetic and deterministic.

## Finite-time ruin and its consequences

Run H01–H07 in order or independently. H02–H05 reuse 4,000 histories with seed 602. H07 uses seed 607 for the main estimate, 707 for the insertion check and 608–617 for ten independent follow-up batches. All accounts are synthetic.

## Discrete time and lattice methods

Run D01–D11 in order. All examples are deterministic. D01–D06 use M1 material, D07–D10 require M2 probability and D11 is a PhD seminar. The notebook-only sessions D03, D06 and D11 are available in D02, D05 and D10.

## Renewal arrivals and alternative risk models

Work through A01–A05, V02, A06–A09. The linked launcher is `python -m ruin_theory.lessons arrivals`. A02, A05 and A07 provide extra notebook downloads. Use an independent kernel for each practical or run the sequence in order. Each account resets the assumptions.

## Interest, targets and dividends

Work through V01–V07 in order. The launcher is `python -m ruin_theory.lessons dividends`. Download V05 and V06 from V04. V02 is shared with A. Review the boundary convention once and continue to V03. The final session compares three payment conventions on the same simulated histories.

## By-claims and serial dependence

Start `python -m ruin_theory.lessons byclaims` to use both apps. I01 links
follow-up costs to a parent and reconciles payment years. I02 reconstructs
one preprint table entry, then studies shared ancestry and pooled ruin.
The research seminar uses primary sources, diagnostics and open questions.
The earlier `inar_binar_byclaim_reproduction.ipynb` is a separate API check.

## Seasons and changing environments

Work through S01–S05 with `python -m ruin_theory.lessons seasons`.
S02 also distributes S03 and S04. Each notebook sets up its own account.
The four M2 sessions have five worked problems each. S05 develops a
research seminar on persistence and selection. S03 generates all daily
records locally. There are no external data dependencies.

## Multiple portfolios

Open G01–G03 with `python -m ruin_theory.lessons groups`. G03 also
distributes G04 and G05. Each notebook defines its own model. G01 and
G02 have five worked problems each. The three seminars that follow use
replication checks, independent calculations and research directions.
G05 bounds truncation error at fixed mesh for the payment defined in G04.
