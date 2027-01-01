# Prevention decisions · P01–P12

**Preliminary teaching edition · M2 for P01–P08 and PhD for P09–P12.** Developed with AI assistance. Independent human review is pending. The cited authors have no implied role in producing or endorsing these materials.

An insurer receives €1,250 in premiums each year. It can buy protection from that same income. Would you spend the same amount to maximize the expected balance and to minimize the chance of ruin?

| Lesson | Decision | Resources |
|---|---|---|
| P01 · Constant prevention in the Gauchon model | Find the profitable range and the best loss ratio. | [Notebook](notebooks/P01.ipynb) and Shiny |
| P02 · Testing a prevention response | Compare activation, a binding budget and a deceptive smooth curve. | [Notebook practical](notebooks/P02.ipynb) with a short introduction in the browser |
| P03 · Profit versus solvency | Choose between two objectives under one contract. | [Notebook](notebooks/P03.ipynb) and Shiny |
| P04 · Targeting large claims | Test the decision at zero capital, then change the reserve. | [Notebook](notebooks/P04.ipynb) and Shiny |
| P05 · Equal expected savings from different claims | Compare the same savings and cost under two frequency interventions. | [Notebook](notebooks/P05.ipynb) and Shiny |
| P06 · Seasonal prevention | Split a required €250 across two half-years. | [Notebook](notebooks/P06.ipynb) and Shiny |
| P07 · Choosing the size of a seasonal budget | Find the free budget and check whether a ceiling binds. | [Notebook](notebooks/P07.ipynb) and Shiny |
| P08 · Delay between spending and effect | Pay for the next season while tracking cash today. | [Notebook](notebooks/P08.ipynb) and Shiny |
| P09 · Evaluating a calendar by finite-time ruin | Estimate a paired gain and test the effect of the starting season. | [Notebook](notebooks/P09.ipynb) and Shiny |
| P10 · Seasonal adjustment coefficients | Compare a minimum loss and a maximum annual coefficient. | [Notebook](notebooks/P10.ipynb) and Shiny |
| P11 · Spending across several years | Allocate €500 over four half-years using backward induction. | [Notebook](notebooks/P11.ipynb) and Shiny |
| P12 · Prevention under very heavy tails | Compare controls when a payment has no finite mean. | [Notebook](notebooks/P12.ipynb) and Shiny |

Read [the study path](STUDY_PATH.md) for a contract-by-contract guide and a final case with answers.

Begin with compound Poisson reserves, expected profit and the geometric sum of equilibrium claims. In the wider course, revisit F08 and U02. U03 and U05 help with the exponential cases. Asmussen and Albrecher (2010), IV.2–3, provides the classical background. Each notebook runs on its own and includes worked solutions. Allow 45 minutes each for P01–P03 and P05–P08, 75 minutes for P04 and 90 minutes each for P09–P12. The three guided questions prepare a separate assessed calculation in each app.

## Run locally

Unzip the folder and open a terminal in it. Use a fresh Python 3.11 environment. Activate it before running these commands.

```sh
python -m pip install -r requirements.txt
python run.py --port 8762
```

Open [the first lesson](http://127.0.0.1:8762/p01/). The menu links all twelve lessons. Select a view, make a prediction, move the slider and check your answer. Read **Lesson Notes** for assumptions. Download the CSV to recover the curve and exact policy markers. Use Ctrl+C to stop the server. A single app also runs with `python run.py P04` or any other app identifier except P02.

P02 is a notebook practical. In a separate terminal with the same environment active, run the following command and choose **Restart Kernel and Run All Cells**.

```sh
jupyter lab notebooks/P02.ipynb
```

Every notebook includes saved figures. It uses only NumPy, SciPy and Matplotlib for the calculations and plots. No private data, article files or installed actuarial package are required for student use.

## Units and comparisons

Time is in years. One mathematical money unit is €1,000. App controls for money use euros. In P01–P04 the CSV records model units except for `control_raw`, which is the displayed slider value. In P04 the first slider is effectiveness a. The other two views fix a at 2 and share the capital slider. Each view specifies its own model. The first three lessons use one stream. P04 matches the initial expected claim cost but changes the severity law.

Ruin requires a strictly negative reserve. P01–P05 use continuous observation over the infinite horizon. P09 gives a continuous-time one-year risk. P12 distinguishes two observation rules. Treat a blank adjustment coefficient in a CSV as undefined. P04 risk gaps are absolute probability differences multiplied by 10,000. The shaded region in P01 includes zero drift. P05 and P09 use fixed-seed Monte Carlo. P06–P08 and P11 study expected costs. P10 studies an annual root. The models do not provide calibrated insurance advice.

In P05 the first view uses the slider as a threshold for a single record height. The other views read it as opening capital. CSV probabilities and standard errors are fractions. Graphs show percentages and the gap is in percentage points. At zero capital, compare simulated probabilities with the theoretical traffic intensities.

P06–P08 use the same calendar. Enter actual euros. Divide a half-year payment by €500 to obtain the annualized rate. The loss weights already reflect duration. In P06 and P08 the second half receives the remainder of €250. P07 chooses an annual total freely or subject to a ceiling. P08 returns to €250 and assumes the previous year used the same calendar. For the cold-start exercise, remove that assumption explicitly.

P09 removes the P08 delay and uses paired simulations. P10 retains the immediate response and compares two severity profiles. P11 moves to a two-year forecast. P12 introduces a separate portfolio with different income and a Pareto tail. For these four CSVs, model probabilities and standard errors are fractions, money fields ending in eur are euros, and the final columns repeat the quantities plotted in the indicated units.

## Reproduce the checks

```sh
python checks/verify.py
python checks/notebooks.py
```

The second command requires the Python 3 Jupyter kernel and does not overwrite your notebooks. The optional package and browser comparisons are described in [Scientific notes](SCIENTIFIC_NOTES.md). See also [BibTeX](references.bib) and [license](LICENSE). The shared interface follows the earlier Ruin Theory practicals. Use the package launcher or run this directory independently.
