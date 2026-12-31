# Prevention decisions · P01–P04

**Preliminary M2 teaching edition with doctoral extensions.** Developed with AI assistance. Independent human review is pending. The cited authors have no implied role in producing or endorsing these materials.

An insurer receives €1,250 in premiums each year. It can buy protection from that same income. Would you spend the same amount to maximize the expected balance and to minimize the chance of ruin?

| Lesson | Decision | Resources |
|---|---|---|
| P01 · Constant prevention in the Gauchon model | Find the profitable range and the best loss ratio. | [Notebook](notebooks/P01.ipynb) and Shiny |
| P02 · Testing a prevention response | Compare activation, a binding budget and a deceptive smooth curve. | [Notebook practical](notebooks/P02.ipynb) with a short introduction in the browser |
| P03 · Profit versus solvency | Choose between two objectives under one contract. | [Notebook](notebooks/P03.ipynb) and Shiny |
| P04 · Targeting large claims | Test the decision at zero capital, then change the reserve. | [Notebook](notebooks/P04.ipynb) and Shiny |

Begin with compound Poisson reserves, expected profit and the geometric sum of equilibrium claims. In the wider course, revisit F08 and U02. U03 and U05 help with the exponential cases. Asmussen and Albrecher (2010), IV.2–3, provides the classical background. Each notebook runs on its own and includes worked solutions. Allow 45 minutes each for P01–P03 and 75 minutes for P04, with additional time for doctoral extensions.

## Run locally

Unzip the folder and open a terminal in it. Use a fresh Python 3.11 environment. Activate it before running these commands.

```sh
python -m pip install -r requirements.txt
python run.py --port 8756
```

Open [the first lesson](http://127.0.0.1:8756/p01/). The menu links all four lessons. Select a view, make a prediction, move the slider and check your answer. Read **Lesson Notes** for assumptions. Download the CSV to recover the curve and exact policy markers. Use Ctrl+C to stop the server. A single app also runs with `python run.py P04` or the corresponding P01 or P03 identifier.

P02 is a notebook practical. In a separate terminal with the same environment active, run the following command and choose **Restart Kernel and Run All Cells**.

```sh
jupyter lab notebooks/P02.ipynb
```

Every notebook includes saved figures. It uses only NumPy, SciPy and Matplotlib for the calculations and plots. No private data, article files or installed actuarial package are required for student use.

## Units and comparisons

Time is in years. One mathematical money unit is €1,000. App controls for money use euros. The CSV records model units except for `control_raw`, which is the displayed slider value. In P04 the first slider is effectiveness a. The other two views fix a at 2 and share the capital slider. Each view specifies its own model. The first three lessons use one stream. P04 matches the initial expected claim cost but changes the severity law.

Ruin means ever crossing strictly below zero. Zero itself is safe. Treat a blank adjustment coefficient in a CSV as undefined. Risk gaps are absolute probability differences multiplied by 10,000. The shaded region in P01 includes zero drift. All examples are deterministic teaching calculations. The models do not provide calibrated insurance advice.

## Reproduce the checks

```sh
python checks/verify.py
python checks/notebooks.py
```

The second command requires the Python 3 Jupyter kernel and does not overwrite your notebooks. Run `python checks/compare_package.py` with ruin_theory installed for the optional package checks. With the unit running on port 8756 and Chrome and Playwright for Node installed, run `node checks/browser.cjs` for the interface checks. See also [BibTeX](references.bib) and [license](LICENSE). The shared interface follows the earlier Ruin Theory practicals. The calculations are self-contained. From an installed package you can also use `python -m ruin_theory.lessons prevention`.
