# Ruin 101 · Student lessons

## Follow Foundations from F01 to F10

Install the student tools once from this checkout with Python 3.11 or
later. Start all ten English lessons with a single command.

```bash
python -m pip install -e ".[lessons,notebooks]"
python -m ruin_theory.lessons foundations
```

[Start at F01](http://127.0.0.1:8742/f01/). Leave the launcher running.
Use the arrows above the title to go forward or back. Open **Foundations**
for the full list. Each lesson starts from its own defaults. Save a CSV
before leaving if you want to keep a particular experiment.

Read the question, make a prediction, then use the controls to check it.
**Lesson Notes** explains the model. **Python Notebook** downloads a
self-contained practical. Run its cells in order and try the exercises
before reading the worked solutions. For a first pass, follow the apps
in sequence and keep the longer notebook exercises for a second pass.

| Lesson | Question | Open in Foundations |
| --- | --- | --- |
| [F01 · The reserve path](labs/f01.md) | When is the reserve first negative? | [Open F01](http://127.0.0.1:8742/f01/) |
| [F02 · Counting claims](labs/f02.md) | Why do annual counts differ at a fixed rate? | [Open F02](http://127.0.0.1:8742/f02/) |
| [F03 · The distribution of a claim](labs/f03.md) | How can claims with the same mean differ? | [Open F03](http://127.0.0.1:8742/f03/) |
| [F04 · Aggregate loss by a date](labs/f04.md) | How do counts and sizes determine the total paid? | [Open F04](http://127.0.0.1:8742/f04/) |
| [F05 · The embedded loss walk](labs/f05.md) | Why do checks at payment times suffice? | [Open F05](http://127.0.0.1:8742/f05/) |
| [F06 · Profitability and premium loading](labs/f06.md) | Can a positive average margin still allow ruin? | [Open F06](http://127.0.0.1:8742/f06/) |
| [F07 · Ruin and the balance at maturity](labs/f07.md) | Which failures can a closing audit miss? | [Open F07](http://127.0.0.1:8742/f07/) |
| [F08 · Ruin by a fixed deadline](labs/f08.md) | What fraction fail at least once in ten years? | [Open F08](http://127.0.0.1:8742/f08/) |
| [F09 · Uncertainty from a finite simulation](labs/f09.md) | Does a zero count mean zero risk? | [Open F09](http://127.0.0.1:8742/f09/) |
| [F10 · A claim before the next inspection](labs/f10.md) | Can periodic checks miss a deficit? | [Open F10](http://127.0.0.1:8742/f10/) |

## Keep the accounting rule fixed

**R(t) = u + ct − S(t).** The insurer starts with u, earns premium at c
per year and pays claims immediately. S(t) is cumulative payments through
time t. The balance R(t) includes a payment made exactly at t. A deficit
requires R(t) < 0. Zero is safe. Continue after a deficit only as a
hypothetical accounting exercise.

T denotes the deadline. Tᵢ is the time of claim i, Wᵢ is the gap since
the preceding claim and Xᵢ is its amount. N(t) counts payments through t.
The arrival rate λ is measured per year and μ denotes the mean claim
amount. Net loss is L(t) = S(t) − ct. At a payment time its level is
Yᵢ = L(Tᵢ). This level changes by Zᵢ = Xᵢ − cWᵢ from one payment to the
next. The first strict deficit occurs when a level first exceeds u.

## What changes between examples?

| Lessons | Record or model | What to keep in mind |
| --- | --- | --- |
| F01 and the opening of F05 | Five years with €2,000 at opening and €1,000 per year | The same three payments, viewed first as balances and then as losses. |
| F02–F03 | A clock averaging two claims per year, then two possible laws for one payment | Separate the number of bills from their size. Each F03 law averages €1,000. |
| F04 and the simulation in F05 | Independent payments of €500 or €1,500 with equal chances | F04 starts at two claims per year. F05 uses one per year to make individual jumps easier to read. |
| F06–F10 | Ten years with one arrival per year on average and exponential payments averaging €1,000 | The default is €3,000 at opening and €1,250 per year. F06 varies premium. F07 and F08 vary capital. F09 and F10 restore the defaults. |

From F06, one model unit is €1,000. For example, 1.25 denotes an annual
premium of €1,250. Graphs and tables label their units. Combine quantities
only after putting them in the same units. Keep unrounded values in tests.

Seed 129 produces a deliberately selected example of ruin with recovery.
Seed 108 supplies the separate 2,000 complete histories used for estimates.
Each row of that sample is one account. Changing a control in an earlier
lesson does not alter a later lesson’s starting values.

## Final check

An insurer reports a positive closing balance. All its year-end statements
are nonnegative. Has the insurer avoided ruin? Could more annual records
settle the question for this history?

**Check your reasoning.** A payment may take the reserve below zero and
premium may restore it before the next year-end. A negative closing balance
implies an annual alert at the deadline, and an annual alert implies
actual ruin. Neither implication reverses in general. More independent
annual records reduce sampling error for the annual alert probability.
The missing dates on this history still matter. F05 shows why a complete
payment ledger is sufficient in this model.

## Ultimate ruin

After F10, keep continuous observation and remove the deadline.
Launch the five independent English apps together with the same installation.

```bash
python -m ruin_theory.lessons ultimate
```

[Start at U01](http://127.0.0.1:8748/u01/). Follow the arrows or use
the **Ultimate ruin** menu. Each new lesson starts at its own defaults.
For a first pass use the three views and questions in order, then run
the notebook exercises in a separate practical.

| Lesson | Question | Open in Ultimate ruin |
| --- | --- | --- |
| [U01 · The equilibrium claim](labs/u01.md) | Which claim sizes matter most when a payment sets a new loss record? | [Open U01](http://127.0.0.1:8748/u01/) |
| [U02 · Ladder heights and the geometric sum](labs/u02.md) | How many times will the insurer set a new loss record if we remove the deadline? | [Open U02](http://127.0.0.1:8748/u02/) |
| [U03 · Ultimate ruin with exponential claims](labs/u03.md) | Why does a profitable insurer starting with zero capital have a chance of survival? | [Open U03](http://127.0.0.1:8748/u03/) |
| [U04 · Choosing an initial reserve](labs/u04.md) | What is the smallest opening reserve that keeps ultimate ruin within budget? | [Open U04](http://127.0.0.1:8748/u04/) |
| [U05 · Two types of exponential severity](labs/u05.md) | Will €10,500 still meet a 10% target if one claim in five comes from a costlier group? | [Open U05](http://127.0.0.1:8748/u05/) |

Return to F04’s two bills briefly in U01. F03’s Pareto example tests
what happens without a second moment. U02–U04 use the default exponential
portfolio from F06–F10, now without a deadline unless one is specified.
Keep years and thousands of euros. Strict ruin means M > u, where M is
the largest net loss over all time. K counts strict new records and H is
the size of an increment conditional on setting a record. The ratio
ρ = λμ/c = 0.8 is distinct from the 25% premium loading.

### Check the decision

Can €10,500 meet a 10% ultimate risk ceiling even though the same reserve
fails the ceiling at another insurer with identical expected annual costs?

**Check your reasoning.** U04 allows capital in €500 blocks. With
exponential payments the smallest acceptable block gives about 9.80% ruin.
U05 changes only the payment law. With 20% specialist claims of mean
€3,000 and the remainder averaging €500, the risk is about 27.86%.
Both have the same chance of a positive record. Compare the sizes of
those records to explain the difference.

## Run one lesson separately

Use the individual code instead of `foundations`, for example
`python -m ruin_theory.lessons F09`. Open the address printed by that
command. The standalone ports run from 8732 for F01 through 8741 for F10,
then 8743 for U01 through 8747 for U05.
Each lesson page gives its own command. Use `--port 8750` if needed.
Stop a launcher with Ctrl+C. The same commands work with an installed
wheel and the optional lesson dependencies. Shiny and Jupyter are
optional for ordinary calculations with the package.

## Prevention decisions

Keep the €1,250 premium of U03 and U05. What if the insurer can use
some of that income to prevent arrivals? Start the English unit with

```bash
python -m ruin_theory.lessons prevention
```

| Lesson | Decision |
| --- | --- |
| [P01 · Constant prevention in the Gauchon model](http://127.0.0.1:8756/p01/) | Find the minimum loss ratio and check profitability. |
| [P02 · Testing a prevention response](http://127.0.0.1:8756/p02/) | Download the notebook. Compare activation thresholds, caps and shape diagnostics. |
| [P03 · Profit versus solvency](http://127.0.0.1:8756/p03/) | Compare the expected balance with survival. |
| [P04 · Targeting large claims](http://127.0.0.1:8756/p04/) | Change only the costly stream from U05. Test three objectives at a specified capital. |

Use the same launcher with P01, P03 or P04 for one standalone app.
P02 is a Jupyter practical. All four notebooks contain worked solutions.
The exercises use synthetic inputs and independent teaching calculations.
See the [source folder](https://github.com/MathiasValla/ruin_theory/tree/main/apps/prevention)
for references and checks.
