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
| [U06 · A geometric sum by hand](labs/u06.md) | How can we calculate a ruin probability using only three masses? | [Notebook via U05](http://127.0.0.1:8748/u05/#practicals) |
| [U07 · A simulated event versus an ultimate probability](labs/u07.md) | Can an ultimate probability be simulated without waiting forever? | [Notebook via U05](http://127.0.0.1:8748/u05/#practicals) |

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

### Finish in Jupyter

U06 and U07 are notebook practicals. On U05 choose **U06–07 ↓** or scroll
below the table and download both notebooks. Open them in Jupyter with the
same environment. Allow 45 minutes each. Run each from the first cell.

U06 uses a separate three-mass account with ρ = 0.5. Rounding heights can
create a mass at zero even when the record count is positive. U07 restores
the exponential account, ρ = 0.8 and €3,000. It ends at €10,500 again.

**Final check.** Can a ten-year simulation below 10% or a downward-rounded
ultimate estimate below 10% certify the lifetime ceiling? Both methods can
miss failures. A lower bound above 10% would rule the policy out. A valid
upper bound at or below 10% would certify the ceiling.

## Light tails and risk comparisons

Start after U07. Keep F06’s annual premium of €1,250, mean payment of
€1,000 and Poisson rate one. Keep F01’s strict deficit rule. Capital
sliders use euros. Formulas use years and thousands of euros. Use γ for
the adjustment coefficient, ρ for the loss ratio and R(t) for reserve.

```bash
python -m ruin_theory.lessons comparisons
```

[Start B01](http://127.0.0.1:8776/b01/). The five apps open at their
own defaults. Follow the arrows and complete the three views in order.
B01 and B02 are M1. B03–B05 require an M2 derivation after the guided questions.

| Lesson | Question | Open |
| --- | --- | --- |
| [B01 · The adjustment coefficient](labs/b01.md) | When does a positive adjustment root exist? | [Open B01](http://127.0.0.1:8776/b01/) |
| [B02 · Lundberg’s inequality](labs/b02.md) | How much extra capital does a guarantee require here? | [Open B02](http://127.0.0.1:8776/b02/) |
| [B03 · The Cramér–Lundberg approximation](labs/b03.md) | How accurate is the leading exponential term? | [Open B03](http://127.0.0.1:8776/b03/) |
| [B04 · Ordering risks with identical means](labs/b04.md) | Can we rank lifetime risk at every reserve? | [Open B04](http://127.0.0.1:8776/b04/) |
| [B05 · Four insurers with the same expected surplus](labs/b05.md) | Can equal expected balances hide different ruin risks? | [Open B05](http://127.0.0.1:8776/b05/) |

U06 changed the arrival rate, loading and payment law for a grid calculation.
Return to U07’s baseline. B01 and B03 briefly use the U05 mixture. B04
uses F04’s two payment sizes with U03’s arrival rate. B05 restores the
ten-year deadline and continuous observation from F08.

### One decision, four kinds of evidence

The capital desk offers €10,500 for a 10% lifetime risk ceiling. Can you
certify this amount using a bound, an equivalent, a distributional order
or a ten-year simulation?

**Worked decision.** Under U03’s exponential assumption the exact risk
is 9.797%. The B02 bound of 12.246% is inconclusive. U05’s mixture fails
the ceiling at 27.862%. B03’s approximation is very close there, and the
exact second term settles the comparison. B04 proves a lifetime ranking
for the two bill laws without giving a numerical certificate by itself.
The B05 estimates refer to ten years. All four estimates at €10,500
fall below 10%, leaving the lifetime question open on that evidence alone.

## Aggregate losses and insurance contracts

Start the five linked apps and download L06 from L05.

~~~bash
python -m ruin_theory.lessons contracts
~~~

[Open the linked unit](http://127.0.0.1:8786/l01/). Allow one hour per lesson.
Use the notebook for each derivation and the app for the numerical challenge.
Enter three decimal places. After each calculation, defend the result before
opening **Check your argument**. The app checks numbers. Discuss the written
argument with a partner or compare it with the worked proof.

| Lesson | Decision |
| --- | --- |
| [L01 · Counting laws beyond Poisson](labs/l01.md) | An underwriter proposes replacing every count model by a Poisson law with the same mean. Audit the implied frequency of quiet years, the dispersion and the upper tail. |
| [L02 · VaR and tail value at risk](labs/l02.md) | Reconcile three different figures reported as the average of the worst 5% of years. Quantify the sensitivity to rare large losses. |
| [L03 · Deductibles, limits and franchise coverage](labs/l03.md) | A broker offers a franchise instead of an ordinary deductible. Determine the price of changing the wording, and explain why a small inflation shock can make the historical premium misleading. |
| [L04 · Reinsurance and retained losses](labs/l04.md) | Choose a treaty at a fixed expected cession. Determine how much more the insurer could pay for the preferred layer before its advantage in adjustment coefficient disappears. |
| [L05 · Annual stop-loss](labs/l05.md) | Audit a quote that uses the same attachment in two contracts. Then redesign the annual treaty to match the per-claim budget. |
| [L06 · Reinsurance by rank](labs/l06.md) | A reinsurer offers to cover the two largest claims above the third largest. Distinguish paying ranked amounts from paying ranked excesses. Derive and verify an exact finite-sample premium. |

The four-exposure annual law carries from L01 to L02 and L05. L03 uses an
empirical list. L04 returns to B01 and B04 with the two-point model from
Lefèvre. L06 specifies its own sampling model. A change in the payment unit,
premium rule or time horizon calls for a new comparison.

## Finite-time ruin and its consequences

Start with the H01 notebook from H02. Continue through the five linked apps,
then download H07 from H06. Each app also has its own practical.

~~~bash
python -m ruin_theory.lessons horizons
~~~

[Open the linked unit](http://127.0.0.1:8797/h02/). Start with **H01 ↓**.
Allow one hour per lesson. Record the event, horizon, units and denominator
before entering a number to three decimals. The app checks the number.
Defend the argument before opening the proof.

| Lesson | Decision |
| --- | --- |
| [H01 · Finite-time exponential calculation](labs/h01.md) | A ten-year capital test is being evaluated with the lifetime formula. Quantify the difference and construct an independent numerical check at zero capital. |
| [H02 · The timing of ruin](labs/h02.md) | A report calls the average observed failure time the average time until ruin. Identify the population in each denominator and recover the missing mass. |
| [H03 · The claim that causes ruin](labs/h03.md) | An insurer proposes to fund the whole claim at ruin. How different is this from funding only the deficit? |
| [H04 · Discounted penalties at ruin](labs/h04.md) | A guarantor reimburses the discounted deficit at first ruin. Price a ten-year contract and distinguish the uncertainty in a simulation from the cost of extending cover. |
| [H05 · Time below zero](labs/h05.md) | A supervisor wants to know how long an insurer needs support. Compare first failure, first recovery and cumulative time in deficit. |
| [H06 · Area of the deficit](labs/h06.md) | A treasury team finances the running shortfall. Compute the effect of an extra reserve block and decide how to split a fixed budget. |
| [H07 · Sensitivity to starting capital](labs/h07.md) | An insurer asks for the marginal change in two-year failure probability per additional thousand euros. Compare a quadrature derivative and a simulation estimator on exactly the same event. |

Keep F08’s exponential account and U03’s ultimate reference. H03, H05 and
H06 use a separate fixed ledger so that every crossing can be checked by hand.
B05 used other severity laws. Exponential memorylessness is essential to
H03 and H04. L03’s limit now applies to the deficit. L05’s year-end total
alone cannot reconstruct a first passage. H07 shortens the deadline to two
years to separate the zero-count event from the atom at zero.

## Discrete time and lattice methods

Start D01 with the command below and [open the unit](http://127.0.0.1:8812/d01/).
Work through the eleven sessions in numerical order. Each app has a clean Python
notebook. Use the extra downloads at D02, D05 and D10 for D03, D06 and D11.

~~~bash
python -m ruin_theory.lessons lattice
~~~

Allow 4½ hours for the M1 sequence, four hours for the M2 sequence and
90 minutes for the PhD seminar. Each row has a single assessment level.
At every step, write down the cash-flow date, the event, whether zero
survives and the units before entering a number. The app accepts three
decimal places. It checks the calculation. Explain the argument separately.

| Lesson | Level | Decision |
| --- | --- | --- |
| [D01 · Period-end ruin](labs/d01.md) | M1 | The audit team receives annual totals. Can it reconstruct the chance of a deficit at any review from the closing balance alone? |
| [D02 · Solvent and insolvent balances](labs/d02.md) | M1 | A protection fund covers first deficits above one. A second fund tops up survivors. Which policies should each desk count? |
| [D03 · Discretizing severity](labs/d03.md) | M1 | The analyst reports a perfect grid because its mean is exact. Which mean, and what mass disappeared at the right edge? |
| [D04 · Ruin bounds by rounding claims](labs/d04.md) | M1 | A supervisor accepts an absolute probability error of 0.005. Can a deterministic calculation certify the requested accuracy? |
| [D05 · Interest in discrete time](labs/d05.md) | M1 | Should a policy receive the same solvency decision when the annual premium is paid in arrears? |
| [D06 · Pricing a period by the exponential principle](labs/d06.md) | M1 | A pricing desk uses the same risk-aversion parameter for a compound loss and its normal approximation. Does the resulting tariff buy the same adjustment coefficient? |
| [D07 · Period-dependent bounds](labs/d07.md) | M2 | One underwriter cuts the middle premium. Decide whether the three-year solvency certificate still applies and how much capital it requires. |
| [D08 · Dependent periods](labs/d08.md) | M2 | A reinsurer sees three identical annual loss laws. Determine the attainable three-year risk when the ordering of high years is exchangeable. |
| [D09 · Integer claims in continuous time](labs/d09.md) | M2 | Annual and continuous monitoring both use integer loss amounts. Can the two calculations use the same inspection dates and still give different risks? |
| [D10 · A moving solvency boundary](labs/d10.md) | M2 | The company offers a premium holiday as soon as funds reach exactly one. Does the interpretation of a zero balance affect the risk? |
| [D11 · Generalized Appell polynomials](labs/d11.md) | PhD | Two routines agree on total ruin. Can a nearly cancelling state probability still be inaccurate? Prove the representation and design a diagnostic. |

Start after F08 and F10. H03 prepares D02. B01 and B02 prepare D06 and D07.
Distinguish the rounding of annual totals in D04 from U06’s geometric sum.
D08 restores equal premiums before changing dependence. D09 switches from
annual totals to individual unit claims. D10 and D11 compare explicit
boundaries. Track each new account separately.

## Renewal arrivals and alternative risk models

Start the local server with `python -m ruin_theory.lessons arrivals` and
[open A01](http://127.0.0.1:8850/a01/). Prepare F01, F02, F08 and U05.
Use **Notebook** for the current session. Each app has two calculation
cases. Enter three decimal places, then justify the event and your conditioning.
Four additional practicals are available below the tables. Download A03 and
A04 from A02, A06 from A05 and A08 from A07.

V02 belongs to the capital targets unit. Complete it between A05 and A06
using the linked app or the notebook in A05. If you have already passed V02,
review its boundary convention before A06.

| Lesson | Level | Insurance question |
|---|---|---|
| [A01 · Renewal arrivals](labs/a01.md) | M1 | Two insurers expect one bill per year in the long run. After a quiet year, should they set aside the same short-term cash buffer? |
| [A02 · Phase-type claim sizes](labs/a02.md) | M2 | A repair may require a second operation. Can the insurer change the frequency of follow-up work while holding the mean invoice fixed? |
| [A03 · Matrix-exponential claims](labs/a03.md) | M2 | A vendor delivers a fitted exponential sum with a negative coefficient. Should the model be rejected? |
| [A04 · Counting renewals by a deadline](labs/a04.md) | M2 | A claims office budgets for at most four payments over three years. Where does its overflow probability go? |
| [A05 · Counting processes with ordered arrivals](labs/a05.md) | M2 | Annual totals look identical for two reporting systems. Do the dates reveal which system is in use? |
| [V02 · Reaching a target before ruin](labs/v02.md) | M2 | An insurer will release capital when its reserve reaches 3. What fraction of the portfolio can get there before a deficit? |
| [A06 · Ordered arrival times](labs/a06.md) | M2 | A desk stays open only while the reserve remains in a corridor. Can final cash certify that neither barrier was crossed? |
| [A07 · The dual risk model](labs/a07.md) | M2 | A research firm spends cash continuously and earns random licence fees. How much failure probability sits on a single date? |
| [A08 · Random intensity in the dual model](labs/a08.md) | PhD | A pool reports its mean gain frequency and the mass of failures at year one. Can these summaries price a longer runway? |
| [A09 · Capital injections](labs/a09.md) | PhD | After a claim, capital support may arrive in time to restore the annual balance. Did it prevent ruin? |

### Final check

Which history must be retained for the next forecast? Compare the gap age
in A01, the observed count and conditional dates in A05, the unknown firm rate
in A08 and the claim phase in A09. In particular distinguish observing a clock
from observing its current phase. In A06 count a strict exit. In A07 and A08
exhaustion at zero is the event. In A09 zero survives a claim.

## Interest, targets and dividends

Start with `python -m ruin_theory.lessons dividends` and [open V01](http://127.0.0.1:8860/v01/).
Prepare F08, U03 and the annual investment rule in D05. From V01 through
V06 allow one hour each. Set aside 90 minutes for V07. Each of the five
apps tests two calculations. Enter three decimals, then defend the assumptions.
Use **Notebook** to download the practical and work through five questions.

V02 belongs to both A and V. If you have already completed it in A, check how
an exact hit differs from a strict exit and move to V03. At V04 download
**V05** and **V06** below the table. Complete both before opening V07.

| Lesson | Level | Insurance question |
|---|---|---|
| [V01 · Interest on reserves](labs/v01.md) | M2 | A treasury team forecasts a five percent force on reserves. How much initial capital would give the same ultimate risk without investment? |
| [V02 · Reaching a target before ruin](labs/v02.md) | M2 | An insurer will release capital when its reserve reaches 3. What fraction of the portfolio can get there before a deficit? |
| [V03 · Maximum before default and its hazard](labs/v03.md) | M2 | A supervisor wants the largest reserve observed before failure. Should businesses that never fail disappear from the sample? |
| [V04 · A horizontal dividend barrier](labs/v04.md) | M2 | An insurer distributes every euro above a fixed reserve. Can its investors receive substantial dividends even if eventual ruin is certain? |
| [V05 · Why dividend payments recur](labs/v05.md) | M2 | An analyst plans for one dividend period per firm that reaches the ceiling. How many periods will be missed? |
| [V06 · Lifetime dividend amounts](labs/v06.md) | M2 | A shareholder asks for the distribution of lifetime cash receipts. How can the median be much smaller than the expected amount? |
| [V07 · Interest at a reflecting barrier](labs/v07.md) | PhD | A simulation and an analytic report disagree about dividends under interest. Are they recording the same payments at the same dates? |

### Audit the payment convention

The annual investment factor in D05, the reserve force in V01 and the
discount rate in V04 answer different questions. The reserve earns
interest in V01 and V07 only. V02 and V03 have no barrier payments.
V04 distributes cash at the ceiling and discounts from each payment date.
V05 counts visits. V06 values all cash at face amount. V07 separately
values each visit at its own end. A cash receipt after first hit is compatible
with eventual ruin. None of these exercises recommends a dividend policy.

## By-claims and serial dependence

Run `python -m ruin_theory.lessons byclaims` and [start at I01](http://127.0.0.1:8863/i01/).
Use **Python Notebook** in each application to download a clean copy.

| Session | Preparation | Format |
| --- | --- | --- |
| [I01 · Secondary losses from one event](labs/i01.md) | F04 | M2 · 60 minutes · Two guided calculations and five worked problems in the notebook |
| [I02 · Persistent by-claims with INAR and BINAR](labs/i02.md) | D01 and I01 | PhD · 90 minutes · Research seminar with replication and open directions |

In I01, changing a payment date leaves the total bill unchanged. In I02 a
payment can generate another bill. Both accounts include the original
loss once. The second session uses strict deficit at each paid review,
including the last one. I01 and I02 also run separately on ports 8861 and 8862.

## Seasons and changing environments

Run `python -m ruin_theory.lessons seasons` and [open S01](http://127.0.0.1:8876/s01/).
The three apps include all five notebooks. In S02, open **S03 / S04**
or scroll below the ledger for both companion downloads. Allow an hour
to 75 minutes per M2 practical and 90 minutes for the doctoral seminar.

| Session | Preparation | Format |
| --- | --- | --- |
| [S01 · Periodic and seasonal risk](labs/s01.md) | F08 | M2 · App and notebook |
| [S02 · Time-varying claim size and frequency](labs/s02.md) | S01 and D10 | M2 · App and notebook |
| [S03 · Calibrating a storm season](labs/s03.md) | F03 and S01 | M2 · Notebook |
| [S04 · Taking a generator to review dates](labs/s04.md) | D01 | M2 · Notebook |
| [S05 · A random risk environment](labs/s05.md) | D01 and S04 | PhD · Interactive research seminar |

In S01 and S02 ruin can occur between observation dates. S03 estimates a
calendar before any spending decision. S04 changes the model to a random
environment. S05 samples it at reviews and checks the reserve at those
dates only. Zero survives throughout. The three individual apps use ports
8871, 8872 and 8875. S01 is also a starting point for P06.

## Multiple portfolios

Run `python -m ruin_theory.lessons groups` and [open G01](http://127.0.0.1:8886/g01/).
In G03 select **G04 / G05** or scroll below the ledger to download the
two remaining seminars. The individual apps use ports 8881–8883.

| Session | Preparation | Format |
| --- | --- | --- |
| [G01 · Ruin in several dimensions](labs/g01.md) | D01 | M2 · App and notebook |
| [G02 · Common shocks](labs/g02.md) | G01 | M2 · App and notebook |
| [G03 · Allocating a fixed reserve](labs/g03.md) | H06 and G01 | PhD · Interactive seminar |
| [G04 · Dividends and penalties across lines](labs/g04.md) | G01, S05 and V04 | PhD · Notebook |
| [G05 · A numerical check for group dividends](labs/g05.md) | G04 | Researcher · Notebook |

G01 changes the failure test on the same histories. G02 changes dependence
and keeps the marginal losses fixed. Both observe the two balances only at
reviews. G03 changes to continuous observation and continues the processes
after failure to value the full area of shortfall. In G04 a deficit on A
ends both payment streams. G05 keeps that contract and studies a numerical
boundary on B. In every model a balance of zero is solvent.

## Run one lesson separately

Use the individual code instead of `foundations`, for example
`python -m ruin_theory.lessons F09`. Open the address printed by that
command. The standalone ports run from 8732 for F01 through 8741 for F10,
then 8743 for U01 through 8747 for U05.
The B apps use 8771 through 8775, with the linked unit at 8776.
The L apps use 8781 through 8785, with the linked unit at 8786.
H02 through H06 use 8792 through 8796, with the linked unit at 8797.
The D apps use 8800 plus their lesson number. The linked unit uses 8812.
Each app page gives its own command. Open U06 and U07 from U05. Use `--port 8750` if needed.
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
| [P05 · Design a paired comparison](http://127.0.0.1:8756/p05/) | In a new coupled simulation of 2,000 pairs, 105 failures occur only under exponential targeting and 65 only under Lomax targeting. Give the standard error of the estimated gap in percentage points. |
| [P06 · Test the corner](http://127.0.0.1:8756/p06/) | Keep the €250 budget but replace the half-year weights by €600 and €400. Find the optimal first debit in euros. |
| [P07 · Price a binding ceiling](http://127.0.0.1:8756/p07/) | At a €200 ceiling find the marginal reduction in optimised total cost per extra euro of ceiling. Include spending in cost. |
| [P08 · Value delayed protection](http://127.0.0.1:8756/p08/) | A new insurer has no inherited protection. Include next year’s first-half expected claims at weight 0.25. With a €250 budget, find the optimal first debit in euros. |
| [P09 · Protect the evaluation sample](http://127.0.0.1:8756/p09/) | Choose a calendar on an independent training sample. For five held-out capital thresholds, bound the absolute errors of paired gains simultaneously at 95% using Hoeffding. Each difference lies in [−1,1]. Find the smallest common sample size for half-width 0.02. |
| [P10 · Differentiate the root](http://127.0.0.1:8756/p10/) | For exponential means 0.75 and 2, evaluate the first debit in euros minimising the divided moment at trial exponent 0.2. Use baseline costs 0.6 and 0.4 and budget €250. |
| [P11 · Test state sufficiency](http://127.0.0.1:8756/p11/) | Two periods remain with €100 to spend in €100 blocks. Costs are 300 now and 100 or 600 next period, equally likely. A forecast reveals which before spending. Each debit z multiplies its cost by exp(−z/500). Find the value of the forecast in euros. |
| [P12 · Control the approximation](http://127.0.0.1:8756/p12/) | A one-year no-claim path gives integrated intensity I=0.15 for individually fatal Pareto claims. Find the excess of I over the exact probability of at least one such claim in percentage points. |

P01–P08 use M2 methods. P09–P12 require a PhD-level defence of the model, numerical check and limitation. Complete the guided questions, then solve the separate assessed case. P02 remains a notebook practical. Run individual apps by their identifiers, for example `python -m ruin_theory.lessons P10`.

The examples use synthetic data. See the [prevention study path](https://github.com/MathiasValla/ruin_theory/tree/main/apps/prevention/STUDY_PATH.md) for the contract changes.
