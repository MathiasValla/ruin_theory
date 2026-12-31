"""F01 and F05. A fixed claim history, in euros, with continuous premium income.

Lefèvre, handwritten ruin course, pp. 1–2. Asmussen and Albrecher (2010),
I.1, (1.1) and (1.5). Dates and payments are synthetic. Recording both
sides of a jump follows the convention of ruin_theory.simulate_path.
"""

from numbers import Integral

import numpy as np

from ruin_theory import SimulationPath

CLAIMS = ((1, 3000), (2, 2000), (4, 500))
RATE = 1000
HORIZON = 5
DEFAULT = 2000
MAXIMUM = 5000
STEP = 250


def reserve_path(capital: int) -> SimulationPath:
    """Replay the same three payments and continue earning premiums after ruin.

    Use whole euros to make the strict zero test exact at every slider position.
    This is a deterministic classroom example. No arrival law is fitted or drawn.
    """
    if (
        isinstance(capital, bool)
        or not isinstance(capital, Integral)
        or not 0 <= capital <= MAXIMUM
    ):
        raise ValueError(f"Capital must be a whole number of euros from 0 to {MAXIMUM}.")
    times = [0]
    reserves = [int(capital)]
    paid = 0
    first = None
    for year, amount in CLAIMS:
        before = capital + RATE * year - paid
        after = before - amount
        paid += amount
        times.extend([year, year])
        reserves.extend([before, after])
        if after < 0 and first is None:
            first = year
    times.append(HORIZON)
    reserves.append(capital + RATE * HORIZON - paid)
    dates, amounts = zip(*CLAIMS)
    return SimulationPath(
        times=np.asarray(times),
        reserves=np.asarray(reserves),
        claim_times=np.asarray(dates),
        claim_sizes=np.asarray(amounts),
        ruin_time=first,
        horizon=HORIZON,
        initial_capital=capital,
        premium_rate=RATE,
    )


def euros(amount: int | float) -> str:
    """Format a signed, integral euro amount consistently for the classroom."""
    return ("−" if amount < 0 else "") + f"€{abs(int(amount)):,}"
