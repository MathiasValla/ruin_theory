"""F10. Sample a complete classical path without changing its cash flows.

Lefèvre, handwritten course, pp. 1–3 and p. 33 (remark on integer times).
Asmussen & Albrecher (2010), XVI.1, pp. 487–488 is the discrete-model
comparison. Here all grids retain the original strict boundary.
"""

from dataclasses import dataclass

import numpy as np

from ._portfolio import integer
from ._walk import embed


@dataclass(frozen=True)
class Observations:
    dates: np.ndarray
    balances: np.ndarray

    @property
    def first(self):
        negative = np.flatnonzero(self.balances < 0.0)
        return float(self.dates[negative[0]]) if negative.size else None

    @property
    def minimum(self):
        return float(self.balances.min())


def inspect_path(path, frequency):
    """Opening plus each check to T, with 0 for exact claim-time monitoring.

    A payment on a check date is included. For classical full paths with
    nonnegative constant premium, the continuous minimum occurs at opening
    or after a payment. For k checks and m payments the grid calculation
    uses O(m + k log(m+1)) work and O(m+k) space. Require whole years.
    """
    rate = integer(frequency, "checks per year", 0, 12)
    if rate not in (0, 1, 2, 4, 12) or not float(path.horizon).is_integer():
        raise ValueError("Use whole years and a supported inspection schedule.")
    embed(path)  # Check the classical, complete history assumptions from F05.
    dates = np.r_[0.0, path.claim_times]
    # The simulator records both sides of each claim, and the final balance.
    if not (
        len(path.times) == len(path.reserves)
        and np.array_equal(path.times[::2], dates)
        and np.array_equal(path.times[1 : len(dates) * 2 - 1 : 2], path.claim_times)
        and path.times[0] == 0
        and (len(path.times) == len(dates) * 2 or dates[-1] == path.horizon)
        and np.isfinite(path.reserves).all()
    ):
        raise ValueError("Expected the complete before/after payment ledger.")
    post = path.reserves[::2]
    if rate == 0:
        if dates[-1] < path.horizon:
            dates = np.append(dates, path.horizon)
            post = np.append(post, path.terminal_reserve)
        return Observations(dates, post)
    grid = np.arange(int(path.horizon) * rate + 1) / rate
    index = np.searchsorted(dates, grid, side="right") - 1
    values = post[index] + path.premium_rate * (grid - dates[index])
    return Observations(grid, values)
