"""F01 prediction feedback for the fixed history shared with F05."""

from ruin_theory import SimulationPath
from ruin_theory.lessons._history import (
    CLAIMS,
    DEFAULT,
    HORIZON,
    MAXIMUM,
    RATE,
    STEP,
    euros,
    reserve_path,
)

__all__ = [
    "CLAIMS",
    "DEFAULT",
    "HORIZON",
    "MAXIMUM",
    "RATE",
    "STEP",
    "euros",
    "reserve_path",
    "explain",
]


def explain(path: SimulationPath, choice: str) -> tuple[bool, str]:
    """Explain a prediction using the first crossing and the closest safe balance."""
    if choice not in {"none", *(str(y) for y, _ in CLAIMS)}:
        raise ValueError("Choose a claim year or no ruin.")
    correct = choice == (str(path.ruin_time) if path.ruined else "none")
    if path.ruined:
        reason = (
            f"Year {path.ruin_time} gives the first negative balance.\n"
            f"{euros(path.surplus_before_ruin)} − {euros(path.claim_causing_ruin)} "
            f"= {euros(-path.deficit_at_ruin)}."
        )
        if path.initial_capital == DEFAULT:
            reason = "Year 1 leaves €0. " + reason
    else:
        reason = (
            f"No ruin through year {HORIZON}. The lowest reserve is "
            f"{euros(path.minimum_reserve)} at year 2."
        )
    return correct, reason
