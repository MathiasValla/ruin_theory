"""D02 · Solvent and insolvent balances."""

from pathlib import Path

from ruin_theory.lessons._lattice_ui import lesson

app = lesson(
    "D02",
    Path(__file__).resolve().parents[2] / "notebooks/validation/d02_conditional_balances.ipynb",
)
