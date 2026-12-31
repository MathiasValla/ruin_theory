"""U01 · Run separately or within Ultimate ruin."""

from pathlib import Path

from ruin_theory.lessons._ultimate_ui import lesson

app = lesson(
    "U01", Path(__file__).resolve().parents[2] / "notebooks/validation/u01_equilibrium_claim.ipynb"
)
