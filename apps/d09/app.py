"""D09 · Integer claims in continuous time."""

from pathlib import Path

from ruin_theory.lessons._lattice_ui import lesson

app = lesson(
    "D09", Path(__file__).resolve().parents[2] / "notebooks/validation/d09_integer_claims.ipynb"
)
