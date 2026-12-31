"""U03 · Run separately or within Ultimate ruin."""

from pathlib import Path

from ruin_theory.lessons._ultimate_ui import lesson

app = lesson(
    "U03", Path(__file__).resolve().parents[2] / "notebooks/validation/u03_exponential_ruin.ipynb"
)
