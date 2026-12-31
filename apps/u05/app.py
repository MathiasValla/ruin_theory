"""U05 · Run separately or within Ultimate ruin."""

from pathlib import Path

from ruin_theory.lessons._ultimate_ui import lesson

app = lesson(
    "U05", Path(__file__).resolve().parents[2] / "notebooks/validation/u05_severity_mixture.ipynb"
)
