"""G01 · Ruin in several dimensions."""

from pathlib import Path

from ruin_theory.lessons._group_ui import lesson

app = lesson(
    "G01",
    Path(__file__).resolve().parents[2] / "notebooks/validation/g01_several_dimensions.ipynb",
)
