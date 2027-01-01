"""B02 · Lundberg’s inequality."""

from pathlib import Path

from ruin_theory.lessons._comparison_ui import lesson

app = lesson(
    "B02",
    Path(__file__).resolve().parents[2] / "notebooks/validation/b02_lundberg_inequality.ipynb",
)
