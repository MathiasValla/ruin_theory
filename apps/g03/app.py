"""G03 · Allocating a fixed reserve."""

from pathlib import Path

from ruin_theory.lessons._group_ui import lesson

app = lesson(
    "G03",
    Path(__file__).resolve().parents[2] / "notebooks/validation/g03_reserve_allocation.ipynb",
)
