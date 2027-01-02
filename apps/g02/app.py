"""G02 · Common shocks."""

from pathlib import Path

from ruin_theory.lessons._group_ui import lesson

app = lesson(
    "G02",
    Path(__file__).resolve().parents[2] / "notebooks/validation/g02_common_shocks.ipynb",
)
