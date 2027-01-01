"""B04 · Ordering risks with identical means."""

from pathlib import Path

from ruin_theory.lessons._comparison_ui import lesson

app = lesson(
    "B04", Path(__file__).resolve().parents[2] / "notebooks/validation/b04_convex_order.ipynb"
)
