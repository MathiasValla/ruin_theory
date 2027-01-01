"""L01 · Counting laws beyond Poisson."""

from pathlib import Path

from ruin_theory.lessons._contract_ui import lesson

app = lesson(
    "L01", Path(__file__).resolve().parents[2] / "notebooks/validation/l01_counting_laws.ipynb"
)
