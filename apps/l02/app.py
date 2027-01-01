"""L02 · VaR and tail value at risk."""

from pathlib import Path

from ruin_theory.lessons._contract_ui import lesson

app = lesson(
    "L02", Path(__file__).resolve().parents[2] / "notebooks/validation/l02_tail_value_at_risk.ipynb"
)
