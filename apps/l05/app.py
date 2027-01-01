"""L05 · Annual stop-loss."""

from pathlib import Path

from ruin_theory.lessons._contract_ui import lesson

app = lesson(
    "L05", Path(__file__).resolve().parents[2] / "notebooks/validation/l05_annual_stop_loss.ipynb"
)
