"""L04 · Reinsurance and retained losses."""

from pathlib import Path

from ruin_theory.lessons._contract_ui import lesson

app = lesson(
    "L04", Path(__file__).resolve().parents[2] / "notebooks/validation/l04_retained_losses.ipynb"
)
