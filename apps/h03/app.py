"""H03 · The claim that causes ruin."""

from pathlib import Path

from ruin_theory.lessons._horizon_ui import lesson

app = lesson(
    "H03", Path(__file__).resolve().parents[2] / "notebooks/validation/h03_fatal_claim.ipynb"
)
