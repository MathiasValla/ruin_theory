"""I02 · Persistent by-claims with INAR and BINAR."""

from pathlib import Path

from ruin_theory.lessons._byclaim_ui import lesson

app = lesson(
    "I02",
    Path(__file__).resolve().parents[2] / "notebooks/validation/i02_persistent_byclaims.ipynb",
)
