"""S05 · A random risk environment."""

from pathlib import Path

from ruin_theory.lessons._season_ui import lesson

app = lesson(
    "S05",
    Path(__file__).resolve().parents[2] / "notebooks/validation/s05_random_environment.ipynb",
)
