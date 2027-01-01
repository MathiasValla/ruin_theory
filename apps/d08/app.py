"""D08 · Dependent periods."""

from pathlib import Path

from ruin_theory.lessons._lattice_ui import lesson

app = lesson(
    "D08", Path(__file__).resolve().parents[2] / "notebooks/validation/d08_dependent_periods.ipynb"
)
