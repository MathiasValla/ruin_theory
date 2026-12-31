"""Guard the course sequence and the handoffs between its ten experiments."""

import json
from pathlib import Path
import sys

import numpy as np
import pytest

from ruin_theory.lessons.__main__ import PORTS
from ruin_theory.lessons._foundations import ACTIVE, LESSONS, foundations, location
from ruin_theory.lessons._history import reserve_path
from ruin_theory.lessons._inspections import inspect_path
from ruin_theory.lessons._intervals import checkpoints
from ruin_theory.lessons._portfolio import EXAMPLE, N, SEED, cohort, replay
from ruin_theory.lessons._walk import embed


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("i", range(1, 11))
def test_lesson_order_names_and_downloads(i):
    code = f"F{i:02d}"
    key = code.lower()
    title, _ = LESSONS[code]
    assert list(LESSONS)[i - 1] == code
    assert PORTS[code] == 8731 + i
    app = location(code)
    assert app.is_file()
    (notebook,) = (ROOT / "notebooks/validation").glob(f"{key}_*.ipynb")
    assert notebook.name in app.read_text()
    cells = json.loads(notebook.read_bytes())["cells"]
    assert cells[0]["source"][0].strip() == f"# {code} · {title}"
    text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    assert "## Exercises" in text and "## Worked solutions" in text
    assert all(not c.get("outputs") for c in cells)
    doc = (ROOT / "docs/labs" / f"{key}.md").read_text()
    assert doc.startswith(f"# {code} · {title}")
    assert f"127.0.0.1:{PORTS[code]}/" in doc
    assert f"127.0.0.1:{PORTS['FOUNDATIONS']}/{key}/" in (ROOT / "docs/ruin101.md").read_text()
    assert f"{code} · {title}: labs/{key}.md" in (ROOT / "mkdocs.yml").read_text()
    assert f'"notebooks/validation/{notebook.name}"' in (ROOT / "pyproject.toml").read_text()
    if i < 10:
        assert f"(f{i + 1:02d}.md)" in doc
        assert f"**Next · F{i + 1:02d}" in text


def test_identical_experiments_at_lesson_boundaries():
    # F01’s hand ledger becomes F05’s walk. A touch does not count.
    w = embed(reserve_path(2000))
    assert w.first == 2 and w.levels[1] == 2000
    # F06’s demonstration is F07–F08's first example and F10's one path.
    p = replay(1250)
    s = cohort(EXAMPLE, 20)
    np.testing.assert_array_equal(p.reserves, s.paths[0].reserves)
    np.testing.assert_array_equal(p.times, s.paths[0].times)
    assert p.ruined and p.terminal_reserve > 0
    assert inspect_path(p, 1).first is None
    assert inspect_path(p, 12).first > p.ruin_time
    # At the default reserve every full-path indicator matches F07–F10.
    sample = cohort(SEED, N)
    assert (
        sample.table(3)[0].sum() == sample.events(3)[0].sum() == checkpoints()[-1].failures == 588
    )
    assert sample.table(3)[0, 0] == 247


def test_optional_unit_loader_restores_sibling_imports():
    pytest.importorskip("shiny")
    previous = sys.path.copy()
    modules = {name: sys.modules.get(name) for name in ("plots", "counts", "reserve", "severity")}
    unit = foundations()
    assert [r.path for r in unit.routes] == ["/"] + ["/" + c.lower() for c in LESSONS]
    assert not ACTIVE.get()
    assert previous == sys.path
    assert all(sys.modules.get(name) is module for name, module in modules.items())
