"""The reviewer smoke check works outside the repository working directory."""

from pathlib import Path
import subprocess
import sys


def test_installation_check(tmp_path):
    script = Path(__file__).resolve().parents[1] / "examples" / "check_installation.py"
    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True,
        timeout=120, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "INSTALLATION OK" in result.stdout
