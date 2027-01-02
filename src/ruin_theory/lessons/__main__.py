"""Launch a standalone lesson or a linked unit locally."""

import argparse
import os
import sys

from ._arrival_text import ARRIVALS
from ._dividend_text import DIVIDENDS
from ._byclaim_text import BYCLAIMS
from ._group_text import GROUPS
from ._season_text import SEASONS
from ._comparison_text import COMPARISONS
from ._contract_text import CONTRACTS
from ._horizon_text import HORIZONS
from ._lattice_text import LATTICE
from ._foundations import LESSONS, ULTIMATE, linked_unit, location

PORTS = {code: 8732 + i for i, code in enumerate(LESSONS)}
PORTS["FOUNDATIONS"] = 8742
PORTS.update({code: 8743 + i for i, code in enumerate(ULTIMATE)})
PORTS["ULTIMATE"] = 8748
PORTS.update({code: 8771 + i for i, code in enumerate(COMPARISONS)})
PORTS["COMPARISONS"] = 8776
PORTS.update({code: 8781 + i for i, code in enumerate(CONTRACTS)})
PORTS["CONTRACTS"] = 8786
PORTS.update({code: 8792 + i for i, code in enumerate(HORIZONS)})
PORTS["HORIZONS"] = 8797
PORTS.update({code: 8800 + int(code[1:]) for code in LATTICE})
PORTS["LATTICE"] = 8812
PORTS.update({code: 8840 + int(code[1:]) for code in ARRIVALS if code.startswith("A")})
PORTS.update(ARRIVALS=8850, DIVIDENDS=8860)
PORTS.update({code: 8850 + int(code[1:]) for code in DIVIDENDS})
PORTS.update(I01=8861, I02=8862, BYCLAIMS=8863)
PORTS.update(S01=8871, S02=8872, S05=8875, SEASONS=8876)
PORTS.update(G01=8881, G02=8882, G03=8883, GROUPS=8886)
PREVENTION = {"P01": 8751, "P03": 8753, "P04": 8754, "PREVENTION": 8756}
PREVENTION.update({f"P{i:02}": 8820+i for i in range(5,13)})
PORTS.update(PREVENTION)
UNITS = {
    "FOUNDATIONS": LESSONS,
    "ULTIMATE": ULTIMATE,
    "COMPARISONS": COMPARISONS,
    "CONTRACTS": CONTRACTS,
    "HORIZONS": HORIZONS,
    "LATTICE": LATTICE,
    "ARRIVALS": ARRIVALS,
    "DIVIDENDS": DIVIDENDS,
    "BYCLAIMS": BYCLAIMS,
    "SEASONS": SEASONS,
    "GROUPS": GROUPS,
}


def main():
    parser = argparse.ArgumentParser(
        description="Run Ruin 101 locally. Use foundations for F01–F10, ultimate for U01–U07 including two notebook practicals, comparisons for B01–B05, contracts for L01–L06 including the L06 notebook, horizons for H01–H07, lattice for D01–D11, arrivals for A01–A09 with V02, dividends for V01–V07, byclaims for I01–I02, seasons for S01–S05, groups for G01–G05 or prevention for P01–P12 including the P02 notebook."
    )
    parser.add_argument("lesson", type=str.upper, choices=PORTS)
    parser.add_argument("--port", type=int, help="Override the local port.")
    args = parser.parse_args()
    port = args.port if args.port is not None else PORTS[args.lesson]
    if not 1 <= port <= 65535:
        parser.error("Choose a port between 1 and 65535.")
    try:
        from shiny import run_app
        import uvicorn
    except ImportError:
        parser.error("Install the interface with python -m pip install 'ruin-theory[lessons]'.")
    if args.lesson in PREVENTION:
        # Keep the standalone bundle's sibling imports isolated from the other units.
        script = location("prevention").with_name("run.py")
        code = "ALL" if args.lesson == "PREVENTION" else args.lesson
        os.execv(sys.executable, [sys.executable, str(script), code, "--port", str(port)])
    if args.lesson in UNITS:
        uvicorn.run(linked_unit(UNITS[args.lesson]), host="127.0.0.1", port=port)
    else:
        lesson = location(args.lesson)
        if not lesson.is_file():
            parser.error(f"Missing lesson file {lesson}. Reinstall the package.")
        run_app(str(lesson), host="127.0.0.1", port=port, dev_mode=False)


if __name__ == "__main__":
    main()
