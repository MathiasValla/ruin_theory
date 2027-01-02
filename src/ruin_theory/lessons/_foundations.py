"""The Foundations reading order. Individual apps also run on their own."""

from contextlib import AsyncExitStack, asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
import runpy
import sys

# Keep the launcher independent of optional Shiny imports until a lesson runs.
LESSONS = {
    "F01": (
        "The reserve path",
        "Start with three known payments over five years. Ruin requires a strictly negative reserve.",
    ),
    "F02": (
        "Counting claims",
        "Replace the fixed dates with a Poisson clock. Count claims without using their amounts.",
    ),
    "F03": (
        "The distribution of a claim",
        "Study one payment at a time. Both candidate distributions have mean €1,000.",
    ),
    "F04": (
        "Aggregate loss by a date",
        "Combine two arrivals per year on average with a simpler payment law. The mean stays €1,000.",
    ),
    "F05": (
        "The embedded loss walk",
        "Replay the F01 ledger at claim times. The simulated example keeps F04’s payments and uses one arrival per year on average.",
    ),
    "F06": (
        "Profitability and premium loading",
        "Start a ten-year portfolio with €3,000 and exponential payments averaging €1,000. Graphs use thousands of euros.",
    ),
    "F07": (
        "Ruin and the balance at maturity",
        "Restore the €1,250 annual premium. Follow the F06 account to year 10 even after a deficit.",
    ),
    "F08": (
        "Ruin by a fixed deadline",
        "Count each history once. Replay the same payments at €3,000 and €5,000 opening capital.",
    ),
    "F09": (
        "Uncertainty from a finite simulation",
        "Keep the €3,000 case from F08. Study how the estimate varies across independent histories.",
    ),
    "F10": (
        "A claim before the next inspection",
        "Return to the first F07 history. Change only the dates at which someone inspects the balance.",
    ),
}
ULTIMATE = {
    "U01": (
        "The equilibrium claim",
        "After F10, keep continuous observation and remove the deadline. Start with F04’s two payments, then return to the exponential portfolio.",
    ),
    "U02": (
        "Ladder heights and the geometric sum",
        "Use U01’s exponential heights. Each new record raises the maximum net loss. Compare the final maximum with F08’s ten-year sample.",
    ),
    "U03": (
        "Ultimate ruin with exponential claims",
        "Keep U02’s account. Sum over every possible record count and compare the answer with the ten-year benchmark.",
    ),
    "U04": (
        "Choosing an initial reserve",
        "Keep U03’s premium and claims. Choose the smallest opening balance that meets a probability target.",
    ),
    "U05": (
        "Two types of exponential severity",
        "Recheck U04’s €10,500 decision. Only the payment distribution changes. The annual expected cost stays at €1,000.",
    ),
}

ACTIVE = ContextVar("foundations", default=False)


def location(code):
    here = Path(__file__).resolve().parent
    root = here if (here / "apps").is_dir() else here.parents[2]
    return root / "apps" / code.lower() / "app.py"


def _load(code, lessons):
    """Match the standalone Shiny loader for apps with sibling helper files.

    App loading is synchronous at launcher startup. Restore import state
    before loading the next lesson, including any pre-existing names.
    """
    path = location(code)
    siblings = [p.stem for p in path.parent.glob("*.py") if p.name != "app.py"]
    previous = {k: sys.modules.pop(k) for k in siblings if k in sys.modules}
    token = ACTIVE.set(lessons)
    sys.path.insert(0, str(path.parent))
    try:
        return runpy.run_path(str(path), run_name=f"lesson_{code}")["app"]
    finally:
        sys.path.pop(0)
        ACTIVE.reset(token)
        for k in siblings:
            sys.modules.pop(k, None)
        sys.modules.update(previous)


def foundations():
    return linked_unit(LESSONS)


def linked_unit(lessons):
    """Mount independent apps with their own sessions and downloads."""

    from starlette.applications import Starlette
    from starlette.responses import RedirectResponse
    from starlette.routing import Mount, Route

    async def start(request):
        return RedirectResponse(f"./{next(iter(lessons)).lower()}/")

    apps = {code: _load(code, lessons) for code in lessons}

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            for lesson in apps.values():
                server = lesson.starlette_app
                await stack.enter_async_context(server.router.lifespan_context(server))
            yield

    routes = [Route("/", start), *(Mount("/" + k.lower(), app=v) for k, v in apps.items())]
    return Starlette(routes=routes, lifespan=lifespan)
