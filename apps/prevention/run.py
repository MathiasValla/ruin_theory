"""Start the eleven independent apps and P02 together, or one lesson by ID."""

import argparse
from contextlib import AsyncExitStack, asynccontextmanager
import uvicorn
from starlette.applications import Starlette
from starlette.responses import RedirectResponse
from starlette.routing import Mount, Route
from pathlib import Path
from starlette.responses import FileResponse, HTMLResponse
from _ui import LINKED, reading_order
from syllabus import LESSONS, DISCLAIMER
from teaching import lesson


def unit():
    token = LINKED.set(True)
    try:
        apps = {key: lesson(key) for key in LESSONS if key != "P02"}
        order = str(reading_order("P02"))
    finally:
        LINKED.reset(token)

    @asynccontextmanager
    async def lifespan(app):
        async with AsyncExitStack() as stack:
            for a in apps.values():
                s = a.starlette_app
                await stack.enter_async_context(s.router.lifespan_context(s))
            yield

    async def first(request):
        return RedirectResponse("./p01/")

    root = Path(__file__).parent

    async def download(request):
        return FileResponse(root / "notebooks" / "P02.ipynb", filename="P02.ipynb")

    async def practical(request):
        css = (root / "assets" / "lesson.css").read_text(encoding="utf-8")
        return HTMLResponse(f"""<!doctype html><html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>P02 · Testing a prevention response | Ruin Theory</title>
<style>{css}
*{{box-sizing:border-box}}body{{margin:0}}a{{text-decoration:none}}
article,aside{{padding:26px}} article p,aside p{{margin:12px 0}}
footer{{padding:25px 0;color:var(--muted)}}li{{padding:6px 0}}
</style></head><body>
<header><div class="wrap bar"><span class="brand">Ruin Theory</span>
<a id="notebook" class="btn" href="notebook" download>↓ Notebook</a></div></header>
{order}
<main class="wrap"><div class="intro"><div>
<div class="eyebrow"><span>P02</span>Prevention · Python notebook</div>
<h1>Testing a prevention response</h1>
<p>Can a smooth-looking response lead to a misleading interior optimum?</p></div></div>
<div class="workspace"><article class="panel">
<h2>What if protection starts only after installation?</h2>
<p>An insurer receives €1,250 per year. The first €200 of annual spending maintains the equipment. Only additional spending reduces arrivals. A claim costs €1,000 on average.</p>
<p class="kicker">Before running the notebook</p>
<p>First cap the annual budget at €300. Then raise it to €400. Would you buy protection in both cases? Compare each offer with doing nothing.</p>
<details><summary>Check your prediction</summary><p>The loss ratio starts at 80%. Spending €300 raises it to 86.18%. Spending €400 lowers it to 78.86%. The best choice switches from zero to the full budget.</p></details>
</article><aside class="panel"><h2>Work in Jupyter</h2>
<ol><li>Download P02 above and open it in JupyterLab.</li><li>Run the cells in order. Change the activation threshold and the cap.</li><li>Compare nine sampling points with 257. Explain what the coarse grid misses.</li></ol>
<a class="btn btn-primary" href="../p03/">Continue to P03 →</a></aside></div>
<footer>{DISCLAIMER}</footer></main></body></html>""")

    return Starlette(
        routes=[
            Route("/", first),
            Route("/p02/", practical),
            Route("/p02/notebook", download),
            *(Mount("/" + k.lower(), app=a) for k, a in apps.items()),
        ],
        lifespan=lifespan,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "code",
        nargs="?",
        type=str.upper,
        choices=["ALL", *(k for k in LESSONS if k != "P02")],
        default="ALL",
    )
    parser.add_argument("--port", type=int, default=8762)
    args = parser.parse_args()
    if not 0 < args.port < 65536:
        parser.error("Choose a port from 1 to 65535.")
    uvicorn.run(
        unit() if args.code == "ALL" else lesson(args.code),
        host="127.0.0.1",
        port=args.port,
    )
