"""Shared primitives for wide and compact Ruin 101 charts."""


def text(x, y, value, kind="tick", anchor="middle"):
    return f'<text class="{kind}" x="{x}" y="{y}" text-anchor="{anchor}">{value}</text>'


def line(x, y, end_x, end_y, kind="grid"):
    return f'<line class="{kind}" x1="{x}" y1="{y}" x2="{end_x}" y2="{end_y}"/>'


def figure(items, summary, compact):
    width, height = (350, 286) if compact else (780, 330)
    size = "small" if compact else "wide"
    return (
        f'<svg class="plot {size}" role="group" aria-label="{summary}" '
        f'viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        + "".join(items)
        + "</svg>"
    )
