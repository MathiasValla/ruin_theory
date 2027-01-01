"""Execute every notebook in a separate kernel without overwriting student work."""

from pathlib import Path
import nbclient
import nbformat

base = Path(__file__).resolve().parents[1]
for code, count in zip(
    [
        "P01",
        "P02",
        "P03",
        "P04",
        "P05",
        "P06",
        "P07",
        "P08",
        "P09",
        "P10",
        "P11",
        "P12",
    ],
    [3, 5, 3, 6, 3, 3, 3, 3, 3, 3, 3, 3],
):
    book = nbformat.read(base / "notebooks" / (code + ".ipynb"), as_version=4)
    nbformat.validate(book)
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    nbclient.NotebookClient(book, kernel_name="python3", timeout=120).execute()
    figures = sum(
        "image/png" in out.get("data", {})
        for cell in book.cells
        for out in cell.get("outputs", [])
    )
    assert figures == count, (code, figures)
    print(code, figures, "figures")
