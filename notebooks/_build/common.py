import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

SETUP = """import warnings
warnings.filterwarnings("ignore")
import sys, pathlib
for p in (pathlib.Path.cwd(), pathlib.Path.cwd() / "notebooks"):
    if (p / "drift_toolkit.py").exists():
        sys.path.insert(0, str(p))
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
import drift_toolkit as dt, drift_plots as dp

dt.apply_theme()
pd.set_option("display.float_format", "{:.4f}".format)
pd.set_option("display.max_columns", 40)
%matplotlib inline
%config InlineBackend.figure_format = "png"
def md(s): display(Markdown(s))"""


def report_cell(cell, cell_index, **_):
    if cell.cell_type == "code":
        first_line = cell.source.splitlines()[0]
        print(f"Célula {cell_index + 1}: {first_line}", file=sys.stderr, flush=True)


def build(cells, path, execute=True, timeout=1800):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [
        nbf.v4.new_markdown_cell(text.strip()) if kind == "md" else nbf.v4.new_code_cell(text.strip())
        for kind, text in cells
    ]
    try:
        if execute:
            NotebookClient(
                nb,
                timeout=timeout,
                kernel_name="python3",
                resources={"metadata": {"path": str(Path(__file__).resolve().parents[1])}},
                on_cell_start=report_cell,
            ).execute()
    finally:
        nbf.write(nb, path)
    return nb
