"""Execute a tutorial notebook with its parameters replaced, without saving outputs.

    python docs/tutorials/run_notebook.py <notebook.ipynb> NAME=VALUE [NAME=VALUE ...]
        [--timeout SECONDS] [--save <executed.ipynb>]

The first code cell tagged ``parameters`` holds ``NAME = <literal>`` lines; each NAME given
here replaces its value (VALUE is a Python literal, e.g. ``PROJECT=r'D:/project'`` or
``SEEDS=[42]``). The notebook in the repository is left unchanged; ``--save`` writes the
executed copy elsewhere, e.g. to look at its figures.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient


def set_parameters(nb, values: dict[str, str]) -> None:
    cells = [c for c in nb.cells if c.cell_type == "code" and "parameters" in c.metadata.get("tags", [])]
    if not cells:
        raise ValueError("The notebook has no code cell tagged 'parameters'")
    cell = cells[0]
    for name, value in values.items():
        ast.literal_eval(value)  # only literals
        pattern = re.compile(rf"^{re.escape(name)}\s*=.*$", re.M)
        if not pattern.search(cell.source):
            raise ValueError(f"{name} is not set in the parameters cell")
        cell.source = pattern.sub(lambda _: f"{name} = {value}", cell.source, count=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("notebook", type=Path)
    ap.add_argument("params", nargs="*", help="NAME=VALUE (Python literal)")
    ap.add_argument("--timeout", type=int, default=3600, help="per cell, seconds")
    ap.add_argument("--save", type=Path)
    args = ap.parse_args(argv)
    nb = nbformat.read(args.notebook, as_version=4)
    set_parameters(nb, dict(p.split("=", 1) for p in args.params))
    NotebookClient(nb, timeout=args.timeout, kernel_name="python3",
                   resources={"metadata": {"path": str(args.notebook.parent)}}).execute()
    if args.save:
        nbformat.write(nb, args.save)
    print(f"{args.notebook.name}: all cells ran")
    return 0


if __name__ == "__main__":
    sys.exit(main())
