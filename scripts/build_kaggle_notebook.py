"""Regenerate kaggle/kaggle_cafa5.ipynb from kaggle/kaggle_cafa5.py.

The .py is the source of truth (easy to diff/review); the .ipynb is generated
for direct upload to Kaggle. Cells are split on lines starting with `# %%`.

Run:  python scripts/build_kaggle_notebook.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "kaggle" / "kaggle_cafa5.py"
DST = ROOT / "kaggle" / "kaggle_cafa5.ipynb"


def main():
    src = SRC.read_text(encoding="utf-8")
    cells = []
    for block in re.split(r"(?m)^(?=# %%)", src):
        block = block.rstrip("\n")
        if not block.strip():
            continue
        lines = block.split("\n")
        source = [l + "\n" for l in lines[:-1]] + [lines[-1]]
        cells.append({
            "cell_type": "code", "execution_count": None,
            "metadata": {}, "outputs": [], "source": source,
        })
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3",
                           "language": "python"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {DST} ({len(cells)} cells)")


if __name__ == "__main__":
    main()
