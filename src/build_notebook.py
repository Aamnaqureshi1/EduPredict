"""Turn src/pipeline.py (percent format) into an executed notebook. Usage: python src/build_notebook.py"""
import re
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient
root = Path(__file__).resolve().parent.parent
cells = []
for head, body in re.findall(r"^# %%( \[markdown\])?\n(.*?)(?=^# %%|\Z)", (root / "src/pipeline.py").read_text(encoding="utf8"), re.S | re.M):
    body = body.strip()
    cells.append(nbf.v4.new_markdown_cell(re.sub(r"^# ?", "", body, flags=re.M)) if head else nbf.v4.new_code_cell(body))
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(root / "notebooks")}}).execute()
for c in nb.cells:  # library warnings only add noise and local paths
    if c.cell_type == "code": c.outputs = [o for o in c.outputs if o.get("name") != "stderr"]
nbf.write(nb, root / "notebooks/EduPredict.ipynb")
print("notebook:", len(cells), "cells")
