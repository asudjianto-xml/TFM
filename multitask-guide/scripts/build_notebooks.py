"""Write the notebooks from notebooks_content.py and execute them in place.

    python scripts/build_notebooks.py            # all notebooks
    python scripts/build_notebooks.py 02 05      # only those whose name starts with 02 or 05

The notebooks run in the Jupyter kernel named by MTSMOOTH_KERNEL (default python3).
"""
import os
import sys
import time

import nbformat
from nbclient import NotebookClient

sys.path.insert(0, os.path.dirname(__file__))
from notebooks_content import NB  # noqa: E402

KERNEL = os.environ.get('MTSMOOTH_KERNEL', 'python3')

root = os.path.join(os.path.dirname(__file__), '..', 'notebooks')
only = sys.argv[1:]
for name, cells in NB.items():
    if only and not any(name.startswith(o) for o in only):
        continue
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == 'md' else nbformat.v4.new_code_cell(src)
                for kind, src in cells]
    nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
    t0 = time.time()
    NotebookClient(nb, kernel_name=KERNEL, timeout=3600, resources={'metadata': {'path': root}}).execute()
    nbformat.write(nb, os.path.join(root, name + '.ipynb'))
    print(f'{name}: {time.time() - t0:.0f}s', flush=True)
