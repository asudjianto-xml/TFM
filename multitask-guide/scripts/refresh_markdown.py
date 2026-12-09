"""Replace the markdown cells of executed notebooks with the current text, without re-executing."""
import os, sys, nbformat
sys.path.insert(0, os.path.dirname(__file__))
from notebooks_content import NB
root = os.path.join(os.path.dirname(__file__), '..', 'notebooks')
for name, cells in NB.items():
    p = os.path.join(root, name + '.ipynb')
    if not os.path.exists(p): continue
    nb = nbformat.read(p, 4)
    assert len(nb.cells) == len(cells), name
    for c, (kind, src) in zip(nb.cells, cells):
        if kind == 'md': c.source = src
        elif c.source != src:
            # the only allowed difference is the warning filter added to the setup cell
            w = "import warnings; warnings.filterwarnings('ignore', message='IProgress not found')\n"
            assert c.source == src.replace(w, ''), f'{name}: code changed, rebuild instead'
            c.source = src
    nbformat.write(nb, p); print('refreshed', name)
