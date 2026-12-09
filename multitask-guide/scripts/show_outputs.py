"""Print text outputs and errors of a notebook (for checking)."""
import sys, nbformat
nb = nbformat.read(sys.argv[1], 4)
for i, c in enumerate(nb.cells):
    if c.cell_type != 'code': continue
    for o in c.get('outputs', []):
        if o.output_type == 'stream': print(f'[{i}]', o.text[:2500])
        elif o.output_type in ('execute_result', 'display_data') and 'text/plain' in o.data and 'image/png' not in o.data: print(f'[{i}]', o.data['text/plain'][:2500])
        elif o.output_type == 'error': print(f'[{i}] ERROR', o.ename, o.evalue)
