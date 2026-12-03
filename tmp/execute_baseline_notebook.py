from pathlib import Path
import os
import base64

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / 'tmp' / 'matplotlib'))
os.environ.setdefault('IPYTHONDIR', str(ROOT / 'tmp' / 'ipython'))
os.environ.setdefault('JUPYTER_RUNTIME_DIR', str(ROOT / 'tmp' / 'jupyter-runtime'))

import nbformat
from nbclient import NotebookClient
from nbconvert import HTMLExporter

path = ROOT / 'notebooks' / 'baseline_presentation.ipynb'
nb = nbformat.read(path, as_version=4)
nbformat.validate(nb)

def progress(cell, cell_index, **kwargs):
    if cell.cell_type == 'code':
        print(f'Executing cell {cell_index + 1}/{len(nb.cells)}', flush=True)

client = NotebookClient(nb, timeout=600, kernel_name='python3',
                        resources={'metadata': {'path': str(ROOT / 'notebooks')}},
                        on_cell_start=progress)
client.execute()
nbformat.validate(nb)
nbformat.write(nb, path)

# An HTML reading copy is useful when presenting without a running Python kernel.
exporter = HTMLExporter(template_name='lab', exclude_input=True)
html, _ = exporter.from_notebook_node(nb)
(path.with_suffix('.html')).write_text(html, encoding='utf-8')

figures = ROOT / 'tmp' / 'notebook_review'
figures.mkdir(parents=True, exist_ok=True)
n = 0
for cell in nb.cells:
    for output in cell.get('outputs', []):
        assert output.output_type != 'error'
        if 'image/png' in output.get('data', {}):
            n += 1
            (figures / f'figure_{n:02d}.png').write_bytes(base64.b64decode(output.data['image/png']))
print(f'Saved executed notebook, HTML reading copy, and {n} figure previews.', flush=True)
