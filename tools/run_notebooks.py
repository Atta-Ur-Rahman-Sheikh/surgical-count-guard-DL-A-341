"""Execute only the three saved-evidence notebooks from this Python environment."""
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
for key, folder in [('JUPYTER_RUNTIME_DIR','jupyter'), ('IPYTHONDIR','ipython'), ('MPLCONFIGDIR','mpl')]:
    os.environ.setdefault(key, str(root/'tmp'/folder))
import nbformat
from nbclient import NotebookClient

for number in sys.argv[1:] or ('07', '08', '09'):
    if number not in ('07', '08', '09'):
        raise ValueError(number)
    path, = (root/'notebooks').glob(number+'*.ipynb')
    doc = nbformat.read(path, 4)
    NotebookClient(doc, kernel_name='python3', timeout=180, record_timing=False,
                   resources={'metadata': {'path': str(root)}}).execute()
    nbformat.validate(doc)
    nbformat.write(doc, path)
    print(path.name, 'passed', flush=True)
