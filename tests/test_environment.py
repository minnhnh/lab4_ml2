"""Run the setup notebook in a fresh kernel without saving any outputs."""

import sys
import unittest
from pathlib import Path

import nbformat
from nbclient import NotebookClient


class EnvironmentTest(unittest.TestCase):
    def test_notebook_uses_project_environment(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "notebooks" / "00_environment.ipynb"
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        # Catch a system kernel or a different package named src on the import path.
        notebook.cells.append(nbformat.v4.new_code_cell(
            f"assert Path(sys.prefix).resolve() == Path({sys.prefix!r}).resolve()\n"
            f"assert config.ROOT == Path({str(root)!r})\n"
            "assert config.TABLES_DIR.is_dir() and config.FIGURES_DIR.is_dir()"
        ))
        NotebookClient(notebook, timeout=90, kernel_name="python3").execute(cwd=str(path.parent))
