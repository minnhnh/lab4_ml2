"""Run both RF notebooks from the project root and the Jupyter notebook directory."""

from base64 import b64decode
from unittest import TestCase

import nbformat
from nbclient import NotebookClient

from src.config import FIGURES_DIR, ROOT


class RandomForestNotebookTest(TestCase):
    def test_saved_figures_match_notebooks(self):
        images = set()
        for name in ("03_random_forest.ipynb", "04_model_comparison.ipynb"):
            notebook = nbformat.read(ROOT / "notebooks" / name, as_version=4)
            for cell in notebook.cells:
                for output in cell.get("outputs", []):
                    png = output.get("data", {}).get("image/png")
                    if png:
                        images.add(b64decode(png))
        expected = {path.read_bytes() for path in FIGURES_DIR.glob("*.png")
                    if path.name.startswith(("rf_", "model_"))}
        self.assertTrue(images == expected, "Saved RF notebook figures differ from outputs/figures")

    def test_random_forest(self):
        self.run_from_both_directories("03_random_forest.ipynb")

    def test_model_comparison(self):
        self.run_from_both_directories("04_model_comparison.ipynb")

    def run_from_both_directories(self, filename):
        path = ROOT / "notebooks" / filename
        for cwd in (ROOT, path.parent):
            with self.subTest(cwd=str(cwd)):
                notebook = nbformat.read(path, as_version=4)
                nbformat.validate(notebook)
                for cell in notebook.cells:
                    if cell.cell_type == "code":
                        cell.outputs = []
                        cell.execution_count = None
                NotebookClient(notebook, timeout=120, kernel_name="python3").execute(cwd=str(cwd))
