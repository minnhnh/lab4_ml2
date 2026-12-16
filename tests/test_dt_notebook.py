"""Check the published notebook and run its short path without network access."""

from base64 import b64decode
from unittest import TestCase, skipUnless

import nbformat
from nbclient import NotebookClient

from src.config import FIGURES_DIR, RAW_DIR, ROOT, UCI_IDS


NOTEBOOK = ROOT / "notebooks" / "02_decision_tree.ipynb"


class TreeNotebookTest(TestCase):
    def test_saved_outputs_include_current_figures(self):
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(notebook)
        code = [cell for cell in notebook.cells if cell.cell_type == "code"]
        images = []
        for index, cell in enumerate(code, 1):
            self.assertEqual(cell.execution_count, index, cell.id)
            for output in cell.outputs:
                self.assertNotEqual(output.output_type, "error", cell.id)
                if "image/png" in output.get("data", {}):
                    images.append(b64decode(output.data["image/png"]))
        stems = ["depth", "criterion", "pruning", "spambase_confusion", "spambase_tree",
                 "dry_bean_confusion", "dry_bean_tree", "importance"]
        self.assertEqual(len(images), len(stems))
        for stem, image in zip(stems, images):
            self.assertTrue(image == (FIGURES_DIR / f"dt_{stem}.png").read_bytes(), stem)

    @skipUnless(all((RAW_DIR / f"{name}.csv").is_file() for name in UCI_IDS),
                "Local UCI data required for offline execution")
    def test_quick_run_from_notebooks_directory(self):
        notebook = nbformat.read(NOTEBOOK, as_version=4)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None
        setup = next(c for c in notebook.cells if c.id == "setup")
        self.assertIn("REBUILD_CV = True", setup.source)
        setup.source = setup.source.replace("REBUILD_CV = True", "REBUILD_CV = False")
        NotebookClient(notebook, timeout=120, kernel_name="python3").execute(cwd=str(NOTEBOOK.parent))
