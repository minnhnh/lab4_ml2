"""Exercise the download and offline paths without requesting UCI during tests."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from src import datasets


class DatasetTest(TestCase):
    def test_download_and_offline_load_keep_conflicting_rows_aligned(self):
        raw = b"feature,Class\n7,1\n2,0\n7,0\n"
        with (
            TemporaryDirectory() as folder,
            patch.object(datasets, "RAW_DIR", Path(folder)),
            patch.dict(datasets.SHA256, {"spambase": sha256(raw).hexdigest()}),
            patch.object(datasets, "urlopen", return_value=BytesIO(raw)) as fetch,
        ):
            X, y = datasets.load_dataset("spambase")
            self.assertEqual(X.columns.tolist(), ["feature"])
            self.assertEqual(X.index.name, "row_id")
            self.assertEqual(X.join(y).values.tolist(), [[7, 1], [2, 0], [7, 0]])
            cached_X, cached_y = datasets.load_dataset("spambase")
            fetch.assert_called_once()
            pd.testing.assert_frame_equal(X, cached_X)
            pd.testing.assert_series_equal(y, cached_y)

            # A reordered copy would silently change the meaning of saved splits.
            (Path(folder) / "spambase.csv").write_bytes(b"feature,Class\n7,0\n2,0\n7,1\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                datasets.load_dataset("spambase")

    def test_failed_download_is_not_cached(self):
        with (
            TemporaryDirectory() as folder,
            patch.object(datasets, "RAW_DIR", Path(folder)),
            patch.object(datasets, "urlopen", return_value=BytesIO(b"incomplete")),
        ):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                datasets.load_dataset("dry_bean")
            self.assertFalse((Path(folder) / "dry_bean.csv").exists())
