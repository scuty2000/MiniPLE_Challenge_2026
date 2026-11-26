"""feature/data split loader: hash enforcement and (optionally) the real files."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval_nl2bash import data_splits as ds  # noqa: E402


class LoaderTests(unittest.TestCase):
    def test_hash_mismatch_is_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "dev.jsonl").write_text(json.dumps({"id": "x", "nl": "a", "bash": "b"}) + "\n")
            with self.assertRaises(SystemExit):
                ds.load_split("dev", d)
            with self.assertRaises(SystemExit):
                ds.load_split("test_nl2bash", d)  # missing file

    def test_alfa_train_row(self):
        self.assertEqual(ds.alfa_train_row("alfa:train:000123"), 123)
        self.assertIsNone(ds.alfa_train_row("nl2bash:train:000123"))

    def test_retired_val_split(self):
        from eval_nl2bash import val_loss

        with self.assertRaises(SystemExit):
            val_loss.split_rows("val")


@unittest.skipUnless(os.environ.get("MINIPLE_NL2BASH_DATA"), "set MINIPLE_NL2BASH_DATA to the processed splits")
class RealSplitTests(unittest.TestCase):
    def test_published_files_load(self):
        dev = ds.load_split("dev")
        nb = ds.load_split("test_nl2bash")
        ta = ds.load_split("test_alfa")
        self.assertEqual((len(dev), len(nb), len(ta)), (526, 606, 300))
        self.assertEqual([r["index"] for r in dev[:3]], [0, 1, 2])
        self.assertTrue(all(r["bash2"] for r in ta))


if __name__ == "__main__":
    unittest.main()
