import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from prepare import prepare
from train import questions, exe
from evaluate import metrics


class Tests(unittest.TestCase):
    def test_import(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "run").mkdir()
            (root / "collection.tsv").write_text("20\ta &amp; b\n35\tA & B\n72\ttest only\n")
            for name, doc in [("train", 20), ("dev.small", 72)]:
                (root / f"queries.{name}.tsv").write_text("17\tsome words\n")
                (root / f"qrels.{name}.tsv").write_text(f"17 0 {doc} 1\n")
            old = Path.cwd()
            try:
                os.chdir(root)
                prepare(root)
                self.assertEqual(questions("run/test.tsv")["17"][1], {72})
                self.assertEqual(len(Path("run/docs.tsv").read_text().splitlines()), 3)
                self.assertIn("20,35", Path("run/duplicates.tsv").read_text())
            finally:
                os.chdir(old)

    def test_metrics(self):
        rr, ndcg, recall, total = metrics([4, 2, 1], {2, 7})
        self.assertEqual(rr, .5)
        self.assertEqual(recall, .5)
        self.assertEqual(total, .5)
        self.assertTrue(0 < ndcg < 1)

    def test_native(self):
        subprocess.run([exe, "verify"], check=True)


if __name__ == "__main__":
    unittest.main()
