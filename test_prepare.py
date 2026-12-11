import csv
import tempfile
import unittest
from pathlib import Path
from prepare import prepare


class PairingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for source in ("real","fake"):
            directory = self.root/source
            directory.mkdir()
            for i in range(10):
                (directory/f"r{i:08x}t.png").write_bytes(f"{i}/{source}".encode())

    def build(self):
        out = self.root/"manifest.csv"
        prepare(self.root/"real", self.root/"fake", out, 42, 2, 5, 3)
        with out.open() as file:
            return list(csv.DictReader(file))

    def test_partition(self):
        rows = self.build()
        test = {r["group"] for r in rows if r["split"]=="test"}
        train = {r["group"] for r in rows if r["split"]=="train"}
        small = {r["group"] for r in rows if r["small"]=="1"}
        self.assertEqual((len(rows), len(test), len(train), len(small)), (16,3,5,2))
        self.assertFalse(test & train)
        self.assertTrue(small < train)
        self.assertEqual(rows,self.build())
        for group in train|test:
            self.assertEqual({r["label"] for r in rows if r["group"]==group}, {"0","1"})

    def test_duplicate_id(self):
        (self.root/"fake"/"copy_r00000000t.png").write_bytes(b"copy")
        with self.assertRaises(ValueError):
            self.build()

    def test_unknown_id(self):
        (self.root/"real"/"unknown.png").write_bytes(b"unknown")
        with self.assertRaises(ValueError):
            self.build()


if __name__=="__main__":
    unittest.main()

