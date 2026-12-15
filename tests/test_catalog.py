import hashlib
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

from bench.catalog import catalog


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.models = catalog()
        self.model = self.models["B"]

    def test_pinned_matrix(self):
        self.assertEqual(list(self.models), list("ABCD"))
        self.assertEqual([m.quantization for m in self.models.values()],
                         ["Q4_K_M", "Q6_K", "Q8_0", "Q6_K"])
        self.assertEqual(len({m.sha256 for m in self.models.values()}), 4)
        self.assertEqual(len({self.models[k].revision for k in "ABC"}), 1)

    def test_files(self):
        data = b"sample"
        model = replace(self.model, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / model.relative_path
            path.parent.mkdir(parents=True)
            with self.assertRaisesRegex(ValueError, "Missing"):
                model.verify(root)
            path.with_name(f"downloading_{path.name}.part").touch()
            with self.assertRaisesRegex(ValueError, "progress"):
                model.verify(root)
            path.write_bytes(data[:1])
            with self.assertRaisesRegex(ValueError, "size"):
                model.verify(root)
            path.write_bytes(b"broken")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                model.verify(root)
            path.write_bytes(data)
            self.assertEqual(model.verify(root), path)

    def test_exact_mapping(self):
        row = {"path": self.model.relative_path, "modelKey": "gemma-4-12b-it@q6_k",
               "format": "gguf", "quantization": {"name": "Q6_K"}}
        self.assertEqual(self.model.key([row]), row["modelKey"])
        for wrong in [{"path": "similar.gguf"}, {"format": "mlx"},
                      {"quantization": {"name": "Q8_0"}}]:
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                self.model.key([{**row, **wrong}])
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.model.key([row, {**row, "path": "other.gguf"}])
