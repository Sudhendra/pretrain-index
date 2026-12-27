import runpy
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
lint_file = runpy.run_path(str(ROOT / "scripts" / "check-python-snippets.py"))["lint_file"]


class PythonSnippetTests(unittest.TestCase):
    def test_multi_axis_inplace_updates(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "example.md"
            path.write_text(
                "```python\n"
                "x[:, mask].zero_()\n"
                "x[idx, :].add_(1)\n"
                "x[..., scores > 0].mul_(2)\n"
                "x[:, 1:3].zero_()\n"
                "x[layer_idx, ...].add_(1)\n"
                "x[:, mask] = 0\n"
                "```\n",
                encoding="utf-8",
            )
            blocks, errors = lint_file(path)

        self.assertEqual(blocks, 1)
        self.assertEqual(len(errors), 3)
        for line, error in enumerate(errors, start=2):
            self.assertIn(f"example.md:{line}: Possible silent PyTorch", error)
