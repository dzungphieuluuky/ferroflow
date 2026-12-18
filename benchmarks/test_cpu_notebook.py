"""Exercise notebook helpers without starting Kaggle, installing tools or training."""
import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

notebook = json.loads(Path(__file__).with_name("kaggle_cpu_rust_vs_python.ipynb").read_text())
helpers = {"hashlib": hashlib, "json": json}
for cell in notebook["cells"]:
    if cell["cell_type"] == "code":
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name in {"sha", "source_hash", "run_trials"}:
                exec(compile(ast.Module([node], []), "notebook", "exec"), helpers)


class NotebookTests(unittest.TestCase):
    def test_digest_tracks_only_training_crate(self):
        digest = helpers["source_hash"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rust/src").mkdir(parents=True)
            for name in ("Cargo.toml", "Cargo.lock", "rust/Cargo.toml", "rust/src/lib.rs"):
                (root / name).touch()
            original = digest(root)
            for name in ("Cargo.lock", "Cargo.toml"):
                (root / name).write_text("unrelated change")
                self.assertEqual(digest(root), original)
            for name in ("rust/Cargo.toml", "rust/src/lib.rs"):
                (root / name).write_text("trainer change")
                self.assertNotEqual(digest(root), original)
                (root / name).write_text("")

    def test_crash_during_second_pair_keeps_three_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [{"elapsed_s": i + 0.123456789} for i in range(3)]
            helpers.update(OUT=Path(tmp), check_pair=Mock(),
                           trial=Mock(side_effect=[*rows, RuntimeError("worker failed")]))
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                helpers["run_trials"]({"ppo": 1024}, [1, 2], ["ppo"])
            lines = (Path(tmp) / "trials.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(line) for line in lines], rows)


if __name__ == "__main__":
    unittest.main()
