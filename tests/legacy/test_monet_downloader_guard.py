"""Stdlib-only tests: no NumPy imports, network, or real dataset access.

Compile the actual downloader entrypoint bodies with a poisoned NumPy binding so
the safety paths must finish before any scientific-array read or write.
"""
import ast
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments.sandbox import monet_downloader_guard as guard


class NoArrayAccess:
    def __getattr__(self, name):
        raise AssertionError(f"Guard allowed array access: {name}")


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="monet-guard-test-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "dataset"
        self.root.mkdir()
        self.target = self.root / "clip512.f32.npy"
        self.target.write_bytes(b"retained consolidated payload; never overwrite")
        self.initial = self.target.read_bytes()
        self.metadata = {
            "manifest.json": json.dumps({"clip": {"n_rows": 7}}).encode(),
            "validity.json": b"{}",
            "full_shards.json": b"{}",
            "done_shards.json": b"[0]",
            "offsets.npy": b"retained offsets; never overwrite",
        }
        for name, data in self.metadata.items():
            (self.root / name).write_bytes(data)

    def downloader(self):
        source = REPO / "experiments/sandbox/monet_download_complement.py"
        tree = ast.parse(source.read_text())
        functions = [node for node in tree.body
                     if isinstance(node, ast.FunctionDef) and node.name in ("main", "finalize")]
        namespace = {"OUT": self.root, "json": json, "np": NoArrayAccess(),
                     "completed_eviction": guard.completed_eviction,
                     "require_staging": guard.require_staging}
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
        return namespace

    def eviction_receipt(self):
        proofs = {}
        for name in ("clip", "light"):
            path = Path(self.temp.name) / f"{name}-proof.json"
            path.write_text('{"PASS": true}')
            proofs[name + "_verification"] = {"path": str(path), "sha256": guard.sha(path)}
        s = self.target.stat()
        receipt = {
            "PASS": True, "schema": "monet-staging-eviction-v1", "root": str(self.root),
            **proofs,
            "retained_files": {str(self.target): {
                key: getattr(s, "st_" + key)
                for key in ("dev", "ino", "size", "mtime_ns", "ctime_ns")}},
            "metadata": {str(self.root / name): guard.sha(self.root / name)
                         for name in self.metadata},
        }
        (self.root / "monet-staging-eviction.json").write_text(json.dumps(receipt))

    def test_missing_staging_cannot_write(self):
        # CLIP exists, but missing LIGHT must be detected before offsets or arrays.
        (self.root / "clip").mkdir()
        (self.root / "clip/00000.f32.npy").write_bytes(b"synthetic shard")
        with self.assertRaises(RuntimeError):
            self.downloader()["finalize"](["synthetic-upstream"], 0)
        self.assertEqual(self.target.read_bytes(), self.initial)
        for name, data in self.metadata.items():
            self.assertEqual((self.root / name).read_bytes(), data)

    def test_valid_eviction_no_op_keeps_return_contract(self):
        self.eviction_receipt()
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        functions = self.downloader()
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(functions["finalize"](["synthetic-upstream"], 0), 7)
            self.assertEqual(functions["main"](), 0)
        self.assertEqual({p.name: p.read_bytes() for p in self.root.iterdir()}, before)

    def test_changed_target_rejected(self):
        self.eviction_receipt()
        self.target.write_bytes(self.initial + b"changed")
        with self.assertRaises(RuntimeError):
            self.downloader()["finalize"](["synthetic-upstream"], 0)

    def test_guards_work_under_optimized_python(self):
        result = subprocess.run([
            sys.executable, "-O", "-B", str(Path(__file__).resolve()),
            "GuardTests.test_missing_staging_cannot_write",
            "GuardTests.test_valid_eviction_no_op_keeps_return_contract",
            "GuardTests.test_changed_target_rejected",
        ], capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
