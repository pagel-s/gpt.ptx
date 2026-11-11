"""CPU-only protocol tests for the Python-free manifest executable.

The default native executable is built automatically. NATIVE_MANIFEST_BIN can
select an already-built executable instead.
Run: python -m unittest discover -s tests -p test_native_manifest.py
"""

import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
BIN = Path(os.environ.get("NATIVE_MANIFEST_BIN", ROOT / "build/native_manifest"))


class NativeManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if "NATIVE_MANIFEST_BIN" not in os.environ:
            subprocess.run(["bash", "build/build_native_manifest.sh"], cwd=ROOT, check=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="native-manifest-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "manifest.bin"

    def run_writer(self, *args, ok=True):
        result = subprocess.run(
            [str(BIN), *map(str, args)], capture_output=True, check=False
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr.decode())
        return result

    def shard(self, name, tokens):
        path = self.root / name
        path.write_bytes(struct.pack(f"<{len(tokens)}i", *tokens))
        return path

    def test_multi_shard_manifest_is_exact_existing_abi(self):
        # Cross the native reader's 64KiB chunk boundary as well as shard paths.
        paths = [self.shard("a.i32", [i % 256 for i in range(17000)]),
                 self.shard("b.i32", [255, 1, 0])]
        self.run_writer("dataloader", self.output, 256, 32, 64, 17, *paths)
        expected = b"D24DLMF2" + struct.pack("<5q", 256, 32, 64, 17, 2)
        expected += b"".join(str(p).encode().ljust(256, b"\0") for p in paths)
        expected += bytes(14 * 256)
        self.assertEqual(self.output.read_bytes(), expected)

    def test_invalid_shards_do_not_overwrite_output(self):
        self.output.write_bytes(b"existing manifest")
        invalid = [self.shard("negative.i32", [-1]),
                   self.shard("outside.i32", [256]),
                   self.shard("empty.i32", [])]
        unaligned = self.root / "unaligned.i32"
        unaligned.write_bytes(b"abc")
        for path in [*invalid, unaligned, self.root / "missing.i32"]:
            with self.subTest(path=path):
                self.run_writer("dataloader", self.output, 256, 1, 1, 0, path, ok=False)
                self.assertEqual(self.output.read_bytes(), b"existing manifest")

    def test_numeric_validation_and_window_bounds(self):
        path = self.shard("tokens.i32", [1, 2])
        for cursor in ["-1", "+1", "1x", "", "9223372036854775808", "99999999999999999999999"]:
            with self.subTest(cursor=cursor):
                self.run_writer("dataloader", self.output, 256, 1, 1, cursor, path, ok=False)
        self.run_writer("dataloader", self.output, 256, 3, 1, 0, path, ok=False)
        self.assertFalse(self.output.exists())

    def test_runtime_manifest_supports_different_depth_and_ordered_paths(self):
        entries = ["frontier.bin", "params.bin", "", "head.bin"]
        self.run_writer("runtime", self.output, 12, *entries)
        expected = b"D24RTMF1" + struct.pack("<q", 21)
        expected += b"".join(s.encode().ljust(256, b"\0") for s in entries)
        expected += bytes((21 - len(entries)) * 256)
        self.assertEqual(self.output.read_bytes(), expected)
        self.run_writer("runtime", self.output, 4, "x" * 256, ok=False)
        self.run_writer("runtime", self.output, 0, ok=False)
        self.run_writer("runtime", self.output, 257, ok=False)

    def test_generation_manifest_greedy_and_sampling(self):
        self.run_writer("generation", self.output, 2, 256, 10, 1000, 42, 2, 3, 8)
        expected = b"D24GENM3" + struct.pack("<7q", 2, 256, 1, 0x3F800000, 42, 2, 3)
        self.assertEqual(self.output.read_bytes(), expected)
        self.run_writer("generation", self.output, 4, 50257, 32, 750, 12, 7, 10, 32)
        expected = b"D24GENM3" + struct.pack("<7q", 4, 50257, 32, 0x3F400000, 12, 7, 10)
        self.assertEqual(self.output.read_bytes(), expected)

    def test_generation_rejects_incompatible_context_and_flags(self):
        for max_new, top_k, temp, flags, prompt, rows in [
            (2, 1, 1000, 2, 7, 8), (2, 1, 1000, 4, 3, 8),
            (2, 65, 1000, 1, 3, 8), (2, 1, 0, 1, 3, 8),
            (2, 1, 1000, 8, 3, 8), (2, 1, 1000, 2, 0, 8),
        ]:
            self.run_writer("generation", self.output, max_new, 256, top_k,
                            temp, 42, flags, prompt, rows, ok=False)
        self.assertFalse(self.output.exists())

    def test_promotion_manifest_is_exact_existing_abi(self):
        entries = ["source", "stream", "muon_plan", "muon_checkpoint", "next_source", "next_stream"]
        self.run_writer("promotion", self.output, 4, 7, "step7", *entries)
        expected = b"D24PROM2" + struct.pack("<2q", 21, 7) + b"step7".ljust(64, b"\0")
        expected += b"".join(s.encode().ljust(256, b"\0") for s in entries)
        expected += bytes((21 - len(entries)) * 256)
        self.assertEqual(self.output.read_bytes(), expected)
        self.run_writer("promotion", self.output, 129, 7, "step7", *entries, ok=False)
        self.run_writer("promotion", self.output, 4, 0, "step7", *entries, ok=False)
        self.run_writer("promotion", self.output, 4, 7, "x" * 64, *entries, ok=False)

    def lookup_plans(self, *, duplicate=False):
        adamw = []
        forward = []
        # Deliberately reverse table order: output must be sorted by layer.
        for layer, offset in [(3, 512), (1, 256)]:
            row = [0] * 13
            row[3], row[4], row[5] = 9, layer, offset
            row[9], row[10], row[11] = 32, 4, 8
            adamw.append(row)
            row = [0] * 131
            row[2], row[5], row[28], row[43], row[44] = layer, 1, 3, 2, 4
            forward.append(row)
        if duplicate:
            adamw.append(adamw[0])
        a = self.root / "adamw.bin"
        f = self.root / "forward.bin"
        a.write_bytes(b"".join(struct.pack("<13q", *row) for row in adamw))
        f.write_bytes(b"".join(struct.pack("<131q", *row) for row in forward))
        return a, f

    def test_lookup_uses_real_offsets_dimensions_and_sorted_layers(self):
        adamw, forward = self.lookup_plans()
        self.run_writer("lookup", self.output, adamw, forward)
        expected = struct.pack("<5q", 1, 64, 4, 8, 24)
        expected += struct.pack("<5q", 3, 128, 4, 8, 24)
        self.assertEqual(self.output.read_bytes(), expected)

    def test_lookup_rejects_ambiguous_and_ragged_plans(self):
        adamw, forward = self.lookup_plans(duplicate=True)
        self.run_writer("lookup", self.output, adamw, forward, ok=False)
        adamw, forward = self.lookup_plans()
        forward.write_bytes(forward.read_bytes()[:-1])
        self.run_writer("lookup", self.output, adamw, forward, ok=False)
        self.assertFalse(self.output.exists())

    def test_outputs_cannot_alias_referenced_inputs(self):
        for alias_kind in ("same_path", "hardlink", "symlink"):
            for mode in ("dataloader", "lookup", "runtime", "promotion"):
                with self.subTest(alias_kind=alias_kind, mode=mode):
                    adamw, forward = self.lookup_plans()
                    source = self.shard("source.i32", [1, 2, 3, 4]) if mode != "lookup" else adamw
                    before = source.read_bytes()
                    alias = self.root / "alias.bin"
                    alias.unlink(missing_ok=True)
                    if alias_kind == "same_path":
                        alias = source
                    elif alias_kind == "hardlink":
                        alias.hardlink_to(source)
                    else:
                        alias.symlink_to(source)
                    if mode == "dataloader":
                        args = [256, 1, 1, 0, source]
                    elif mode == "lookup":
                        args = [adamw, forward]
                    elif mode == "runtime":
                        args = [4, source]
                    else:
                        args = [4, 1, "step1", source, "stream", "muon", "ckpt", "next", "next_stream"]
                    self.run_writer(mode, alias, *args, ok=False)
                    self.assertEqual(source.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
