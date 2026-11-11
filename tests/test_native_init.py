"""Independent NumPy reconstruction and bounds tests for native parameter init."""

import os
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/native_init"


class NativeInitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["bash", "build/build_native_init.sh"], cwd=ROOT, check=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="native-init-")
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.output = self.folder / "initial.bin"
        self.plan = self.folder / "adamw.bin"
        self.wte = self.folder / "wte.bin"
        self.resid = self.folder / "resid.bin"
        self.x0 = self.folder / "x0.bin"
        np.array([0.25, -0.75, 0, 2, -1.5, 0.125, -0.0, 1e-20], dtype="<f4").tofile(self.wte)
        np.array([1.1, 1.2], dtype="<f4").tofile(self.resid)
        np.array([0.1, 0.2], dtype="<f4").tofile(self.x0)
        self.rows = []
        for kind, layer, offset, d0, d1 in [
            (0, -1, 0, 2, 4), (1, -1, 64, 2, 4), (9, 3, 128, 3, 4),
            (10, -1, 208, 2, 1), (11, -1, 224, 2, 1), (9, 1, 240, 3, 4),
            (12, -1, 304, 1, 1), (13, -1, 320, 2, 1), (14, -1, 352, 1, 1),
        ]:
            row = [0] * 13
            row[3], row[4], row[5], row[9], row[10], row[11] = kind, layer, offset, d0 * d1, d0, d1
            self.rows.append(row)
        self.save_plan()

    def save_plan(self):
        self.plan.write_bytes(b"".join(struct.pack("<13q", *row) for row in self.rows))

    def run_init(self, *, output=None, seed=None, ok=True):
        args = [BIN, output or self.output, self.plan, self.wte, self.resid, self.x0]
        if seed is not None:
            args.append(str(seed))
        result = subprocess.run(args, capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr.decode())
        return result

    def expected(self, seed):
        extent = max(row[5] + 4 * row[9] for row in self.rows)
        image = np.zeros(extent // 4, dtype="<f4")
        state = seed
        mask = (1 << 64) - 1
        scale = np.float32(0.02 / (1 << 24))
        for row in self.rows:
            kind, start, count = row[3], row[5] // 4, row[9]
            if kind in (0, 1, 10, 11):
                path = self.wte if kind in (0, 1) else self.resid if kind == 10 else self.x0
                image[start:start + count] = np.fromfile(path, dtype="<f4")
            elif kind == 9:
                for index in range(count):
                    state ^= state >> 12
                    state ^= (state << 25) & mask
                    state ^= state >> 27
                    word = (state * 2685821657736338717) & mask
                    centered = np.float32((word >> 40) - (1 << 23))
                    image[start + index] = np.float32(centered * scale)
        return image.tobytes()

    def test_all_parameter_kinds_match_independent_reference(self):
        self.run_init()
        self.assertEqual(self.output.read_bytes(), self.expected(42))
        first = self.output.read_bytes()
        self.run_init()
        self.assertEqual(self.output.read_bytes(), first)
        self.run_init(seed=147)
        self.assertEqual(self.output.read_bytes(), self.expected(147))
        self.assertNotEqual(self.output.read_bytes(), first)
        self.assertTrue(np.isfinite(np.fromfile(self.output, dtype="<f4")).all())

    def test_plan_and_seed_errors_leave_existing_output_untouched(self):
        self.output.write_bytes(b"keep existing output")
        original_plan = self.plan.read_bytes()
        for row_index, column, value in [(0, 5, 1), (0, 5, -4), (1, 5, 0),
                                          (2, 9, 0), (2, 3, 8), (2, 10, 2**62),
                                          (2, 5, 2**63 - 4), (5, 4, 3)]:
            with self.subTest(row=row_index, column=column, value=value):
                rows = [row.copy() for row in self.rows]
                rows[row_index][column] = value
                self.plan.write_bytes(b"".join(struct.pack("<13q", *row) for row in rows))
                self.run_init(ok=False)
                self.assertEqual(self.output.read_bytes(), b"keep existing output")
        self.plan.write_bytes(original_plan[:-1])
        self.run_init(ok=False)
        self.plan.write_bytes(original_plan)
        original_seed = self.wte.read_bytes()
        for seed_data in [original_seed + bytes(4), original_seed[:-1],
                          struct.pack("<f", float("nan")) + original_seed[4:],
                          struct.pack("<f", float("inf")) + original_seed[4:]]:
            self.wte.write_bytes(seed_data)
            self.run_init(ok=False)
            self.assertEqual(self.output.read_bytes(), b"keep existing output")
        self.wte.write_bytes(original_seed)
        self.run_init(seed=0, ok=False)

    def test_input_aliases_preserve_original_files(self):
        for source in (self.plan, self.wte, self.resid, self.x0):
            before = source.read_bytes()
            for kind in ("same", "hard", "symbolic"):
                alias = self.folder / "alias.bin"
                alias.unlink(missing_ok=True)
                if kind == "same":
                    alias = source
                elif kind == "hard":
                    alias.hardlink_to(source)
                else:
                    alias.symlink_to(source)
                self.run_init(output=alias, ok=False)
                self.assertEqual(source.read_bytes(), before)

    def test_sparse_offsets_above_two_gibibytes(self):
        self.rows[-1][5] = (1 << 31) + 8
        self.save_plan()
        self.run_init()
        self.assertEqual(self.output.stat().st_size, (1 << 31) + 12)
        # The unused parameter and large gaps remain sparse zero-filled extents.
        with self.output.open("rb") as file:
            file.seek(1 << 31)
            self.assertEqual(file.read(12), bytes(12))
        self.assertLess(self.output.stat().st_blocks * 512, 1 << 20)

    def test_full_tables_cross_io_and_random_generation_chunk_boundaries(self):
        np.linspace(-1, 1, 20000, dtype="<f4").tofile(self.wte)
        offset = 0
        for row in self.rows:
            if row[3] in (0, 1, 9):
                row[9], row[10], row[11] = 20000, 5000, 4
            row[5] = offset
            offset += row[9] * 4 + 16
        self.save_plan()
        self.run_init()
        self.assertEqual(self.output.read_bytes(), self.expected(42))


if __name__ == "__main__":
    unittest.main()
