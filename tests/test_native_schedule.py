"""CPU oracle tests for parameterized, syscall-only native model preparation.

Run: .venv/bin/python -m unittest discover -s tests -p test_native_schedule.py
Python is used exclusively as the independent test oracle. Production generation
is the ELF built by build/build_native_schedule.sh; no generated fixtures are
embedded in these tests.
"""

import contextlib
import hashlib
import importlib.util
import io
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "build/native_schedule"
PLACEHOLDERS = ("adamw_seed_param", "adamw_seed_grad", "adamw_seed_zero")


class NativeScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["bash", "build/build_native_schedule.sh"], cwd=ROOT, check=True)
        spec = importlib.util.spec_from_file_location(
            "native_schedule_test_reference", ROOT / "tools/reference_schedule.py"
        )
        cls.reference = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.reference
        spec.loader.exec_module(cls.reference)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="native-schedule-test-")
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def run_generator(self, *args, bf16=False, ok=True):
        environment = os.environ.copy()
        environment["D24_BF16_ACT"] = "1" if bf16 else "0"
        result = subprocess.run(
            [str(BIN), *map(str, args)], cwd=self.folder, env=environment,
            capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode == 0, ok, result.stderr.decode())
        return result

    def compare_reference(self, profile, depth, width, context, *, custom=False, bf16=False):
        native = self.folder / f"{profile}-native-{int(bf16)}"
        expected = self.folder / f"{profile}-reference-{int(bf16)}"
        native.mkdir()
        expected.mkdir()
        args = [profile, native]
        if custom:
            args.extend((depth, width, context))
        self.run_generator(*args, bf16=bf16)

        ref = self.reference
        config = ref.ScheduleConfig(
            name=profile, depth=depth, aspect_ratio=width // depth, head_dim=64,
            seq_len=context, vocab_size=256, device_batch_size=1, world_size=1,
            total_batch_size=context, eval_tokens=2 * context,
            target_param_data_ratio=2.0, bounded_token_rows=context,
            real_gradient_contributions=True, eval_windows=2,
            native_embeddings=True,
        )
        _, topology, _ = ref.topology(config)
        groups = ref.optimizer_group_index(config)
        states = ref.optimizer_state_index(topology, groups)
        adamw = ref.d24_adamw_plan(topology, groups, states)
        original_chunks = ref.d24_adamw_chunk_plan(adamw)
        # The original reference otherwise writes three 37 MiB diagnostic
        # seeds. Reducing this limit changes only those unused fixtures: every
        # native AdamW tensor fits, and the original chunk plan is checked below.
        with patch.multiple(
            ref, OUT_DIR=expected,
            ADAMW_MAX_BOUNDED_SAMPLE_VALUES=256 * width,
            BF16_ACT_SLOTS={"mlp_act"} if bf16 else set(),
            SCORES_BF16=bf16, SCORE_DTYPE_BYTES=2 if bf16 else 4,
        ), contextlib.redirect_stdout(io.StringIO()):
            ref.write_case(config)

        native_names = {p.name for p in native.glob(f"{profile}_*.bin")}
        reference_names = {p.name for p in expected.glob(f"{profile}_*.bin")}
        self.assertEqual(native_names, reference_names)
        integers = sorted(expected.glob(f"{profile}_*_i64.bin"))
        self.assertEqual(len(integers), 48)
        for reference in integers:
            with self.subTest(profile=profile, bf16=bf16, integer=reference.name):
                self.assertEqual((native / reference.name).read_bytes(), reference.read_bytes())
        chunks = np.fromfile(expected / f"{profile}_adamw_chunk_plan_i64.bin", dtype="<i8").reshape(-1, 13)
        np.testing.assert_array_equal(chunks, original_chunks)

        for reference in sorted(expected.glob(f"{profile}_*_f32.bin")):
            if any(reference.name == f"{profile}_{name}_f32.bin" for name in PLACEHOLDERS):
                continue
            with self.subTest(profile=profile, bf16=bf16, floating=reference.name):
                actual = np.fromfile(native / reference.name, dtype="<f4")
                desired = np.fromfile(reference, dtype="<f4")
                self.assertEqual(actual.shape, desired.shape)
                self.assertTrue(np.isfinite(actual).all())
                if reference.name.endswith("_lm_head_seed_f32.bin"):
                    # SSE and NumPy form the small uniform head interpolation
                    # in different orders; allow at most 2e-9 absolute error.
                    self.assertLessEqual(float(np.max(np.abs(actual - desired))), 2e-9)
                else:
                    np.testing.assert_array_max_ulp(actual, desired, maxulp=3)
        actual_f64 = np.fromfile(native / f"{profile}_schedule_f64.bin", dtype="<f8")
        expected_f64 = np.fromfile(expected / f"{profile}_schedule_f64.bin", dtype="<f8")
        self.assertEqual(actual_f64.shape, expected_f64.shape)
        self.assertTrue(np.isfinite(actual_f64).all())
        np.testing.assert_allclose(actual_f64, expected_f64, rtol=2e-14, atol=1e-14)

        maximum_chunk = int(chunks[:, 6].max())
        for name in PLACEHOLDERS:
            placeholder = native / f"{profile}_{name}_f32.bin"
            self.assertEqual(placeholder.stat().st_size, maximum_chunk * 4)
            self.assertEqual(placeholder.read_bytes(), bytes(maximum_chunk * 4))
        fields = dict(
            line.split("=", 1) for line in (native / f"{profile}_schedule_fields.txt").read_text().splitlines()
            if "=" in line
        )
        schedule = np.fromfile(native / f"{profile}_schedule_i64.bin", dtype="<i8")
        for index, key in enumerate(ref.I64_FIELDS):
            self.assertEqual(int(fields[key]), int(schedule[index]))

    def test_defaults_and_generic_configurations_match_reference(self):
        for profile, depth, width, context, custom in (
            ("native_byte_small", 4, 128, 32, False),
            ("native_byte_medium", 6, 192, 64, False),
            ("native_byte_custom", 8, 256, 128, True),
            ("native_byte_narrow", 4, 64, 17, True),
        ):
            with self.subTest(profile=profile):
                self.compare_reference(profile, depth, width, context, custom=custom)

    def test_bf16_plan_sizes_match_reference(self):
        self.compare_reference("native_byte_small", 4, 128, 32, bf16=True)

    def test_repeated_generation_is_deterministic(self):
        destination = self.folder / "deterministic"
        args = ("native_byte_repeat", destination, 4, 64, 17)
        self.run_generator(*args)

        def digest():
            return {
                p.name: hashlib.sha256(p.read_bytes()).digest()
                for p in destination.iterdir() if p.is_file()
            }

        before = digest()
        self.run_generator(*args)
        self.assertEqual(digest(), before)

    def test_invalid_arguments_leave_existing_outputs_untouched(self):
        destination = self.folder / "existing"
        destination.mkdir()
        sentinel = destination / "native_byte_small_schedule_i64.bin"
        sentinel.write_bytes(b"keep existing plans")

        def snapshot():
            return {
                str(path.relative_to(self.folder)): (path.stat().st_mtime_ns, path.read_bytes())
                for path in self.folder.rglob("*") if path.is_file()
            }

        before = snapshot()
        invalid = [(), ("native_byte_small", ""), ("unknown_default", destination)]
        for name in ("", "bad-name", "../escape", "bad/name", "bad name", "a" * 96):
            invalid.append((name, destination, 4, 128, 32))
        for position, values in (
            (0, (0, 3, 5, 34, -4, "+4", "4x", "", 2**63, "9" * 80)),
            (1, (0, 63, 65, 1088, -64, 2**63)),
            (2, (0, -1, 2049, 2**63)),
        ):
            for value in values:
                dimensions = [4, 128, 32]
                dimensions[position] = value
                invalid.append(("native_byte_small", destination, *dimensions))
        invalid.extend((
            ("native_byte_small", destination, 4),
            ("native_byte_small", destination, 4, 128),
            ("native_byte_small", destination, 4, 128, 32, "extra"),
            ("native_byte_small", destination, 32, 1024, 1),  # iteration cap
        ))
        for args in invalid:
            with self.subTest(args=args):
                self.run_generator(*args, ok=False)
                self.assertEqual(snapshot(), before)
                self.assertEqual(set(destination.iterdir()), {sentinel})
                self.assertFalse((self.folder / "tests").exists())

    def test_elf_has_no_dynamic_loader_or_dynamic_dependencies(self):
        executable = BIN.read_bytes()
        self.assertEqual(executable[:6], b"\x7fELF\x02\x01")  # ELF64, little endian
        offset = struct.unpack_from("<Q", executable, 32)[0]
        entry_size, count = struct.unpack_from("<HH", executable, 54)
        program_types = {
            struct.unpack_from("<I", executable, offset + index * entry_size)[0]
            for index in range(count)
        }
        self.assertNotIn(3, program_types, "PT_INTERP requires a dynamic loader")
        self.assertNotIn(2, program_types, "PT_DYNAMIC permits runtime library dependencies")


if __name__ == "__main__":
    unittest.main()
