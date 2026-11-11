"""CPU oracle tests for parameterized, syscall-only native model preparation.

Run: .venv/bin/python -m unittest discover -s tests -p test_schedule.py
Python is used exclusively as the independent test oracle. Production generation
is the ELF built by build/build_schedule.sh; no generated fixtures are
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
BIN = ROOT / "build/schedule"
PLACEHOLDERS = ("adamw_seed_param", "adamw_seed_grad", "adamw_seed_zero")


class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["bash", "build/build_schedule.sh"], cwd=ROOT, check=True)
        spec = importlib.util.spec_from_file_location(
            "schedule_test_reference", ROOT / "tools/reference_schedule.py"
        )
        cls.reference = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.reference
        spec.loader.exec_module(cls.reference)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="native-schedule-test-")
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)

    def run_generator(self, *args, bf16=False, batch=1, accum=1, ok=True):
        environment = os.environ.copy()
        environment["D24_BF16_ACT"] = "1" if bf16 else "0"
        environment["DEVICE_BATCH_SIZE"] = str(batch)
        environment["D24_GRAD_ACCUM_STEPS"] = str(accum)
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
            token_embeddings=True,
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

        names = {p.name for p in native.glob(f"{profile}_*.bin")}
        reference_names = {p.name for p in expected.glob(f"{profile}_*.bin")}
        self.assertEqual(names, reference_names)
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
            ("small", 4, 128, 32, False),
            ("medium", 6, 192, 64, False),
            ("custom", 8, 256, 128, True),
            ("narrow", 4, 64, 17, True),
        ):
            with self.subTest(profile=profile):
                self.compare_reference(profile, depth, width, context, custom=custom)

    def test_bf16_plan_sizes_match_reference(self):
        self.compare_reference("small", 4, 128, 32, bf16=True)

    def test_device_batches_match_independent_layout_and_schedule(self):
        ref = self.reference
        for depth, width, context, batch, accum in (
            (4, 64, 1, 64, 1),
            (4, 64, 37, 3, 3),
            (6, 192, 129, 2, 2),
            (8, 256, 128, 8, 1),
        ):
            with self.subTest(context=context, batch=batch, accum=accum):
                profile = f"b{batch}s{context}a{accum}"
                destination = self.folder / profile
                self.run_generator(profile, destination, depth, width, context,
                                   batch=batch, accum=accum)
                token_rows = batch * context
                config = ref.ScheduleConfig(
                    name=profile, depth=depth, aspect_ratio=width // depth, head_dim=64,
                    seq_len=context, vocab_size=256, device_batch_size=batch, world_size=1,
                    total_batch_size=token_rows * accum, eval_tokens=2 * token_rows,
                    target_param_data_ratio=2.0, bounded_token_rows=token_rows,
                    real_gradient_contributions=True, eval_windows=2, token_embeddings=True,
                )
                i64, f64 = ref.schedule(config)
                topology_meta, _, _ = ref.topology(config)

                def read(name, columns):
                    return np.fromfile(destination / f"{profile}_{name}_i64.bin",
                                       dtype="<i8").reshape(-1, columns)

                np.testing.assert_array_equal(read("schedule", len(ref.I64_FIELDS))[0],
                                              [i64[key] for key in ref.I64_FIELDS])
                np.testing.assert_array_equal(read("data_split_plan", 13), ref.d24_data_split_plan(i64))
                np.testing.assert_array_equal(read("microbatch_plan", 12),
                                              ref.d24_microbatch_plan(i64, eval_windows=2))
                np.testing.assert_array_equal(read("activation_workspace_plan", 10),
                                              ref.activation_workspace_plan(config, topology_meta, i64))
                np.testing.assert_allclose(
                    np.fromfile(destination / f"{profile}_schedule_f64.bin", dtype="<f8"),
                    [f64[key] for key in ref.F64_FIELDS], rtol=2e-14, atol=1e-14,
                )
                expected_optimizer = ref.optimizer_schedule(config, i64, f64)
                actual_optimizer = np.fromfile(destination / f"{profile}_optimizer_schedule_f32.bin", dtype="<f4")
                np.testing.assert_array_max_ulp(actual_optimizer, expected_optimizer.ravel(), maxulp=3)

                plan = read("layer_forward_plan", 131)
                self.assertTrue(np.all(plan[:, 28] == token_rows))
                self.assertTrue(np.all(plan[:, 52] == token_rows))
                self.assertTrue(np.all(plan[:, 53] == token_rows * 32 * 4))
                score = read("attention_score", 21)[0]
                self.assertEqual(int(score[14]), batch * (width // 64) * context * context)
                value = read("attention_value", 28)[0]
                self.assertEqual(int(value[20]), token_rows * (width // 64))
                self.assertEqual(int(value[21]), context)
                self.assertEqual(int(value[18]), token_rows * width)
                expected_trig = ref.rotary_qk_trig(topology_meta, token_rows=context)
                for kind, expected in zip(("cos", "sin"), expected_trig):
                    actual = np.fromfile(destination / f"{profile}_rotary_{kind}_seed_f32.bin", dtype="<f4")
                    actual = actual.reshape(batch, context, 32)
                    for sequence in actual:
                        np.testing.assert_array_max_ulp(sequence, expected, maxulp=3)
                    self.assertTrue(np.all(actual == actual[0]))
                for name in ("adamw_gradient_reduction_plan", "gradient_reduction_plan"):
                    reduction = read(name, 11)
                    self.assertTrue(np.all(reduction[:, 7] == accum))
                    self.assertTrue(np.all(reduction[:, 10] == accum))

    def test_invalid_device_batches_leave_existing_outputs_untouched(self):
        destination = self.folder / "existing_batch"
        destination.mkdir()
        sentinel = destination / "small_schedule_i64.bin"
        sentinel.write_bytes(b"preserve existing plans")
        for batch in (0, -1, 65, "", "+2", "2x", 2**63):
            with self.subTest(batch=batch):
                self.run_generator("small", destination, batch=batch, ok=False)
                self.assertEqual(sentinel.read_bytes(), b"preserve existing plans")
                self.assertEqual(set(destination.iterdir()), {sentinel})
        self.run_generator("small", destination, 4, 64, 2048, batch=33, ok=False)
        self.assertEqual(set(destination.iterdir()), {sentinel})

    def test_repeated_generation_is_deterministic(self):
        destination = self.folder / "deterministic"
        args = ("repeat", destination, 4, 64, 17)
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
        sentinel = destination / "small_schedule_i64.bin"
        sentinel.write_bytes(b"keep existing plans")

        def snapshot():
            return {
                str(path.relative_to(self.folder)): (path.stat().st_mtime_ns, path.read_bytes())
                for path in self.folder.rglob("*") if path.is_file()
            }

        before = snapshot()
        invalid = [(), ("small", ""), ("unknown_default", destination)]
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
                invalid.append(("small", destination, *dimensions))
        invalid.extend((
            ("small", destination, 4),
            ("small", destination, 4, 128),
            ("small", destination, 4, 128, 32, "extra"),
            ("small", destination, 32, 1024, 1),  # iteration cap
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
