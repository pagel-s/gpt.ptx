"""Compare native build defines against the former NumPy computations."""

import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gen_benchmark_schedule as plans


class NativePlanInfoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["bash", "build/build_native_plan_info.sh"], cwd=ROOT, check=True)
        cls.temp = tempfile.TemporaryDirectory(prefix="native-plan-reference-")
        cls.folder = Path(cls.temp.name)
        previous = plans.OUT_DIR
        try:
            plans.OUT_DIR = cls.folder
            for name in ("native_byte_small", "native_byte_medium", "tiny"):
                plans.write_case(plans.schedule_config_by_name(name))
        finally:
            plans.OUT_DIR = previous

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def table(self, prefix, name, fields):
        return np.fromfile(self.folder / f"{prefix}_{name}_i64.bin", dtype=np.int64).reshape(-1, fields)

    def reference(self, prefix, mode):
        if mode == "runtime":
            fields = dict(line.split("=", 1) for line in
                          (self.folder / f"{prefix}_schedule_fields.txt").read_text().splitlines()
                          if "=" in line)
            result = {key: int(fields[source]) for key, source in [
                ("D24_LAYER_COUNT", "depth"), ("D24_BATCH_SIZE", "device_batch_size"),
                ("D24_SEQ_LEN", "seq_len"), ("D24_HIDDEN_DIM", "model_dim"),
                ("D24_HEAD_DIM", "head_dim"), ("LM_HEAD_BOUND_VOCAB", "padded_vocab_size"),
                ("D24_VOCAB_SIZE", "vocab_size"),
            ]}
            micro = self.table(prefix, "microbatch_plan", 12)
            token_counts = np.unique(micro[:, 7])
            self.assertEqual(token_counts.size, 1)
            train = np.flatnonzero(micro[:, 0] == 0)
            result["MICRO_TOKEN_COUNT_VALUE"] = int(token_counts[0])
            result["MICRO_SMOKE_ROW"] = int(train[train <= 31][-1])
            for key, stem, fields in [
                ("TOPOLOGY_ROWS", "topology_rows", plans.TOPOLOGY_ROW_FIELDS),
                ("ACTIVATION_WORKSPACE_PLAN_ROWS", "activation_workspace_plan", plans.ACTIVATION_WORKSPACE_PLAN_FIELDS),
                ("LAYER_PARAM_INDEX_ROWS", "layer_param_index", plans.LAYER_PARAM_INDEX_FIELDS),
                ("ALL_LAYER_FORWARD_PLAN_ROWS", "layer_forward_plan", plans.LAYER_FORWARD_PLAN_FIELDS),
                ("FORWARD_RESIDENCY_ROWS", "forward_residency_plan", plans.FORWARD_RESIDENCY_PLAN_FIELDS),
                ("PARAMETER_STAGE_PLAN_ROWS", "parameter_stage_plan", plans.PARAMETER_STAGE_PLAN_FIELDS),
                ("FRONTIER_PARAMETER_STREAM_ROWS", "frontier_parameter_stream", plans.FRONTIER_PARAMETER_STREAM_FIELDS),
            ]:
                result[key] = self.table(prefix, stem, len(fields)).shape[0]
            result["D24_BOUNDED_TOKEN_ROWS"] = int(np.unique(self.table(prefix, "layer_forward_plan", 131)[:, 28])[0])
            return result
        if mode == "adamw":
            chunks = self.table(prefix, "adamw_chunk_plan", 13)
            reduction = self.table(prefix, "adamw_gradient_reduction_plan", 11)
            return dict(
                ADAMW_ROWS=self.table(prefix, "adamw_plan", 13).shape[0],
                ADAMW_CHUNK_ROWS=chunks.shape[0], SAMPLE_VALUES=int(chunks[:, 6].max()),
                CONTRIBUTIONS=self.table(prefix, "gradient_contribution_plan", 8).shape[0],
                D24_MODEL_DIM=int(self.table(prefix, "topology_meta", 22)[0, 1]),
                D24_VOCAB_SIZE=int(self.table(prefix, "topology_meta", 22)[0, 6]),
                D24_BOUNDED_TOKEN_ROWS=int(self.table(prefix, "layer_forward_plan", 131)[0, 28]),
                ADAMW_GRAD_ACCUM=int(reduction[0, 7]), ADAMW_WORLD_SIZE=int(reduction[0, 8]),
            )
        gate = self.table(prefix, "muon_gate_plan", 15)
        first = gate[0]
        for col in (10, 11, 12, 13, 14):
            self.assertTrue(np.all(gate[:, col] == first[col]))
        dim = int(self.table(prefix, "topology_meta", 22)[0, 1])
        return dict(
            PLAN_ROWS=gate.shape[0], GATE_DIM0=int(first[10]), GATE_DIM1=int(first[11]),
            GATE_VALUES=int(first[8]), FACTOR_VALUES=int(first[9]),
            GATE_POLAR_TALL=int(first[13]), GATE_VARIANCE_TALL=int(first[14]),
            GROUP_ID=int(first[12]), LARGE_DIM=dim, MAX_DIM=4 * dim,
            MATRIX_PLAN_ROWS=self.table(prefix, "muon_matrix_plan", 15).shape[0],
        )

    def test_profile_defines_match_numpy_for_three_model_sizes(self):
        env = os.environ | {"NATIVE_PLAN_ROOT": str(self.folder)}
        for prefix in ("native_byte_small", "native_byte_medium", "tiny"):
            for mode in ("runtime", "adamw", "muon"):
                with self.subTest(prefix=prefix, mode=mode):
                    output = subprocess.check_output(
                        ["bash", "tools/native_build_info.sh", mode, prefix], cwd=ROOT, env=env, text=True
                    )
                    actual = {key: int(value) for key, value in
                              (line.split("=", 1) for line in output.splitlines())}
                    self.assertEqual(actual, self.reference(prefix, mode))
            output = subprocess.check_output(
                ["bash", "tools/native_build_info.sh", "source-bytes", prefix], cwd=ROOT, env=env, text=True
            )
            stream = self.table(prefix, "frontier_parameter_stream", 11)
            self.assertEqual(int(output), int((stream[:, 7] + stream[:, 10]).max()))

    def test_exact_signed_i64_and_invalid_tables(self):
        path = self.folder / "edge.bin"
        path.write_bytes(struct.pack("<4q", -(2**63), 2**63 - 1, 2**53 + 1, 2))
        tool = ROOT / "build/native_plan_info"
        self.assertEqual(subprocess.check_output([tool, "value", path, "2", "0", "0"], text=True).strip(), str(-(2**63)))
        self.assertEqual(subprocess.check_output([tool, "max", path, "2", "1"], text=True).strip(), str(2**63 - 1))
        path.write_bytes(struct.pack("<2q", 2**53 + 1, 2))
        self.assertEqual(subprocess.check_output([tool, "extent", path, "2", "0", "1"], text=True).strip(), str(2**53 + 3))
        path.write_bytes(struct.pack("<2q", 2**63 - 1, 1))
        self.assertNotEqual(subprocess.run([tool, "extent", path, "2", "0", "1"], capture_output=True).returncode, 0)
        path.write_bytes(b"ragged")
        self.assertNotEqual(subprocess.run([tool, "rows", path, "2"], capture_output=True).returncode, 0)
        subprocess.run([tool, "step", path, "147"], check=True)
        self.assertEqual(path.read_bytes(), struct.pack("<q", 147))

    def test_mixed_columns_and_sparse_smoke_rows_are_checked(self):
        path = self.folder / "mixed.bin"
        tool = ROOT / "build/native_plan_info"
        path.write_bytes(struct.pack("<4q", 1, 2, 3, 2))
        self.assertNotEqual(subprocess.run([tool, "uniform", path, "2", "0"], capture_output=True).returncode, 0)
        rows = np.ones((34, 12), dtype=np.int64)
        rows[17, 0] = 0
        rows[32, 0] = 0
        rows.tofile(path)
        self.assertEqual(subprocess.check_output([tool, "smoke", path, "12", "31"], text=True).strip(), "17")
        rows[17, 0] = 1
        rows.tofile(path)
        self.assertNotEqual(subprocess.run([tool, "smoke", path, "12", "31"], capture_output=True).returncode, 0)


if __name__ == "__main__":
    unittest.main()
