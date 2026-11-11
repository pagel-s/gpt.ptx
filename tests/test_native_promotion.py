"""CPU integration test: native checkpoint promotion -> frozen inference manifests."""

import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class NativePromotionTests(unittest.TestCase):
    def test_native_promotion_preserves_selected_checkpoint(self):
        with tempfile.TemporaryDirectory(prefix="native-promotion-") as temp:
            repo = Path(temp)
            for name in ["build/build_native_manifest.sh", "build/promote_native_checkpoint.sh",
                         "build/build_d24_frontier_promotion.sh", "tools/native_manifest.asm",
                         "asm/sys.asm", "asm/sys.inc", "tests/test_d24_frontier_promotion.asm"]:
                output = repo / name
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / name, output)
            schedule = repo / "tests/benchmark_schedule"
            schedule.mkdir()
            old_promotion_manifest = schedule / "d24_frontier_promotion_manifest.bin"
            old_promotion_manifest.write_bytes(b"previous promotion configuration")
            prefix = "native_fixture"
            base = schedule / prefix
            Path(f"{base}_schedule_fields.txt").write_text(
                "depth=4\nmodel_dim=2\nhead_dim=2\nvocab_size=4\n"
            )

            stream = [0] * 11
            stream[4], stream[7], stream[8], stream[9], stream[10] = 42, 16, 0, 2, 8
            Path(f"{base}_frontier_parameter_stream_i64.bin").write_bytes(struct.pack("<11q", *stream))
            Path(f"{base}_frontier_parameter_source_f32.bin").write_bytes(struct.pack("<2f", 1, 2))
            muon = [0] * 15
            muon[2], muon[5], muon[8] = 42, 16, 2
            muon[9] = 1
            Path(f"{base}_muon_matrix_plan_i64.bin").write_bytes(struct.pack("<15q", *muon))
            (schedule / "d24_muon_gate_optimizer_checkpoint_f32.bin").write_bytes(
                bytes(16) + struct.pack("<2f", 7, 8)
            )

            adamw = []
            offset = 0
            for kind, layer, count, dim0, dim1 in [
                (0, -1, 4, 2, 2), (1, -1, 4, 2, 2),
                (10, -1, 4, 4, 1), (11, -1, 4, 4, 1),
                (9, 1, 8, 4, 2), (9, 3, 8, 4, 2),
            ]:
                row = [0] * 13
                row[3], row[4], row[5], row[9], row[10], row[11] = kind, layer, offset, count, dim0, dim1
                adamw.append(row)
                offset += count * 4
            Path(f"{base}_adamw_plan_i64.bin").write_bytes(
                b"".join(struct.pack("<13q", *row) for row in adamw)
            )
            checkpoint = struct.pack("<32f", *range(100, 132))
            shared_checkpoint = schedule / "d24_adamw_optimizer_checkpoint_f32.bin"
            shared_checkpoint.write_bytes(checkpoint)
            forward = []
            for layer in [1, 3]:
                row = [0] * 131
                row[2], row[5], row[28], row[43], row[44] = layer, 1, 2, 1, 2
                forward.append(row)
            Path(f"{base}_layer_forward_plan_i64.bin").write_bytes(
                b"".join(struct.pack("<131q", *row) for row in forward)
            )

            receipt_path = schedule / "d24_native_checkpoint_receipt.bin"
            receipt = (b"BMCNAT01" + struct.pack("<q", 3)
                       + prefix.encode().ljust(256, b"\0")
                       + struct.pack("<5q", 4, 2, 2, 4, 2))
            receipt_path.write_bytes(receipt)

            env = os.environ.copy()
            command = ["bash", "build/promote_native_checkpoint.sh", prefix, "step3", "3"]

            def rejected():
                result = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertFalse(Path(f"{base}_runtime_manifest_step3.bin").exists())

            # A previous profile/run or incomplete checkpoint cannot be promoted
            # merely because the global output files still exist.
            receipt_path.unlink()
            rejected()
            invalid_receipts = [
                receipt[:-1], b"WRONGMAG" + receipt[8:],
                receipt[:8] + struct.pack("<q", 2) + receipt[16:],
                receipt[:16] + b"other_profile".ljust(256, b"\0") + receipt[272:],
                receipt[:272] + struct.pack("<5q", 4, 3, 2, 4, 2),
                receipt[:272] + struct.pack("<5q", 4, 2, 2, 4, 3),
            ]
            for invalid in invalid_receipts:
                receipt_path.write_bytes(invalid)
                rejected()
            receipt_path.write_bytes(receipt)
            for corrupted in [checkpoint[:-1], checkpoint + bytes(4)]:
                shared_checkpoint.write_bytes(corrupted)
                rejected()
            shared_checkpoint.write_bytes(checkpoint)
            muon_checkpoint = schedule / "d24_muon_gate_optimizer_checkpoint_f32.bin"
            valid_muon = muon_checkpoint.read_bytes()
            for corrupted in [valid_muon[:-1], valid_muon + bytes(4)]:
                muon_checkpoint.write_bytes(corrupted)
                rejected()
            muon_checkpoint.write_bytes(valid_muon)
            result = subprocess.run(
                command,
                cwd=repo, env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(old_promotion_manifest.read_bytes(), b"previous promotion configuration")
            source = Path(f"{base}_frontier_parameter_source_step3_f32.bin").read_bytes()
            self.assertEqual(source, bytes(16) + struct.pack("<2f", 7, 8))
            next_stream = list(struct.unpack("<11q", Path(f"{base}_frontier_parameter_stream_step3_i64.bin").read_bytes()))
            self.assertEqual(next_stream[8], 16)
            for start, stem in [(0, "wte_seed"), (4, "lm_head_seed"),
                                (8, "resid_lambda_seed"), (12, "x0_lambda_seed")]:
                expected = struct.pack("<4f", *range(100 + start, 104 + start))
                self.assertEqual(Path(f"{base}_{stem}_step3_f32.bin").read_bytes(), expected)
            snapshot = Path(f"{base}_adamw_checkpoint_step3_f32.bin")
            self.assertEqual(snapshot.read_bytes(), checkpoint)
            shared_checkpoint.write_bytes(bytes(len(checkpoint)))
            self.assertEqual(snapshot.read_bytes(), checkpoint)

            runtime = Path(f"{base}_runtime_manifest_step3.bin").read_bytes()
            self.assertEqual(runtime, Path(f"{base}_runtime_manifest.bin").read_bytes())
            self.assertEqual(runtime[:16], b"D24RTMF1" + struct.pack("<q", 13))
            paths = [runtime[16 + i * 256:16 + (i + 1) * 256].split(b"\0", 1)[0].decode()
                     for i in range(13)]
            self.assertEqual(paths[7], f"tests/benchmark_schedule/{prefix}_adamw_checkpoint_step3_f32.bin")
            self.assertEqual(paths[8], f"tests/benchmark_schedule/{prefix}_value_embed_lookup_step3_i64.bin")
            lookup = Path(f"{base}_value_embed_lookup_step3_i64.bin").read_bytes()
            self.assertEqual(lookup, struct.pack("<10q", 1, 16, 4, 2, 4, 3, 24, 4, 2, 4))
            state = Path(f"{base}_train_state_i64.bin").read_bytes()
            self.assertEqual(state[:8], b"D24TRNST")
            self.assertEqual(struct.unpack("<5q", state[8:48]), (1, 3, 4, -1, -1))


if __name__ == "__main__":
    unittest.main()
