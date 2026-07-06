"""Verify the on-device frontier source promote (tests/test_d24_fuse_promote.asm).

Rebuilds the promoted frontier parameter source with the same two-pass re-layout
the pure-host promoter uses (stream remap source_off->checkpoint_off, then Muon
updated-param overlay) and asserts it is byte-identical to the GPU output. Uses
memmaps so the 2.9GB output / 11GB checkpoint never fully materialize.
"""
import os
import sys
from pathlib import Path

import numpy as np

PREFIX = os.environ.get("BENCHMARK_PREFIX", "nanochat_d24_speedrun")
ROOT = Path("tests/benchmark_schedule")

STREAM_CK, STREAM_SRC, STREAM_PBC = 7, 8, 10
MUON_UPD, MUON_PC = 5, 8


def main() -> None:
    source = np.memmap(ROOT / f"{PREFIX}_frontier_parameter_source_f32.bin", np.uint8, "r")
    muon = np.memmap(ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin", np.uint8, "r")
    stream = np.fromfile(ROOT / f"{PREFIX}_frontier_parameter_stream_i64.bin", np.int64).reshape(-1, 11)
    mplan = np.fromfile(ROOT / f"{PREFIX}_muon_matrix_plan_i64.bin", np.int64).reshape(-1, 15)
    gpu = np.memmap(ROOT / "d24_fuse_promoted_source_f32.bin", np.uint8, "r")

    required = int((stream[:, STREAM_CK] + stream[:, STREAM_PBC]).max())
    if gpu.shape[0] != required:
        raise SystemExit(f"GPU output size {gpu.shape[0]} != required {required}")

    expect = np.zeros(required, np.uint8)
    for ck, src, pbc in stream[:, [STREAM_CK, STREAM_SRC, STREAM_PBC]]:
        expect[ck:ck + pbc] = source[src:src + pbc]
    for upd, pc in mplan[:, [MUON_UPD, MUON_PC]]:
        sz = int(pc) * 4
        expect[upd:upd + sz] = muon[upd:upd + sz]

    if not np.array_equal(expect, np.asarray(gpu)):
        diff = int(np.count_nonzero(expect != np.asarray(gpu)))
        first = int(np.argmax(expect != np.asarray(gpu)))
        raise SystemExit(f"FUSE PROMOTE MISMATCH: {diff} bytes differ, first at {first}")
    print(f"FUSE PROMOTE VERIFIED: on-device source re-layout byte-identical to reference ({required} bytes)")


if __name__ == "__main__":
    main()
