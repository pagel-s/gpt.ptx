#!/usr/bin/env python3
"""Data-parallel: mask a microbatch plan so a DP process runs only its rank-subset.

The runtime runs every train-split (SPLIT_ID==0) row and skips SPLIT_ID!=0 rows, and
requires row_index == MICRO_ORDINAL. So for DP we keep all 40 rows in place (index
preserved) and just flip the SPLIT_ID of train rows NOT owned by this process to 2
(skip). A DP world of N processes over a plan world_size W (=8): process p owns
plan-ranks [p*W//N, (p+1)*W//N).

Emits the masked plan and prints the owned train-row count + the highest owned train
ordinal (use as -DMICRO_SMOKE_ROW for that process's build).

Usage: dp_mask_microbatch_plan.py IN.bin OUT.bin --rank P --dp-world N [--plan-world W]
"""
import argparse
import struct
import sys

FIELDS = 12          # MICRO_BATCH_FIELDS
SPLIT_ID = 0         # MICRO_SPLIT_ID
ORDINAL = 1          # MICRO_ORDINAL
RANK = 3             # MICRO_RANK
TRAIN = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile")
    ap.add_argument("outfile")
    ap.add_argument("--rank", type=int, required=True)       # this DP process
    ap.add_argument("--dp-world", type=int, required=True)   # number of DP processes
    ap.add_argument("--plan-world", type=int, default=8)     # plan world_size
    a = ap.parse_args()

    W, N, p = a.plan_world, a.dp_world, a.rank
    if W % N != 0:
        sys.exit(f"dp-world {N} must divide plan-world {W}")
    lo, hi = p * W // N, (p + 1) * W // N   # owned plan-ranks [lo, hi)

    data = bytearray(open(a.infile, "rb").read())
    assert len(data) % (FIELDS * 8) == 0, "plan size not a multiple of row bytes"
    nrows = len(data) // (FIELDS * 8)
    vals = list(struct.unpack(f"<{nrows*FIELDS}q", data))

    owned, highest = 0, -1
    for r in range(nrows):
        base = r * FIELDS
        if vals[base + SPLIT_ID] != TRAIN:
            continue                        # leave val/other rows alone
        rank = vals[base + RANK]
        if lo <= rank < hi:
            owned += 1
            highest = max(highest, vals[base + ORDINAL])
        else:
            vals[base + SPLIT_ID] = 2        # mask: skip in this process

    out = struct.pack(f"<{nrows*FIELDS}q", *vals)
    open(a.outfile, "wb").write(out)
    if owned == 0 or highest < 0:
        sys.exit(f"rank {p}/{N} owns NO train rows (ranks [{lo},{hi}))")
    print(f"dp rank {p}/{N}: owns plan-ranks [{lo},{hi}) -> {owned} train rows, "
          f"MICRO_SMOKE_ROW={highest}")


if __name__ == "__main__":
    main()
