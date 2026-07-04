#!/usr/bin/env python3
"""Generate the flat metadata consumed by asm/infer.asm.

This script does not run model math. It reads the tiny flat model header and
emits the shape/byte contract that the assembly inference binary validates.
"""

from __future__ import annotations

import struct
import os
from pathlib import Path

import numpy as np


ROOT = Path("tests/model")
MODEL = ROOT / "tiny_model.bin"
OUT = ROOT / "infer_runtime_i64.bin"
FIELDS = ROOT / "infer_runtime_fields.txt"

FIELD_NAMES = [
    "seq_len",
    "vocab_size",
    "max_seq_len",
    "hidden_dim",
    "num_heads",
    "num_layers",
    "head_dim",
    "prompt_values",
    "prompt_bytes",
    "model_activation_values",
    "model_activation_bytes",
    "qkv_values",
    "qkv_bytes",
    "score_values",
    "score_bytes",
    "mlp_values",
    "mlp_bytes",
    "logit_values",
    "logit_bytes",
    "model_file_bytes",
    "embedding_grid_x",
    "embedding_block_x",
    "norm_grid_x",
    "norm_block_x",
    "matmul_block_x",
    "matmul_seq_grid_y",
    "qkv_matmul_grid_x",
    "qkv_bias_grid_x",
    "rowwise_block_x",
    "model_element_grid_x",
    "mlp_element_grid_x",
    "attention_rows",
    "attention_seq_block_x",
    "softmax_block_x",
    "lm_head_grid_x",
]


def read_header(path: Path) -> dict[str, int]:
    data = path.read_bytes()
    if len(data) < 28:
        raise SystemExit(f"{path} is too short for a tiny model header")
    magic, version, vocab, max_seq, hidden, heads, layers = struct.unpack("<4sIIIIII", data[:28])
    if magic != b"mGPT":
        raise SystemExit(f"{path} has bad magic {magic!r}")
    if version != 1:
        raise SystemExit(f"{path} has unsupported version {version}")
    if hidden % heads != 0:
        raise SystemExit(f"hidden_dim {hidden} is not divisible by num_heads {heads}")
    return {
        "vocab_size": vocab,
        "max_seq_len": max_seq,
        "hidden_dim": hidden,
        "num_heads": heads,
        "num_layers": layers,
        "head_dim": hidden // heads,
        "model_file_bytes": len(data),
    }


def main() -> None:
    if not MODEL.exists():
        raise SystemExit(
            f"{MODEL} is missing; generate the flat fixture with tools/export_model.py first"
        )
    header = read_header(MODEL)
    seq_len = int(os.environ.get("TINY_INFER_SEQ_LEN", "8"))
    if seq_len <= 0:
        raise SystemExit("TINY_INFER_SEQ_LEN must be positive")
    if seq_len > header["max_seq_len"]:
        raise SystemExit("tiny inference seq_len exceeds model max_seq_len")

    values = {
        "seq_len": seq_len,
        **header,
        "prompt_values": seq_len,
        "prompt_bytes": seq_len * np.dtype(np.int32).itemsize,
        "model_activation_values": seq_len * header["hidden_dim"],
        "model_activation_bytes": seq_len * header["hidden_dim"] * np.dtype(np.float32).itemsize,
        "qkv_values": seq_len * 3 * header["hidden_dim"],
        "qkv_bytes": seq_len * 3 * header["hidden_dim"] * np.dtype(np.float32).itemsize,
        "score_values": seq_len * seq_len * header["num_heads"],
        "score_bytes": seq_len * seq_len * header["num_heads"] * np.dtype(np.float32).itemsize,
        "mlp_values": seq_len * 4 * header["hidden_dim"],
        "mlp_bytes": seq_len * 4 * header["hidden_dim"] * np.dtype(np.float32).itemsize,
        "logit_values": seq_len * header["vocab_size"],
        "logit_bytes": seq_len * header["vocab_size"] * np.dtype(np.float32).itemsize,
    }
    values.update(
        {
            "embedding_grid_x": seq_len,
            "embedding_block_x": header["hidden_dim"],
            "norm_grid_x": seq_len,
            "norm_block_x": 32,
            "matmul_block_x": 1,
            "matmul_seq_grid_y": seq_len,
            "qkv_matmul_grid_x": 3 * header["hidden_dim"],
            "qkv_bias_grid_x": (values["qkv_values"] + 255) // 256,
            "rowwise_block_x": 256,
            "model_element_grid_x": (values["model_activation_values"] + 255) // 256,
            "mlp_element_grid_x": (values["mlp_values"] + 255) // 256,
            "attention_rows": seq_len * header["num_heads"],
            "attention_seq_block_x": seq_len,
            "softmax_block_x": 1,
            "lm_head_grid_x": header["vocab_size"],
        }
    )
    rows = np.array([values[name] for name in FIELD_NAMES], dtype=np.int64)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rows.tofile(OUT)
    FIELDS.write_text(
        "\n".join(f"{idx}: {name}={values[name]}" for idx, name in enumerate(FIELD_NAMES)) + "\n",
        encoding="utf-8",
    )
    print(
        "Tiny assembly inference metadata generated: "
        f"seq_len={values['seq_len']} vocab_size={values['vocab_size']} "
        f"logit_bytes={values['logit_bytes']}"
    )


if __name__ == "__main__":
    main()
