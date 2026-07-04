#!/usr/bin/env python3
"""Validate the generated tiny assembly inference metadata."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gen_tiny_infer_runtime import FIELD_NAMES, OUT, read_header


ROOT = Path("tests/model")


def main() -> None:
    got = np.fromfile(OUT, dtype=np.int64)
    if got.shape != (len(FIELD_NAMES),):
        raise SystemExit(f"{OUT} shape mismatch: {got.shape}")
    values = dict(zip(FIELD_NAMES, map(int, got)))
    header = read_header(ROOT / "tiny_model.bin")
    seq_len = values["seq_len"]
    if seq_len <= 0:
        raise SystemExit("seq_len must be positive")
    if seq_len > header["max_seq_len"]:
        raise SystemExit("seq_len exceeds model max_seq_len")
    expected = {
        "seq_len": seq_len,
        **header,
        "prompt_values": seq_len,
        "prompt_bytes": seq_len * 4,
        "model_activation_values": seq_len * header["hidden_dim"],
        "model_activation_bytes": seq_len * header["hidden_dim"] * 4,
        "qkv_values": seq_len * 3 * header["hidden_dim"],
        "qkv_bytes": seq_len * 3 * header["hidden_dim"] * 4,
        "score_values": seq_len * seq_len * header["num_heads"],
        "score_bytes": seq_len * seq_len * header["num_heads"] * 4,
        "mlp_values": seq_len * 4 * header["hidden_dim"],
        "mlp_bytes": seq_len * 4 * header["hidden_dim"] * 4,
        "logit_values": seq_len * header["vocab_size"],
        "logit_bytes": seq_len * header["vocab_size"] * 4,
    }
    expected.update(
        {
            "embedding_grid_x": expected["seq_len"],
            "embedding_block_x": header["hidden_dim"],
            "norm_grid_x": expected["seq_len"],
            "norm_block_x": 32,
            "matmul_block_x": 1,
            "matmul_seq_grid_y": expected["seq_len"],
            "qkv_matmul_grid_x": 3 * header["hidden_dim"],
            "qkv_bias_grid_x": (expected["qkv_values"] + 255) // 256,
            "rowwise_block_x": 256,
            "model_element_grid_x": (expected["model_activation_values"] + 255) // 256,
            "mlp_element_grid_x": (expected["mlp_values"] + 255) // 256,
            "attention_rows": expected["seq_len"] * header["num_heads"],
            "attention_seq_block_x": expected["seq_len"],
            "softmax_block_x": 1,
            "lm_head_grid_x": header["vocab_size"],
        }
    )
    for name in FIELD_NAMES:
        if values[name] != expected[name]:
            raise SystemExit(f"{name} mismatch: got={values[name]} expected={expected[name]}")
    print("tiny assembly inference metadata checks passed")


if __name__ == "__main__":
    main()
