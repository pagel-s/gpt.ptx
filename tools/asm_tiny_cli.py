#!/usr/bin/env python3
"""Thin local CLI for the assembly/PTX tiny runtime.

The model forward/training work and autoregressive generation are done by
NASM + PTX binaries. This helper prepares inputs, launches the executables,
and displays their outputs. It never selects the next generated token.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import struct
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "tests/model/tiny_model.bin"
PROMPT_PATH = ROOT / "tests/model/prompt.bin"
LOGITS_PATH = ROOT / "tests/model/out_logits.bin"
INFER_RUNTIME_PATH = ROOT / "tests/model/infer_runtime_i64.bin"
INFER_RUNTIME_FIELDS = [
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
INFER_BIN = ROOT / "build/infer"
NANOCHAT_VOCAB_SIZE = 32768
GPT2_VOCAB_SIZE = 50257
NANOCHAT_LOGITS_PATH = ROOT / "tests/benchmark_schedule/d24_lm_head_logits_f32.bin"
BENCHMARK_DIR = ROOT / "tests/benchmark_schedule"
NANOCHAT_MICROBATCH_PLAN_FIELDS = 12
NANOCHAT_TRAIN_ARTIFACTS = [
    "d24_microbatch_train_corpus_i32.bin",
    "d24_frontier_backward_parameter_grads_f32.bin",
    "d24_frontier_backward_x0_f32.bin",
    "d24_lm_head_weight_grad_sample_f32.bin",
    "d24_frontier_backward_all_value_stream_samples_f32.bin",
    "d24_frontier_backward_all_transition_scalars_f32.bin",
]
SKIP_CUDA_PREFLIGHT_ENV = "MINIMALGPT_SKIP_CUDA_PREFLIGHT"


def run(
    cmd: list[str],
    *,
    capture: bool = False,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.STDOUT if capture else None,
        env=env,
    )


def flush_print(message: str) -> None:
    print(message, flush=True)


def apply_reference_check_mode(env: dict[str, str], args: argparse.Namespace) -> None:
    if getattr(args, "skip_reference_checks", False):
        env["D24_SKIP_REFERENCE_CHECKS"] = "1"
    if getattr(args, "lean", False):
        # lean mode skips the runtime's verification-only probe writes; the
        # gradient images, CE losses, and AdamW-side means are still produced,
        # so training proceeds while the checker (which reads probes) is off
        env["D24_LEAN"] = "1"
        env["D24_SKIP_REFERENCE_CHECKS"] = "1"


def cuda_preflight_status() -> tuple[bool, str]:
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return (
            False,
            "nvidia-smi is not on PATH. Install/enable the NVIDIA driver tools, "
            f"or set {SKIP_CUDA_PREFLIGHT_ENV}=1 if libcuda is intentionally available without nvidia-smi.",
        )
    result = subprocess.run(
        [nvidia_smi],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode == 0:
        first_line = result.stdout.splitlines()[0] if result.stdout.splitlines() else "nvidia-smi OK"
        return True, first_line
    output = result.stdout.strip()
    if "GPU access blocked by the operating system" in output:
        return (
            False,
            "GPU access is blocked by the operating system. nvidia-smi output:\n"
            f"{output}",
        )
    return False, f"nvidia-smi failed with exit code {result.returncode}:\n{output}"


def require_cuda_preflight(stage: str) -> None:
    if os.environ.get(SKIP_CUDA_PREFLIGHT_ENV, "") not in {"", "0", "false", "False"}:
        return
    ok, message = cuda_preflight_status()
    if ok:
        return
    raise SystemExit(
        f"CUDA preflight failed before {stage}.\n"
        f"{message}\n"
        "The assembly/PTX runtime uses libcuda directly, so restore OS-level GPU "
        "access first, then rerun the command."
    )


def build_infer_if_needed(rebuild: bool) -> None:
    if rebuild or not INFER_BIN.exists() or not INFER_RUNTIME_PATH.exists():
        run(["bash", "build/build_infer.sh"])


def require_model() -> None:
    if MODEL_PATH.exists():
        return
    raise SystemExit(
        "tests/model/tiny_model.bin is missing. Generate the flat fixture first with:\n"
        "./.venv/bin/python tools/export_model.py"
    )


def text_to_tokens(text: str) -> list[int]:
    runtime = read_infer_runtime()
    raw = text.encode("utf-8", errors="replace")
    if not raw:
        raw = b" "
    return [byte % runtime["vocab_size"] for byte in raw]


def text_to_nanochat_tokens(text: str) -> list[int]:
    raw = text.encode("utf-8", errors="replace")
    if not raw:
        raw = b" "
    return [byte % NANOCHAT_VOCAB_SIZE for byte in raw]


def gpt2_tokenizer():
    try:
        import tiktoken
    except ImportError as exc:
        raise SystemExit(
            "GPT-2 tokenizer requested but tiktoken is not installed. "
            "Install it with: ./.venv/bin/python -m pip install tiktoken"
        ) from exc
    return tiktoken.get_encoding("gpt2")


def encode_nanochat_text(text: str, tokenizer: str) -> list[int]:
    if tokenizer == "byte":
        return text_to_nanochat_tokens(text)
    if tokenizer == "gpt2":
        encoded = gpt2_tokenizer().encode(text)
        return encoded or [220]
    raise SystemExit(f"unsupported tokenizer: {tokenizer}")


def decode_nanochat_tokens(tokens: list[int], tokenizer: str) -> str:
    if tokenizer == "gpt2":
        valid = [token for token in tokens if 0 <= token < GPT2_VOCAB_SIZE]
        if len(valid) != len(tokens):
            return "".join(nanochat_token_to_char(token) for token in tokens)
        return gpt2_tokenizer().decode(valid)
    return "".join(nanochat_token_to_char(token) for token in tokens)


def nanochat_profile_vocab_size(benchmark_prefix: str) -> int:
    fields = nanochat_schedule_fields(benchmark_prefix)
    return int(fields.get("vocab_size", NANOCHAT_VOCAB_SIZE))


def padded_nanochat_profile_vocab_size(benchmark_prefix: str) -> int:
    fields = nanochat_schedule_fields(benchmark_prefix)
    return int(fields.get("padded_vocab_size", NANOCHAT_VOCAB_SIZE))


def validate_nanochat_tokens_for_profile(
    tokens: list[int], benchmark_prefix: str, source: str
) -> None:
    vocab_size = nanochat_profile_vocab_size(benchmark_prefix)
    for token in tokens:
        if token < 0 or token >= vocab_size:
            raise SystemExit(
                f"{source} token {token} outside profile vocab "
                f"0..{vocab_size - 1}; use a GPT-2-vocab profile such as "
                "nanochat_4080_local_gpt2_ctx8 for --tokenizer gpt2"
            )


def valid_nanochat_logits(logits: list[float], benchmark_prefix: str) -> list[float]:
    return logits[: nanochat_profile_vocab_size(benchmark_prefix)]


def nanochat_train_token_capacity(benchmark_prefix: str) -> int:
    path = BENCHMARK_DIR / f"{benchmark_prefix}_microbatch_plan_i64.bin"
    if not path.exists():
        raise SystemExit(f"missing nanochat microbatch plan: {path}")
    payload = path.read_bytes()
    row_bytes = NANOCHAT_MICROBATCH_PLAN_FIELDS * 8
    if len(payload) == 0 or len(payload) % row_bytes != 0:
        raise SystemExit(
            f"{path} has {len(payload)} bytes; expected whole "
            f"{NANOCHAT_MICROBATCH_PLAN_FIELDS}-field i64 rows"
        )
    values = struct.unpack("<" + "q" * (len(payload) // 8), payload)
    capacity = 0
    for offset in range(0, len(values), NANOCHAT_MICROBATCH_PLAN_FIELDS):
        row = values[offset : offset + NANOCHAT_MICROBATCH_PLAN_FIELDS]
        split_id = int(row[0])
        if split_id != 0:
            continue
        local_offset = int(row[4])
        token_count = int(row[7])
        capacity = max(capacity, local_offset + token_count + 1)
    if capacity <= 0:
        raise SystemExit(f"{path} has no train split rows")
    return capacity


def load_nanochat_train_texts(args: argparse.Namespace) -> list[str]:
    if args.train_text_file:
        path = Path(args.train_text_file)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise SystemExit(f"--train-text-file does not exist: {path}")
        texts = [line.strip() for line in path.read_text().splitlines() if line.strip()]
        if not texts:
            raise SystemExit(f"--train-text-file has no non-empty lines: {path}")
        return texts
    if args.train_text is not None:
        return [args.train_text]
    return []


def resolve_workspace_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = ROOT / path
    return path


def write_nanochat_token_file(
    texts: list[str], output_path: Path, force: bool, tokenizer: str
) -> tuple[int, list[int]]:
    if output_path.exists() and not force:
        raise SystemExit(f"{output_path} exists; pass --force to overwrite")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    token_rows = [encode_nanochat_text(text, tokenizer) for text in texts]
    payload = "\n".join(" ".join(str(token) for token in row) for row in token_rows)
    if payload:
        payload += "\n"
    output_path.write_text(payload)
    return sum(len(row) for row in token_rows), [len(row) for row in token_rows]


def parse_nanochat_token_file_line(
    raw: str, path: Path, line_number: int, vocab_size: int
) -> list[int]:
    parts = [part for part in re.split(r"[,\s]+", raw.strip()) if part]
    if not parts:
        return []
    tokens = []
    for part in parts:
        try:
            token = int(part, 10)
        except ValueError as exc:
            raise SystemExit(
                f"{path}:{line_number}: token {part!r} is not an integer"
            ) from exc
        if token < 0 or token >= vocab_size:
            raise SystemExit(
                f"{path}:{line_number}: token {token} outside "
                f"0..{vocab_size - 1}"
            )
        tokens.append(token)
    return tokens


def load_nanochat_train_token_samples(args: argparse.Namespace) -> list[list[int]]:
    if not getattr(args, "train_token_file", ""):
        return []
    path = Path(args.train_token_file)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        raise SystemExit(f"--train-token-file does not exist: {path}")
    vocab_size = nanochat_profile_vocab_size(args.benchmark_prefix)
    samples = []
    for line_number, raw in enumerate(path.read_text().splitlines(), start=1):
        tokens = parse_nanochat_token_file_line(raw, path, line_number, vocab_size)
        if tokens:
            samples.append(tokens)
    if not samples:
        raise SystemExit(f"--train-token-file has no token rows: {path}")
    return samples


def nanochat_train_prompt_tokens(
    text: str, capacity: int, tokenizer: str
) -> tuple[list[int], bool]:
    tokens = encode_nanochat_text(text, tokenizer)
    if len(tokens) <= capacity:
        return tokens, False
    return tokens[:capacity], True


def bounded_nanochat_train_tokens(
    tokens: list[int], capacity: int
) -> tuple[list[int], bool]:
    if len(tokens) <= capacity:
        return tokens, False
    return tokens[:capacity], True


def nanochat_stream_train_tokens(
    samples: list[list[int]],
    capacity: int,
    step_number: int,
    stride: int,
    window_size: int,
) -> tuple[list[int], int, bool]:
    stream = [token for sample in samples for token in sample]
    if not stream:
        raise SystemExit("--train-token-file produced an empty token stream")
    if stride <= 0:
        raise SystemExit("--train-token-window-stride must be positive")
    if window_size <= 0:
        window_size = capacity
    window_size = min(window_size, capacity)
    offset = ((step_number - 1) * stride) % len(stream)
    end = min(offset + window_size, len(stream))
    tokens = stream[offset:end]
    return tokens, offset, end - offset < window_size


def flatten_nanochat_token_samples(samples: list[list[int]]) -> list[int]:
    return [token for sample in samples for token in sample]


def nanochat_stream_train_tokens_at_offset(
    samples: list[list[int]],
    capacity: int,
    offset: int,
    window_size: int,
) -> tuple[list[int], int, bool]:
    stream = flatten_nanochat_token_samples(samples)
    if not stream:
        raise SystemExit("--train-token-file produced an empty token stream")
    if window_size <= 0:
        window_size = capacity
    window_size = min(window_size, capacity)
    offset %= len(stream)
    tokens = []
    cursor = offset
    wrapped = False
    while len(tokens) < window_size:
        tokens.append(stream[cursor])
        cursor += 1
        if cursor >= len(stream):
            cursor = 0
            wrapped = True
    return tokens, offset, wrapped


def write_d24_dataloader_shard(benchmark_prefix: str, stream: list[int]) -> Path:
    path = BENCHMARK_DIR / f"{benchmark_prefix}_train_token_shard_i32.bin"
    path.write_bytes(struct.pack(f"<{len(stream)}i", *stream))
    return path


def write_d24_dataloader_shards(
    benchmark_prefix: str, stream: list[int], shard_count: int
) -> list[Path]:
    """Split the token stream into shard_count contiguous shard files; the
    runtime treats their concatenation as one cursor stream."""
    if shard_count <= 1:
        return [write_d24_dataloader_shard(benchmark_prefix, stream)]
    n = len(stream)
    bounds = [round(i * n / shard_count) for i in range(shard_count + 1)]
    paths: list[Path] = []
    for i in range(shard_count):
        piece = stream[bounds[i] : bounds[i + 1]]
        if not piece:
            raise SystemExit(f"empty shard {i}: stream too short for {shard_count} shards")
        path = BENCHMARK_DIR / f"{benchmark_prefix}_train_token_shard{i}_i32.bin"
        path.write_bytes(struct.pack(f"<{len(piece)}i", *piece))
        paths.append(path)
    return paths


def read_d24_dataloader_cursor(benchmark_prefix: str) -> int:
    path = BENCHMARK_DIR / f"{benchmark_prefix}_dataloader_cursor_i64.bin"
    data = path.read_bytes()
    if len(data) != 40 or data[:8] != b"D24DLCUR":
        raise SystemExit(f"invalid runtime dataloader cursor file: {path}")
    return struct.unpack("<q", data[8:16])[0]


def read_nanochat_train_state(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    state: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, value = raw.split("=", 1)
        state[key.strip()] = value.strip()
    return state


def write_nanochat_train_state(path: Path, values: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = "\n".join(f"{key}={value}" for key, value in sorted(values.items()))
    path.write_text(payload + "\n", encoding="utf-8")


def int_state_value(state: dict[str, str], key: str, default: int) -> int:
    raw = state.get(key)
    if raw is None or raw == "":
        return default
    try:
        return int(raw, 10)
    except ValueError as exc:
        raise SystemExit(f"state value {key}={raw!r} is not an integer") from exc


def nanochat_schedule_fields(benchmark_prefix: str) -> dict[str, int]:
    path = BENCHMARK_DIR / f"{benchmark_prefix}_schedule_fields.txt"
    if not path.exists():
        return {}
    values: dict[str, int] = {}
    for line in path.read_text().splitlines():
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_value = line.split("=", 1)
        try:
            values[key] = int(raw_value)
        except ValueError:
            continue
    return values


def read_i64_rows(path: Path, field_count: int) -> list[tuple[int, ...]]:
    if not path.exists():
        return []
    payload = path.read_bytes()
    row_bytes = field_count * 8
    if len(payload) == 0 or len(payload) % row_bytes != 0:
        raise SystemExit(
            f"{path} has {len(payload)} bytes; expected whole {field_count}-field i64 rows"
        )
    values = struct.unpack("<" + "q" * (len(payload) // 8), payload)
    return [
        tuple(values[offset : offset + field_count])
        for offset in range(0, len(values), field_count)
    ]


def latest_nanochat_step_suffix(
    benchmark_prefix: str,
    suffix_prefix: str = "step",
) -> tuple[str, int] | None:
    pattern = re.compile(
        re.escape(f"{benchmark_prefix}_frontier_parameter_source_{suffix_prefix}")
        + r"(\d+)_f32\.bin$"
    )
    latest: tuple[str, int] | None = None
    for path in BENCHMARK_DIR.glob(
        f"{benchmark_prefix}_frontier_parameter_source_{suffix_prefix}*_f32.bin"
    ):
        match = pattern.match(path.name)
        if match is None:
            continue
        step = int(match.group(1))
        if latest is None or step > latest[1]:
            latest = (f"{suffix_prefix}{step}", step)
    return latest


def nanochat_suffix_step_number(suffix: str) -> int | None:
    match = re.search(r"(\d+)$", suffix)
    if match is None:
        return None
    return int(match.group(1))


def token_to_char(token: int) -> str:
    runtime = read_infer_runtime()
    return chr(32 + (token % runtime["vocab_size"]))


def nanochat_token_to_char(token: int) -> str:
    value = token % 256
    if 32 <= value <= 126:
        return chr(value)
    return "."


def parse_tokens(value: str) -> list[int]:
    runtime = read_infer_runtime()
    tokens = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not tokens:
        raise argparse.ArgumentTypeError("expected at least one token")
    for token in tokens:
        if token < 0 or token >= runtime["vocab_size"]:
            raise argparse.ArgumentTypeError(f"token {token} outside 0..{runtime['vocab_size'] - 1}")
    return tokens


def parse_nanochat_tokens(value: str) -> list[int]:
    tokens = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not tokens:
        raise argparse.ArgumentTypeError("expected at least one token")
    for token in tokens:
        if token < 0 or token >= GPT2_VOCAB_SIZE:
            raise argparse.ArgumentTypeError(
                f"token {token} outside 0..{GPT2_VOCAB_SIZE - 1}"
            )
    return tokens


def read_infer_runtime() -> dict[str, int]:
    if not INFER_RUNTIME_PATH.exists():
        run(["./.venv/bin/python", "tools/gen_tiny_infer_runtime.py"])
    payload = INFER_RUNTIME_PATH.read_bytes()
    expected = len(INFER_RUNTIME_FIELDS) * 8
    if len(payload) != expected:
        raise SystemExit(f"{INFER_RUNTIME_PATH} has {len(payload)} bytes, expected {expected}")
    values = struct.unpack("<" + "q" * len(INFER_RUNTIME_FIELDS), payload)
    return dict(zip(INFER_RUNTIME_FIELDS, values))


def write_prompt(tokens: list[int]) -> list[int]:
    runtime = read_infer_runtime()
    seq_len = runtime["seq_len"]
    if len(tokens) >= seq_len:
        window = tokens[-seq_len:]
    else:
        window = [0] * (seq_len - len(tokens)) + tokens
    PROMPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROMPT_PATH.write_bytes(struct.pack("<" + "i" * seq_len, *window))
    return window


def read_last_logits() -> list[float]:
    runtime = read_infer_runtime()
    payload = LOGITS_PATH.read_bytes()
    expected = runtime["logit_bytes"]
    if len(payload) != expected:
        raise SystemExit(f"{LOGITS_PATH} has {len(payload)} bytes, expected {expected}")
    values = struct.unpack("<" + "f" * runtime["logit_values"], payload)
    start = (runtime["seq_len"] - 1) * runtime["vocab_size"]
    return list(values[start : start + runtime["vocab_size"]])


def read_nanochat_last_logits(benchmark_prefix: str) -> list[float]:
    payload = NANOCHAT_LOGITS_PATH.read_bytes()
    row_values = padded_nanochat_profile_vocab_size(benchmark_prefix)
    row_bytes = row_values * 4
    if len(payload) == 0 or len(payload) % row_bytes != 0:
        raise SystemExit(
            f"{NANOCHAT_LOGITS_PATH} has {len(payload)} bytes, expected whole "
            f"{row_values}-logit rows"
        )
    rows = len(payload) // row_bytes
    values = struct.unpack("<" + "f" * (rows * row_values), payload)
    start = (rows - 1) * row_values
    return list(values[start : start + row_values])


def two_token_window(tokens: list[int]) -> list[int]:
    if len(tokens) >= 2:
        return tokens[-2:]
    return [0] * (2 - len(tokens)) + tokens


def bounded_token_window(tokens: list[int], token_rows: int) -> list[int]:
    if token_rows < 1:
        raise SystemExit(f"invalid bounded token row count: {token_rows}")
    if len(tokens) >= token_rows:
        return tokens[-token_rows:]
    return [0] * (token_rows - len(tokens)) + tokens


def nanochat_bounded_prompt_rows(benchmark_prefix: str) -> int:
    path = BENCHMARK_DIR / f"{benchmark_prefix}_layer_forward_plan_i64.bin"
    if not path.exists():
        run(["./.venv/bin/python", "tools/gen_benchmark_schedule.py"], capture=True)
    rows = read_i64_rows(path, 131)
    if not rows:
        raise SystemExit(f"missing layer-forward rows for {benchmark_prefix}: {path}")
    token_rows = {int(row[28]) for row in rows}
    if len(token_rows) != 1:
        raise SystemExit(
            f"{benchmark_prefix} has mixed bounded prompt token rows: {sorted(token_rows)}"
        )
    return token_rows.pop()


def launch_asm_infer(tokens: list[int], *, rebuild: bool, verbose: bool) -> tuple[list[int], list[float]]:
    require_model()
    build_infer_if_needed(rebuild)
    window = write_prompt(tokens)
    result = run(["./build/infer"], capture=not verbose)
    if verbose and result.stdout:
        print(result.stdout, end="")
    return window, read_last_logits()


def top_k(logits: list[float], count: int) -> list[tuple[int, float]]:
    return sorted(enumerate(logits), key=lambda item: item[1], reverse=True)[:count]


def cmd_train(_: argparse.Namespace) -> None:
    require_cuda_preflight("tiny training")
    run(["bash", "build/build_test_tiny_transformer_training_loop_gpu.sh"])


def cmd_tiny_demo(args: argparse.Namespace) -> None:
    require_cuda_preflight("tiny demo")
    flush_print("== assembly/PTX tiny training ==")
    run(["bash", "build/build_test_tiny_transformer_training_loop_gpu.sh"])
    print("trained_checkpoint=tests/tiny_transformer_training_loop/checkpoint_final_gpu.bin")
    print("train_summary=tests/tiny_transformer_training_loop/nanochat_loop_summary.txt")
    print(
        "note=the trained checkpoint is evaluated by the assembly/PTX checkpoint-eval gate; "
        "prompt inference below uses the separate flat tiny_model.bin fixture."
    )

    if not MODEL_PATH.exists():
        print("== generating flat tiny prompt model fixture ==")
        run(["./.venv/bin/python", "tools/export_model.py"])

    print("== assembly/PTX tiny prompt inference ==")
    tokens = args.tokens if args.tokens is not None else text_to_tokens(args.prompt)
    window, logits = launch_asm_infer(tokens, rebuild=args.rebuild_infer, verbose=args.verbose)
    print(f"prompt_window_tokens={window}")
    for token, logit in top_k(logits, args.top_k):
        print(f"token={token:02d} char={token_to_char(token)!r} logit={logit:.6f}")


def cmd_nanochat_smoke(args: argparse.Namespace) -> None:
    require_cuda_preflight(f"{args.benchmark_prefix} runtime smoke")
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix
    if args.frontier_source_suffix:
        env["D24_FRONTIER_SOURCE_SUFFIX"] = args.frontier_source_suffix
    run(["bash", "build/build_test_d24_runtime_plan_skeleton.sh"], env=env)


def report_nanochat_train_artifacts(benchmark_prefix: str) -> None:
    prefixed = [
        f"{benchmark_prefix}_microbatch_plan_i64.bin",
        f"{benchmark_prefix}_layer_forward_plan_i64.bin",
        f"{benchmark_prefix}_optimizer_schedule_f32.bin",
    ]
    for name in prefixed + NANOCHAT_TRAIN_ARTIFACTS:
        path = BENCHMARK_DIR / name
        if not path.exists():
            raise SystemExit(f"missing expected nanochat training artifact: {path}")
        print(f"artifact={path.relative_to(ROOT)} bytes={path.stat().st_size}")


def cmd_nanochat_train_smoke(args: argparse.Namespace) -> None:
    require_cuda_preflight(f"{args.benchmark_prefix} train smoke")
    flush_print(f"== nanochat-style local assembly/PTX train smoke: {args.benchmark_prefix} ==")
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix
    if args.frontier_source_suffix:
        env["D24_FRONTIER_SOURCE_SUFFIX"] = args.frontier_source_suffix
    run(["bash", "build/build_test_d24_runtime_plan_skeleton.sh"], env=env)
    report_nanochat_train_artifacts(args.benchmark_prefix)
    print(
        "note=training smoke covers example corpus materialization plus bounded "
        "assembly/PTX forward/backward gradient production. Full optimizer stepping "
        "for the 4080-local profile is still next."
    )


def cmd_nanochat_reduce_smoke(args: argparse.Namespace) -> None:
    require_cuda_preflight(f"{args.benchmark_prefix} gradient reduction smoke")
    flush_print(f"== nanochat-style local assembly/PTX gradient-reduction smoke: {args.benchmark_prefix} ==")
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix
    run(["bash", "build/build_test_d24_gradient_reduction.sh"], env=env)
    reduced = BENCHMARK_DIR / "d24_frontier_reduced_parameter_grads_f32.bin"
    if not reduced.exists():
        raise SystemExit(f"missing reduced gradient artifact: {reduced}")
    print(f"artifact={reduced.relative_to(ROOT)} bytes={reduced.stat().st_size}")
    print(
        "note=reduction smoke consumes the bounded backward gradient image and "
        "the profile-specific contribution manifest, then writes the reduced "
        "parameter-gradient image used by optimizer dispatch."
    )


def cmd_nanochat_adamw_smoke(args: argparse.Namespace) -> None:
    require_cuda_preflight(f"{args.benchmark_prefix} AdamW optimizer smoke")
    flush_print(f"== nanochat-style local assembly/PTX AdamW optimizer smoke: {args.benchmark_prefix} ==")
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix
    if args.reuse_runtime:
        env["D24_REUSE_D24_RUNTIME"] = "1"
    run(["bash", "build/build_test_d24_adamw_optimizer.sh"], env=env)
    for name in (
        "d24_adamw_param_gpu_f32.bin",
        "d24_adamw_first_gpu_f32.bin",
        "d24_adamw_second_gpu_f32.bin",
        "d24_adamw_optimizer_checkpoint_f32.bin",
    ):
        path = BENCHMARK_DIR / name
        if not path.exists():
            raise SystemExit(f"missing AdamW artifact: {path}")
        print(f"artifact={path.relative_to(ROOT)} bytes={path.stat().st_size}")
    print(
        "note=AdamW smoke covers local profile AdamW rows: WTE, lm_head, "
        "value embeddings, residual/x0 lambdas, and scalar AdamW groups. "
        "Run nanochat-muon-smoke for the matrix Muon rows."
    )


def cmd_nanochat_muon_smoke(args: argparse.Namespace) -> None:
    require_cuda_preflight(f"{args.benchmark_prefix} Muon optimizer smoke")
    flush_print(f"== nanochat-style local assembly/PTX Muon optimizer smoke: {args.benchmark_prefix} ==")
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix
    if args.frontier_source_suffix:
        env["D24_FRONTIER_SOURCE_SUFFIX"] = args.frontier_source_suffix
    if args.reuse_gradients:
        env["D24_REUSE_D24_GRADIENTS"] = "1"
    run(["bash", "build/build_test_d24_muon_gate_optimizer.sh"], env=env)
    for name in (
        "d24_muon_gate_param_gpu_f32.bin",
        "d24_muon_gate_momentum_gpu_f32.bin",
        "d24_muon_gate_second_gpu_f32.bin",
        "d24_muon_large_param_gpu_f32.bin",
        "d24_muon_gate_optimizer_checkpoint_f32.bin",
    ):
        path = BENCHMARK_DIR / name
        if not path.exists():
            raise SystemExit(f"missing Muon artifact: {path}")
        print(f"artifact={path.relative_to(ROOT)} bytes={path.stat().st_size}")
    print(
        "note=Muon smoke covers nanochat matrix optimizer rows for gate, "
        "square, wide, and tall matrix shapes."
    )


def cmd_nanochat_train_step(args: argparse.Namespace) -> None:
    require_cuda_preflight(f"{args.benchmark_prefix} optimizer-step smoke")
    flush_print(f"== nanochat-style local assembly/PTX optimizer-step smoke: {args.benchmark_prefix} ==")
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix

    flush_print("stage=runtime_forward_backward")
    run(["bash", "build/build_test_d24_runtime_plan_skeleton.sh"], env=env)

    flush_print("stage=gradient_reduction")
    run(["bash", "build/build_test_d24_gradient_reduction.sh"], env=env)

    flush_print("stage=adamw_optimizer")
    adamw_env = env.copy()
    adamw_env["D24_REUSE_D24_RUNTIME"] = "1"
    run(["bash", "build/build_test_d24_adamw_optimizer.sh"], env=adamw_env)

    flush_print("stage=muon_optimizer")
    muon_env = env.copy()
    muon_env["D24_REUSE_D24_GRADIENTS"] = "1"
    run(["bash", "build/build_test_d24_muon_gate_optimizer.sh"], env=muon_env)

    print(
        "nanochat optimizer-step smoke passed: example corpus materialization, "
        "assembly/PTX forward/backward, gradient reduction, AdamW rows, and Muon "
        "matrix rows all completed for the selected reduced nanochat profile."
    )


def apply_nanochat_step(
    *,
    benchmark_prefix: str,
    input_suffix: str,
    output_suffix: str,
    carry_adamw: bool = False,
    step: int = 1,
) -> None:
    if output_suffix == input_suffix:
        raise SystemExit(
            f"refusing to overwrite active frontier source suffix {input_suffix!r}"
        )
    step_args = [
        "--benchmark-prefix",
        benchmark_prefix,
        "--suffix",
        output_suffix,
        "--input-suffix",
        input_suffix,
    ] + (["--carry-adamw"] if carry_adamw else [])
    # The promoted frontier source/stream, carried seeds, and the committed
    # training-state record are created by the assembly promotion runtime;
    # Python only writes the path manifest and verifies the outputs.
    run(
        ["./.venv/bin/python", "tools/gen_d24_frontier_promotion_manifest.py"]
        + step_args
        + ["--step", str(step)]
    )
    run(["bash", "build/build_d24_frontier_promotion.sh"])
    run(["./build/test_d24_frontier_promotion"])
    run(
        ["./.venv/bin/python", "tools/check_nanochat_frontier_step.py"]
        + step_args
    )
    run(
        [
            "./.venv/bin/python",
            "tools/check_nanochat_train_state.py",
            "--benchmark-prefix",
            benchmark_prefix,
            "--step",
            str(step),
            "--suffix",
            output_suffix,
        ]
    )


def cmd_nanochat_apply_step(args: argparse.Namespace) -> None:
    flush_print(f"== nanochat-style local frontier post-step apply: {args.benchmark_prefix} ==")
    apply_nanochat_step(
        benchmark_prefix=args.benchmark_prefix,
        input_suffix=args.input_suffix,
        output_suffix=args.suffix,
        carry_adamw=args.carry_adamw,
        step=args.step,
    )
    for name in (
        f"{args.benchmark_prefix}_frontier_parameter_source_{args.suffix}_f32.bin",
        f"{args.benchmark_prefix}_frontier_parameter_stream_{args.suffix}_i64.bin",
        f"{args.benchmark_prefix}_frontier_parameter_source_{args.suffix}_report.txt",
    ):
        path = BENCHMARK_DIR / name
        if not path.exists():
            raise SystemExit(f"missing post-step frontier artifact: {path}")
        print(f"artifact={path.relative_to(ROOT)} bytes={path.stat().st_size}")
    print(
        "note=this prepares a non-deduplicated next frontier source for the "
        "matrix/gate rows updated by Muon, plus bounded AdamW-owned runtime "
        "seed files when --carry-adamw is set. The bounded runtime, inference, "
        "and prompt commands can consume it with --frontier-source-suffix."
    )


def cmd_nanochat_native_train(args: argparse.Namespace) -> None:
    if args.steps < 1:
        raise SystemExit("--steps must be >= 1")
    if not re.fullmatch(r"[A-Za-z0-9_]+", args.benchmark_prefix):
        raise SystemExit("--benchmark-prefix must be a profile name (letters, digits, underscores)")
    if not any(os.environ.get(name, "").strip() for name in
               ("D24_DATALOADER_SHARD", "D24_DATALOADER_SHARDS")):
        raise SystemExit(
            "native training requires explicit D24_DATALOADER_SHARD(S) with real int32 token data; "
            "for an already prepared model use bash build/run_native_train.sh PROFILE TOKEN_SHARD..."
        )
    output = (
        resolve_workspace_path(args.output)
        if args.output
        else ROOT / "build" / f"native_train_{args.benchmark_prefix}"
    )
    # The build prepares immutable model/schedule inputs once. Replace this
    # wrapper with the native process: Python never regains per-step control.
    run([
        "bash", "build/build_native_train.sh", args.benchmark_prefix,
        str(args.steps), str(output),
    ])
    os.chdir(ROOT)
    os.execvp("flock", [
        "flock", "--no-fork", "tests/benchmark_schedule/.native_runtime.lock", str(output),
    ])


def cmd_nanochat_staged_check(args: argparse.Namespace) -> None:
    if args.steps < 1:
        raise SystemExit("--steps must be >= 1")
    if args.start_step < 1:
        raise SystemExit("--start-step must be >= 1")
    if args.continue_latest and args.input_suffix:
        raise SystemExit("--continue-latest cannot be combined with --input-suffix")
    if args.dataloader_state_file and not args.train_token_file:
        raise SystemExit("--dataloader-state-file requires --train-token-file")
    if args.dataloader_state_file and args.train_token_window_stride <= 0:
        raise SystemExit(
            "--dataloader-state-file requires a positive --train-token-window-stride"
        )
    require_cuda_preflight(f"{args.benchmark_prefix} bounded train loop")
    flush_print(
        "== nanochat-style local assembly/PTX bounded train loop: "
        f"{args.benchmark_prefix} =="
    )
    print(
        "note=each step carries Muon-updated matrix/gate frontier rows into the "
        "next runtime source. With --adamw-check it also carries bounded "
        "AdamW-owned runtime seed files, and chained steps consume the previous "
        "AdamW checkpoint for parameter/first/second state using the matching "
        "AdamW schedule step. Per-layer bounded value-stream seeds are carried "
        "from the matching AdamW value-embedding rows; full vocab lookup remains "
        "outside the current bounded runtime ABI."
    )
    if args.skip_reference_checks:
        print(
            "reference_checks=skipped; Python still prepares manifests/text, "
            "but post-run Python numerical checkers are disabled."
        )

    train_texts = load_nanochat_train_texts(args)
    train_token_samples = load_nanochat_train_token_samples(args)
    if args.train_token_window_stride and not train_token_samples:
        raise SystemExit("--train-token-window-stride requires --train-token-file")
    if args.train_token_window_size and not args.train_token_window_stride:
        raise SystemExit("--train-token-window-size requires --train-token-window-stride")
    if args.train_token_window_size < 0:
        raise SystemExit("--train-token-window-size must be non-negative")
    train_token_capacity = (
        nanochat_train_token_capacity(args.benchmark_prefix)
        if train_texts or train_token_samples
        else 0
    )
    dataloader_state_path = (
        resolve_workspace_path(args.dataloader_state_file)
        if args.dataloader_state_file
        else None
    )
    dataloader_state = (
        {}
        if dataloader_state_path is None or args.reset_dataloader_state
        else read_nanochat_train_state(dataloader_state_path)
    )
    start_step = args.start_step
    output_prefix = args.output_prefix
    current_suffix = args.input_suffix
    if dataloader_state and not args.continue_latest and not current_suffix:
        state_suffix = dataloader_state.get("frontier_suffix", "")
        if state_suffix:
            state_source = (
                BENCHMARK_DIR
                / f"{args.benchmark_prefix}_frontier_parameter_source_{state_suffix}_f32.bin"
            )
            if not state_source.exists():
                raise SystemExit(
                    f"dataloader state points at missing frontier source: {state_source}"
                )
            current_suffix = state_suffix
        state_output_prefix = dataloader_state.get("output_prefix", "")
        if state_output_prefix and output_prefix == "step":
            output_prefix = state_output_prefix
        start_step = int_state_value(dataloader_state, "next_step", start_step)
        flush_print(
            f"dataloader_state_resume={dataloader_state_path} "
            f"input_suffix={current_suffix or '<base>'} start_step={start_step} "
            f"output_prefix={output_prefix}"
        )
    if args.continue_latest:
        latest = latest_nanochat_step_suffix(
            args.benchmark_prefix,
            output_prefix,
        )
        if latest is None:
            current_suffix = ""
            start_step = 1
        else:
            current_suffix, latest_step = latest
            start_step = latest_step + 1
        flush_print(
            f"continue_latest=1 input_suffix={current_suffix or '<base>'} "
            f"start_step={start_step}"
        )
    dataloader_offset = int_state_value(dataloader_state, "token_offset", 0)
    dataloader_stream_len = (
        len(flatten_nanochat_token_samples(train_token_samples))
        if dataloader_state_path is not None
        else 0
    )
    # With a windowed token stream, the runtime owns dataloading: the CLI
    # writes the token shard and initial cursor once, and the assembly runtime
    # materializes each step's window and commits the advanced cursor.
    dataloader_shard_path = None
    dataloader_window = 0
    if train_token_samples and args.train_token_window_stride:
        stream = flatten_nanochat_token_samples(train_token_samples)
        if not stream:
            raise SystemExit("--train-token-file produced an empty token stream")
        validate_nanochat_tokens_for_profile(
            stream, args.benchmark_prefix, "--train-token-file"
        )
        dataloader_window = args.train_token_window_size or train_token_capacity
        dataloader_window = min(dataloader_window, train_token_capacity)
        dataloader_shard_paths = write_d24_dataloader_shards(
            args.benchmark_prefix, stream, args.train_token_shard_count
        )
        dataloader_shard_path = ",".join(str(p) for p in dataloader_shard_paths)
        dataloader_stream_len = len(stream)
        if dataloader_state_path is None:
            dataloader_offset = (
                (start_step - 1) * args.train_token_window_stride
            ) % len(stream)
    for step_index in range(args.steps):
        output_suffix = f"{output_prefix}{start_step + step_index}"
        flush_print(
            f"loop_step={step_index + 1}/{args.steps} "
            f"input_suffix={current_suffix or '<base>'} output_suffix={output_suffix}"
        )
        env = os.environ.copy()
        env["BENCHMARK_PREFIX"] = args.benchmark_prefix
        apply_reference_check_mode(env, args)
        if current_suffix:
            env["D24_FRONTIER_SOURCE_SUFFIX"] = current_suffix
        if train_texts:
            train_text_index = step_index % len(train_texts)
            train_tokens, truncated = nanochat_train_prompt_tokens(
                train_texts[train_text_index],
                train_token_capacity,
                args.tokenizer,
            )
            validate_nanochat_tokens_for_profile(
                train_tokens, args.benchmark_prefix, "--train-text"
            )
            env["D24_MICROBATCH_PROMPT_TOKENS"] = ",".join(
                str(token) for token in train_tokens
            )
            flush_print(
                f"train_text_index={train_text_index} "
                f"train_text_tokens={len(train_tokens)} "
                f"train_text_capacity={train_token_capacity} "
                f"truncated={int(truncated)}"
            )
        elif train_token_samples:
            if args.train_token_window_stride:
                env["D24_DATALOADER_SHARDS"] = str(dataloader_shard_path)
                env["D24_DATALOADER_WINDOW"] = str(dataloader_window)
                env["D24_DATALOADER_STRIDE"] = str(args.train_token_window_stride)
                env["D24_DATALOADER_INIT_CURSOR"] = str(dataloader_offset)
                env["D24_DATALOADER_RESET"] = "1" if step_index == 0 else "0"
                flush_print(
                    f"train_token_shard={dataloader_shard_path} "
                    f"train_token_window={dataloader_window} "
                    f"train_token_stride={args.train_token_window_stride} "
                    f"init_cursor={dataloader_offset}"
                )
            else:
                train_token_index = step_index % len(train_token_samples)
                train_tokens, truncated = bounded_nanochat_train_tokens(
                    train_token_samples[train_token_index],
                    train_token_capacity,
                )
                validate_nanochat_tokens_for_profile(
                    train_tokens, args.benchmark_prefix, "--train-token-file"
                )
                env["D24_MICROBATCH_PROMPT_TOKENS"] = ",".join(
                    str(token) for token in train_tokens
                )
                flush_print(
                    f"train_token_index={train_token_index} "
                    f"train_token_count={len(train_tokens)} "
                    f"train_token_capacity={train_token_capacity} "
                    f"truncated={int(truncated)}"
                )

        flush_print("stage=runtime_forward_backward")
        runtime_bin = ROOT / "build" / (
            f"test_d24_runtime_plan_skeleton_{args.benchmark_prefix}_seed0"
        )
        if step_index > 0 or runtime_bin.exists():
            # a previous build already produced the prefix's runtime binary and
            # schedule manifests; steps only change runtime-manifest state
            env["D24_RUNTIME_PLAN_REUSE_BUILD"] = "1"
        run(["bash", "build/build_test_d24_runtime_plan_skeleton.sh"], env=env)
        if dataloader_shard_path is not None:
            dataloader_offset = read_d24_dataloader_cursor(args.benchmark_prefix)
            flush_print(f"runtime_dataloader_cursor_next={dataloader_offset}")
        for label, name in (
            ("train", "d24_train_ce_loss.bin"),
            ("val", "d24_val_ce_loss.bin"),
        ):
            ce_loss_path = BENCHMARK_DIR / name
            if ce_loss_path.exists():
                blob = ce_loss_path.read_bytes()
                if len(blob) == 32 and blob[:8] == b"D24CELOS":
                    loss = struct.unpack("<f", blob[24:28])[0]
                    rows = struct.unpack("<q", blob[16:24])[0]
                    flush_print(f"runtime_{label}_ce_loss={loss:.6f} rows={rows}")

        flush_print("stage=gradient_reduction")
        reduce_env = os.environ.copy()
        reduce_env["BENCHMARK_PREFIX"] = args.benchmark_prefix
        apply_reference_check_mode(reduce_env, args)
        run(["bash", "build/build_test_d24_gradient_reduction.sh"], env=reduce_env)

        if args.adamw_check:
            flush_print("stage=adamw_optimizer_check")
            adamw_env = os.environ.copy()
            adamw_env["BENCHMARK_PREFIX"] = args.benchmark_prefix
            adamw_env["D24_REUSE_D24_RUNTIME"] = "1"
            adamw_env["D24_ADAMW_STEP"] = str(start_step + step_index)
            if current_suffix:
                adamw_checkpoint = BENCHMARK_DIR / "d24_adamw_optimizer_checkpoint_f32.bin"
                if not adamw_checkpoint.exists():
                    raise SystemExit(
                        "cannot carry AdamW state for a chained frontier step; "
                        f"missing {adamw_checkpoint}"
                    )
                adamw_env["D24_ADAMW_CARRY_STATE"] = "1"
            apply_reference_check_mode(adamw_env, args)
            run(["bash", "build/build_test_d24_adamw_optimizer.sh"], env=adamw_env)

        flush_print("stage=muon_optimizer")
        muon_env = os.environ.copy()
        muon_env["BENCHMARK_PREFIX"] = args.benchmark_prefix
        muon_env["D24_REUSE_D24_GRADIENTS"] = "1"
        apply_reference_check_mode(muon_env, args)
        if current_suffix:
            muon_env["D24_FRONTIER_SOURCE_SUFFIX"] = current_suffix
        run(["bash", "build/build_test_d24_muon_gate_optimizer.sh"], env=muon_env)

        flush_print("stage=apply_frontier_source")
        apply_nanochat_step(
            benchmark_prefix=args.benchmark_prefix,
            input_suffix=current_suffix,
            output_suffix=output_suffix,
            carry_adamw=args.adamw_check,
            step=start_step + step_index,
        )
        current_suffix = output_suffix
        if dataloader_state_path is not None:
            write_nanochat_train_state(
                dataloader_state_path,
                {
                    "benchmark_prefix": args.benchmark_prefix,
                    "frontier_suffix": current_suffix,
                    "next_step": str(start_step + step_index + 1),
                    "output_prefix": output_prefix,
                    "token_offset": str(dataloader_offset),
                    "token_stream_length": str(dataloader_stream_len),
                    "train_token_file": str(resolve_workspace_path(args.train_token_file)),
                    "train_token_window_size": str(args.train_token_window_size),
                    "train_token_window_stride": str(args.train_token_window_stride),
                },
            )
            flush_print(
                f"dataloader_state_saved={dataloader_state_path} "
                f"next_token_offset={dataloader_offset}"
            )

    print(f"final_frontier_source_suffix={current_suffix}")
    print(
        "use this suffix with nanochat-infer or nanochat-prompt, e.g. "
        f"--frontier-source-suffix {current_suffix}"
    )
    if not args.skip_infer:
        flush_print("stage=post_loop_infer")
        tokens = (
            args.tokens
            if args.tokens is not None
            else encode_nanochat_text(args.prompt, args.tokenizer)
        )
        window, logits = launch_nanochat_infer(
            tokens,
            benchmark_prefix=args.benchmark_prefix,
            frontier_source_suffix=current_suffix,
            verbose=args.verbose,
            skip_reference_checks=args.skip_reference_checks,
        )
        print(f"bounded_prompt_tokens={window}")
        logits = valid_nanochat_logits(logits, args.benchmark_prefix)
        for token, logit in top_k(logits, args.top_k):
            piece = decode_nanochat_tokens([token], args.tokenizer)
            print(
                f"token={token:05d} text={piece!r} "
                f"logit={logit:.6f}"
            )


def cmd_nanochat_optimizer_preflight(args: argparse.Namespace) -> None:
    flush_print(f"== nanochat-style local optimizer preflight: {args.benchmark_prefix} ==")
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix
    env["D24_ADAMW_MANIFEST_ONLY"] = "1"
    run(["./.venv/bin/python", "tools/check_d24_adamw_optimizer.py"], env=env)
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix
    env["D24_MUON_MANIFEST_ONLY"] = "1"
    run(["./.venv/bin/python", "tools/check_d24_muon_gate_optimizer.py"], env=env)
    print(
        "note=preflight validates local AdamW and Muon manifests. "
        "Run nanochat-adamw-smoke for the executable AdamW boundary; "
        "run nanochat-muon-smoke for the executable Muon matrix boundary."
    )


def cmd_nanochat_local_status(args: argparse.Namespace) -> None:
    fields = nanochat_schedule_fields(args.benchmark_prefix)
    profile_vocab_size = int(fields.get("vocab_size", NANOCHAT_VOCAB_SIZE))
    profile_tokenizer = "gpt2" if profile_vocab_size > NANOCHAT_VOCAB_SIZE else "byte"
    effective_tokenizer = "gpt2" if profile_tokenizer == "gpt2" else args.tokenizer
    microbatch_rows = read_i64_rows(
        BENCHMARK_DIR / f"{args.benchmark_prefix}_microbatch_plan_i64.bin",
        NANOCHAT_MICROBATCH_PLAN_FIELDS,
    )
    layer_forward_rows = read_i64_rows(
        BENCHMARK_DIR / f"{args.benchmark_prefix}_layer_forward_plan_i64.bin",
        131,
    )
    train_capacity = (
        nanochat_train_token_capacity(args.benchmark_prefix) if microbatch_rows else 0
    )
    bounded_prompt_rows = (
        int(layer_forward_rows[0][28]) if layer_forward_rows else 0
    )
    latest_candidates = [
        value
        for value in (
            latest_nanochat_step_suffix(args.benchmark_prefix, "step"),
            latest_nanochat_step_suffix(args.benchmark_prefix, "localreg"),
        )
        if value is not None
    ]
    latest = max(
        latest_candidates,
        key=lambda value: (value[1], value[0].startswith("localreg")),
        default=None,
    )
    active_suffix = args.frontier_source_suffix
    if not active_suffix and latest is not None:
        active_suffix = latest[0]
    dataloader_state_path = (
        resolve_workspace_path(args.dataloader_state_file)
        if args.dataloader_state_file
        else BENCHMARK_DIR / f"{args.benchmark_prefix}_train_state.txt"
    )
    dataloader_state_arg = (
        args.dataloader_state_file
        if args.dataloader_state_file
        else str(dataloader_state_path.relative_to(ROOT))
    )
    dataloader_state = read_nanochat_train_state(dataloader_state_path)
    if (
        not args.frontier_source_suffix
        and dataloader_state.get("frontier_suffix", "")
    ):
        active_suffix = dataloader_state["frontier_suffix"]

    print(f"benchmark_prefix={args.benchmark_prefix}")
    for key in (
        "depth",
        "model_dim",
        "seq_len",
        "device_batch_size",
        "total_batch_size",
        "scaling_parameter_count",
    ):
        if key in fields:
            print(f"{key}={fields[key]}")
    print(f"tokenizer_profile={profile_tokenizer}")
    if effective_tokenizer != args.tokenizer:
        print(f"status_tokenizer_override={effective_tokenizer}")
    print(f"microbatch_rows={len(microbatch_rows)}")
    print(f"train_text_capacity_tokens={train_capacity}")
    print(f"bounded_prompt_rows={bounded_prompt_rows}")
    print(
        "prompt_scope="
        "bounded_frontier_last_two_tokens"
        if bounded_prompt_rows == 2
        else f"prompt_scope=bounded_frontier_{bounded_prompt_rows}_rows"
    )
    if args.benchmark_prefix.endswith("_ctx32"):
        print("full_context_command_suffix=--tokenizer gpt2 --context-mode full")
    if latest is None:
        print("latest_frontier_suffix=<none>")
        next_step = 1
    else:
        print(f"latest_frontier_suffix={latest[0]}")
        next_step = latest[1] + 1
    if dataloader_state.get("frontier_suffix", "") == active_suffix:
        next_step = int_state_value(dataloader_state, "next_step", next_step)
    else:
        active_step = nanochat_suffix_step_number(active_suffix)
        if active_step is not None:
            next_step = active_step + 1
    if active_suffix:
        print(f"active_frontier_suffix={active_suffix}")
    if dataloader_state:
        print(f"dataloader_state_file={dataloader_state_arg}")
        for key in (
            "frontier_suffix",
            "next_step",
            "token_offset",
            "token_stream_length",
            "train_token_window_size",
            "train_token_window_stride",
        ):
            if key in dataloader_state:
                print(f"dataloader_state_{key}={dataloader_state[key]}")
    dataloader_state_output_prefix_arg = (
        f" --output-prefix {dataloader_state['output_prefix']}"
        if "output_prefix" in dataloader_state
        else ""
    )
    if args.train_token_file:
        token_samples = load_nanochat_train_token_samples(args)
        token_counts = [len(tokens) for tokens in token_samples]
        token_stream_count = sum(token_counts)
        print(f"train_token_file={args.train_token_file}")
        print(f"train_token_samples={len(token_samples)}")
        print(f"train_token_stream_tokens={token_stream_count}")
        print(f"train_token_counts={','.join(str(value) for value in token_counts)}")
        if args.train_token_window_stride:
            window_size = args.train_token_window_size or train_capacity
            print(f"train_token_window_stride={args.train_token_window_stride}")
            print(f"train_token_window_size={window_size}")
    elif args.train_text_file:
        texts = load_nanochat_train_texts(args)
        token_counts = [len(encode_nanochat_text(text, effective_tokenizer)) for text in texts]
        print(f"train_text_file={args.train_text_file}")
        print(f"train_text_tokenizer={effective_tokenizer}")
        print(f"train_text_samples={len(texts)}")
        print(f"train_text_token_counts={','.join(str(value) for value in token_counts)}")

    input_suffix_args = (
        f" --input-suffix {active_suffix}" if active_suffix else ""
    )
    continue_output_prefix_args = (
        " --output-prefix localreg"
        if latest is not None and latest[0].startswith("localreg")
        else ""
    )
    tokenizer_args = " --tokenizer gpt2" if effective_tokenizer == "gpt2" else ""
    stateful_train_data_args = ""
    if args.train_token_file:
        train_data_args = f" --train-token-file {args.train_token_file}"
        if args.train_token_window_stride:
            train_data_args += (
                f" --train-token-window-stride {args.train_token_window_stride}"
            )
            if args.train_token_window_size:
                train_data_args += (
                    f" --train-token-window-size {args.train_token_window_size}"
                )
            stateful_train_data_args = (
                train_data_args + f" --dataloader-state-file {dataloader_state_arg}"
            )
    elif args.train_text_file:
        train_data_args = f" --train-text-file {args.train_text_file}"
    else:
        train_data_args = " --train-text \"local nanochat sample\""
    train_data_args += tokenizer_args
    print("local_flow_gate=bash build/build_test_nanochat_local_gpt2_flow.sh")
    print(
        "native_train_build_command=bash build/build_native_train.sh "
        f"{args.benchmark_prefix} 2"
    )
    print(
        "kv_smoke_command=./.venv/bin/python tools/asm_tiny_cli.py "
        "nanochat-kv-smoke"
    )
    print(
        "staged_check_command=./.venv/bin/python tools/asm_tiny_cli.py "
        "nanochat-staged-check"
        f" --benchmark-prefix {args.benchmark_prefix}"
        f"{input_suffix_args} --start-step {next_step} --steps 1 --adamw-check"
        f"{train_data_args} --prompt ok"
    )
    print(
        "staged_continue_latest_command=./.venv/bin/python tools/asm_tiny_cli.py "
        "nanochat-staged-check"
        f" --benchmark-prefix {args.benchmark_prefix}"
        f"{continue_output_prefix_args} --continue-latest --steps 1 --adamw-check"
        f"{train_data_args} --prompt ok"
    )
    if args.train_token_file and args.train_token_window_stride:
        print(
            "staged_stateful_resume_command=./.venv/bin/python tools/asm_tiny_cli.py "
            "nanochat-staged-check"
            f" --benchmark-prefix {args.benchmark_prefix}"
            f"{dataloader_state_output_prefix_arg}"
            f" --steps 1 --adamw-check{stateful_train_data_args}"
            f"{tokenizer_args} --prompt ok"
        )
    print(
        "staged_skip_reference_checks_command=./.venv/bin/python tools/asm_tiny_cli.py "
        "nanochat-staged-check"
        f" --benchmark-prefix {args.benchmark_prefix}"
        f"{continue_output_prefix_args} --continue-latest --steps 1 --adamw-check "
        "--skip-reference-checks"
        f"{train_data_args} --prompt ok"
    )
    if active_suffix:
        print(
            "infer_command=./.venv/bin/python tools/asm_tiny_cli.py "
            f"nanochat-infer --benchmark-prefix {args.benchmark_prefix} "
            f"--prompt ok{tokenizer_args} --frontier-source-suffix {active_suffix}"
        )
        print(
            "skip_reference_checks_infer_command=./.venv/bin/python "
            "tools/asm_tiny_cli.py nanochat-infer "
            f"--benchmark-prefix {args.benchmark_prefix} --prompt ok{tokenizer_args} "
            f"--frontier-source-suffix {active_suffix} --skip-reference-checks"
        )
        print(
            "prompt_command=./.venv/bin/python tools/asm_tiny_cli.py "
            f"nanochat-prompt --benchmark-prefix {args.benchmark_prefix} "
            f"--max-new-tokens 1{tokenizer_args} --frontier-source-suffix {active_suffix}"
        )
        print(
            "generate_command=./.venv/bin/python tools/asm_tiny_cli.py "
            f"nanochat-generate --benchmark-prefix {args.benchmark_prefix} "
            f"--prompt ok --max-new-tokens 1{tokenizer_args} "
            f"--frontier-source-suffix {active_suffix}"
        )


def cmd_cuda_check(args: argparse.Namespace) -> None:
    ok, message = cuda_preflight_status()
    if not ok:
        raise SystemExit(
            "CUDA preflight failed.\n"
            f"{message}\n"
            "Fix OS/driver GPU visibility before running assembly/PTX CUDA commands."
        )
    print(f"cuda_preflight=ok detail={message}")
    if args.asm_canary:
        run(["bash", "build/build_test_cuda_bridge.sh"])
        print("asm_cuda_canary=ok")


def cmd_nanochat_local_demo(args: argparse.Namespace) -> None:
    require_cuda_preflight(f"{args.benchmark_prefix} local demo")
    flush_print(f"== nanochat-style local assembly/PTX runtime gate: {args.benchmark_prefix} ==")
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = args.benchmark_prefix
    apply_reference_check_mode(env, args)
    if args.frontier_source_suffix:
        env["D24_FRONTIER_SOURCE_SUFFIX"] = args.frontier_source_suffix
    run(["bash", "build/build_test_d24_runtime_plan_skeleton.sh"], env=env)
    print(f"schedule_prefix={args.benchmark_prefix}")
    print("example_train_corpus=tests/benchmark_schedule/d24_microbatch_train_corpus_i32.bin")
    print("microbatch_plan=tests/benchmark_schedule/" + args.benchmark_prefix + "_microbatch_plan_i64.bin")
    print("note=local 4080 path is nanochat-style and schedule-driven; full optimizer training loop is still being wired.")

    print("== bounded nanochat-style prompt inference over assembly/PTX frontier ==")
    tokens = (
        args.tokens
        if args.tokens is not None
        else encode_nanochat_text(args.prompt, args.tokenizer)
    )
    window, logits = launch_nanochat_infer(
        tokens,
        benchmark_prefix=args.benchmark_prefix,
        frontier_source_suffix=args.frontier_source_suffix,
        verbose=args.verbose,
        reuse_build=False,
        skip_reference_checks=args.skip_reference_checks,
    )
    print(f"bounded_prompt_tokens={window}")
    print("note=current frontier consumes the last two byte-tokens; full-context KV-cache prompting is still future work.")
    logits = valid_nanochat_logits(logits, args.benchmark_prefix)
    for token, logit in top_k(logits, args.top_k):
        piece = decode_nanochat_tokens([token], args.tokenizer)
        print(f"token={token:05d} text={piece!r} logit={logit:.6f}")


def launch_nanochat_infer(
    tokens: list[int],
    *,
    benchmark_prefix: str,
    verbose: bool,
    frontier_source_suffix: str = "",
    reuse_build: bool = False,
    skip_reference_checks: bool = False,
    context_mode: str = "bounded",
) -> tuple[list[int], list[float]]:
    require_cuda_preflight(f"{benchmark_prefix} bounded prompt inference")
    validate_nanochat_tokens_for_profile(tokens, benchmark_prefix, "prompt")
    bounded_rows = nanochat_bounded_prompt_rows(benchmark_prefix)
    if context_mode == "full" and len(tokens) > bounded_rows:
        raise SystemExit(
            f"--context-mode full requires the prompt to fit in {bounded_rows} "
            f"tokens for {benchmark_prefix}; got {len(tokens)} tokens"
        )
    window = bounded_token_window(tokens, bounded_rows)
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = benchmark_prefix
    env["D24_FRONTIER_SEED_FROM_MICROBATCH"] = "1"
    env["D24_MICROBATCH_PROMPT_TOKENS"] = ",".join(str(token) for token in window)
    if frontier_source_suffix:
        env["D24_FRONTIER_SOURCE_SUFFIX"] = frontier_source_suffix
    if reuse_build:
        env["D24_RUNTIME_PLAN_REUSE_BUILD"] = "1"
    if skip_reference_checks:
        env["D24_SKIP_REFERENCE_CHECKS"] = "1"
    run(["bash", "build/build_test_d24_runtime_plan_skeleton.sh"], env=env, capture=not verbose)
    return window, read_nanochat_last_logits(benchmark_prefix)


def cmd_nanochat_kv_smoke(args: argparse.Namespace) -> None:
    require_cuda_preflight("nanochat KV-cache smoke")
    flush_print("== standalone assembly/PTX KV-cache primitive check ==")
    run(["bash", "build/build_test_kv_cache_decode.sh"])

    flush_print("== nanochat frontier KV-cache sidecar check ==")
    if args.skip_reference_checks:
        print(
            "reference_checks=skipped; standalone KV primitive is checked, "
            "but D24 frontier KV sidecar equivalence is not checked."
        )
    tokens = (
        args.tokens
        if args.tokens is not None
        else encode_nanochat_text(args.prompt, args.tokenizer)
    )
    window, logits = launch_nanochat_infer(
        tokens,
        benchmark_prefix=args.benchmark_prefix,
        frontier_source_suffix=args.frontier_source_suffix,
        verbose=args.verbose,
        skip_reference_checks=args.skip_reference_checks,
        context_mode="full",
    )
    print(f"bounded_prompt_tokens={window}")
    print(
        "note=checked mode verifies frontier KV-cache K/V and final-token "
        "KV decode attention against the normal full-window attention output."
    )
    logits = valid_nanochat_logits(logits, args.benchmark_prefix)
    for token, logit in top_k(logits, args.top_k):
        piece = decode_nanochat_tokens([token], args.tokenizer)
        print(f"token={token:05d} text={piece!r} logit={logit:.6f}")


def cmd_nanochat_infer(args: argparse.Namespace) -> None:
    tokens = (
        args.tokens
        if args.tokens is not None
        else encode_nanochat_text(args.prompt, args.tokenizer)
    )
    window, logits = launch_nanochat_infer(
        tokens,
        benchmark_prefix=args.benchmark_prefix,
        frontier_source_suffix=args.frontier_source_suffix,
        verbose=args.verbose,
        skip_reference_checks=args.skip_reference_checks,
        context_mode=args.context_mode,
    )
    print(f"bounded_prompt_tokens={window}")
    if args.context_mode == "full":
        print("note=full prompt fit in the selected bounded assembly/PTX context window")
    else:
        print("note=uses the current bounded nanochat frontier window")
    logits = valid_nanochat_logits(logits, args.benchmark_prefix)
    for token, logit in top_k(logits, args.top_k):
        piece = decode_nanochat_tokens([token], args.tokenizer)
        print(f"token={token:05d} text={piece!r} logit={logit:.6f}")


def cmd_nanochat_prompt(args: argparse.Namespace) -> None:
    require_cuda_preflight("nanochat prompt loop")
    bounded_rows = nanochat_bounded_prompt_rows(args.benchmark_prefix)
    print(
        "Bounded nanochat assembly/PTX prompt loop. "
        f"Uses {args.context_mode} mode over {bounded_rows} tokenizer rows "
        f"for {args.benchmark_prefix}. "
        "/quit exits."
    )
    while True:
        try:
            text = input("nanochat> ")
        except EOFError:
            print()
            return
        if text.strip() in {"/q", "/quit", "quit", "exit"}:
            return
        tokens = encode_nanochat_text(text, args.tokenizer)
        _, generated = run_nanochat_generation(args, tokens)
        show_nanochat_generation_steps(args, generated)
        print("tokens=" + ",".join(str(token) for token in generated))
        print("text=" + decode_nanochat_tokens(generated, args.tokenizer))


def read_d24_generated_tokens(benchmark_prefix: str) -> list[int]:
    path = BENCHMARK_DIR / f"{benchmark_prefix}_generated_tokens_i64.bin"
    data = path.read_bytes()
    if len(data) < 16 or data[:8] != b"D24GENTK":
        raise SystemExit(f"invalid runtime generated token record: {path}")
    count = struct.unpack("<q", data[8:16])[0]
    if len(data) != 16 + count * 8:
        raise SystemExit(f"generated token record shape mismatch: {path}")
    return list(struct.unpack(f"<{count}q", data[16:]))


def launch_nanochat_generate(
    tokens: list[int],
    *,
    benchmark_prefix: str,
    frontier_source_suffix: str,
    max_new_tokens: int,
    verbose: bool,
    sample: bool = False,
    top_k: int = 1,
    temperature: float = 1.0,
    seed: int = 42,
    kv_decode: bool | None = None,
    bf16: bool = False,
    context_mode: str = "bounded",
    skip_reference_checks: bool = False,
) -> tuple[list[int], list[int]]:
    if max_new_tokens < 1:
        raise SystemExit("--max-new-tokens must be >= 1")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise SystemExit("--temperature must be finite and positive")
    if sample and not 1 <= top_k <= 64:
        raise SystemExit("--top-k must be 1..64 for runtime sampling")
    validate_nanochat_tokens_for_profile(tokens, benchmark_prefix, "prompt")
    bounded_rows = nanochat_bounded_prompt_rows(benchmark_prefix)
    decode_fits = bool(tokens) and len(tokens) + max_new_tokens <= bounded_rows
    if context_mode == "full" and not decode_fits:
        raise SystemExit(
            f"--context-mode full requires the prompt plus generated tokens to fit "
            f"in {bounded_rows} rows; got {len(tokens)} + {max_new_tokens}"
        )
    # Incremental decode keeps its fixed-capacity cache for the entire request.
    # Longer bounded requests use the runtime's sliding-window replay loop.
    # Both modes own the whole token loop and selection inside one executable.
    if kv_decode is None:
        kv_decode = decode_fits
    if kv_decode and not decode_fits:
        raise SystemExit(
            f"--kv-decode requires a non-empty prompt and prompt plus generated "
            f"tokens <= {bounded_rows}; got {len(tokens)} + {max_new_tokens}. "
            "Use --kv-cache for native sliding-window replay."
        )
    if bf16 and not kv_decode:
        raise SystemExit("--bf16 requires a request that fits incremental KV decode")
    window = bounded_token_window(tokens, bounded_rows)
    env = os.environ.copy()
    env["BENCHMARK_PREFIX"] = benchmark_prefix
    env["D24_FRONTIER_SEED_FROM_MICROBATCH"] = "1"
    env["D24_MICROBATCH_PROMPT_TOKENS"] = ",".join(str(token) for token in window)
    env["D24_GENERATION_MAX_NEW_TOKENS"] = str(max_new_tokens)
    env["D24_GENERATION_TOP_K"] = str(top_k if sample else 1)
    env["D24_GENERATION_SAMPLE"] = "1" if sample else "0"
    env["D24_GENERATION_TEMPERATURE"] = str(temperature)
    env["D24_GENERATION_SEED"] = str(seed)
    env["D24_GENERATION_KV_DECODE"] = "1" if kv_decode else "0"
    env["D24_GENERATION_PROMPT_LEN"] = str(min(len(tokens), bounded_rows))
    env["D24_GENERATION_BF16"] = "1" if bf16 else "0"
    # generation replays accumulate summary counters, so the single-pass
    # reference checks do not apply; the generation checker verifies instead
    env["D24_SKIP_REFERENCE_CHECKS"] = "1"
    if frontier_source_suffix:
        env["D24_FRONTIER_SOURCE_SUFFIX"] = frontier_source_suffix
    runtime_bin = ROOT / "build" / (
        f"test_d24_runtime_plan_skeleton_{benchmark_prefix}_seed1"
    )
    if runtime_bin.exists():
        env["D24_RUNTIME_PLAN_REUSE_BUILD"] = "1"
    run(["bash", "build/build_test_d24_runtime_plan_skeleton.sh"], env=env, capture=not verbose)
    if not skip_reference_checks:
        run(
            [
                "./.venv/bin/python",
                "tools/check_nanochat_generation.py",
                "--benchmark-prefix",
                benchmark_prefix,
                "--max-new-tokens",
                str(max_new_tokens),
                "--padded-vocab",
                str(padded_nanochat_profile_vocab_size(benchmark_prefix)),
            ]
        )
    return window, read_d24_generated_tokens(benchmark_prefix)


def run_nanochat_generation(
    args: argparse.Namespace, tokens: list[int]
) -> tuple[list[int], list[int]]:
    decode = {"auto": None, "decode": True, "replay": False}[args.generation_mode]
    return launch_nanochat_generate(
        tokens,
        benchmark_prefix=args.benchmark_prefix,
        frontier_source_suffix=args.frontier_source_suffix,
        max_new_tokens=args.max_new_tokens,
        verbose=args.verbose,
        sample=args.sample,
        top_k=args.top_k,
        temperature=args.temperature,
        seed=args.seed,
        kv_decode=decode,
        bf16=args.bf16,
        context_mode=args.context_mode,
        skip_reference_checks=args.skip_reference_checks,
    )


def show_nanochat_generation_steps(args: argparse.Namespace, generated: list[int]) -> None:
    if args.show_steps:
        # Display the completed runtime result; this loop never feeds model state.
        for step, token in enumerate(generated):
            piece = decode_nanochat_tokens([token], args.tokenizer)
            print(f"step={step} token={token:05d} text={piece!r}")


def cmd_nanochat_generate(args: argparse.Namespace) -> None:
    require_cuda_preflight("nanochat autoregressive generation")
    tokens = (
        args.tokens
        if args.tokens is not None
        else encode_nanochat_text(args.prompt, args.tokenizer)
    )
    window, generated = run_nanochat_generation(args, tokens)
    selection = (
        f"top-{args.top_k} sampling at temperature {args.temperature}"
        if args.sample
        else "greedy selection"
    )
    print(f"bounded_prompt_tokens={window}")
    print(f"note=multi-token loop and {selection} ran inside one assembly/PTX invocation")
    show_nanochat_generation_steps(args, generated)
    print("prompt_tokens=" + ",".join(str(token) for token in tokens))
    print("generated_tokens=" + ",".join(str(token) for token in generated))
    print("generated_text=" + decode_nanochat_tokens(generated, args.tokenizer))


def cmd_nanochat_tokenize_local(args: argparse.Namespace) -> None:
    input_path = resolve_workspace_path(args.text_file)
    if not input_path.exists():
        raise SystemExit(f"--text-file does not exist: {input_path}")
    texts = [line.strip() for line in input_path.read_text().splitlines() if line.strip()]
    if not texts:
        raise SystemExit(f"--text-file has no non-empty lines: {input_path}")
    output_path = resolve_workspace_path(args.output)
    total_tokens, token_counts = write_nanochat_token_file(
        texts, output_path, args.force, args.tokenizer
    )
    print(f"text_file={input_path}")
    print(f"output={output_path}")
    print(f"tokenizer={args.tokenizer}")
    print(f"samples={len(texts)}")
    print(f"tokens={total_tokens}")
    print(f"token_counts={','.join(str(value) for value in token_counts)}")
    try:
        command_output = output_path.relative_to(ROOT)
    except ValueError:
        command_output = output_path
    command_prefix = (
        "nanochat_4080_local_gpt2_ctx8"
        if args.tokenizer == "gpt2"
        else "nanochat_4080_local_ctx8"
    )
    print(
        "staged_check_command=./.venv/bin/python tools/asm_tiny_cli.py "
        f"nanochat-staged-check --benchmark-prefix {command_prefix} "
        "--continue-latest --steps 1 --adamw-check "
        f"--train-token-file {command_output} "
        "--train-token-window-stride 8 --train-token-window-size 32 --prompt ok"
    )


def cmd_infer(args: argparse.Namespace) -> None:
    require_cuda_preflight("tiny prompt inference")
    tokens = args.tokens if args.tokens is not None else text_to_tokens(args.prompt)
    window, logits = launch_asm_infer(tokens, rebuild=args.rebuild, verbose=args.verbose)
    print(f"prompt_window_tokens={window}")
    for token, logit in top_k(logits, args.top_k):
        print(f"token={token:02d} char={token_to_char(token)!r} logit={logit:.6f}")


def add_nanochat_generation_mode(parser: argparse.ArgumentParser) -> None:
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--kv-cache",
        dest="generation_mode",
        action="store_const",
        const="replay",
        help="use native sliding-window replay, including requests longer than the cache",
    )
    mode.add_argument(
        "--kv-decode",
        dest="generation_mode",
        action="store_const",
        const="decode",
        help="require incremental KV decode; prompt plus generated tokens must fit the cache",
    )
    parser.set_defaults(generation_mode="auto")
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="use bf16 resident weights with incremental KV decode (fp32 accumulation)",
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="xorshift64* seed for runtime sampling"
    )


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    train = sub.add_parser("train", help="run the assembly/PTX tiny training loop")
    train.set_defaults(func=cmd_train)

    tiny_demo = sub.add_parser(
        "tiny-demo",
        help="run local assembly/PTX training, checkpoint eval, and prompt inference",
    )
    tiny_demo.add_argument("--prompt", default="minimalgpt")
    tiny_demo.add_argument("--tokens", type=parse_tokens, help="comma-separated exact 0..63 token IDs")
    tiny_demo.add_argument("--top-k", type=int, default=5)
    tiny_demo.add_argument("--rebuild-infer", action="store_true")
    tiny_demo.add_argument("--verbose", action="store_true")
    tiny_demo.set_defaults(func=cmd_tiny_demo)

    cuda_check = sub.add_parser(
        "cuda-check",
        help="check local CUDA visibility before running assembly/PTX GPU commands",
    )
    cuda_check.add_argument(
        "--asm-canary",
        action="store_true",
        help="also build and run the small assembly/libcuda bridge canary",
    )
    cuda_check.set_defaults(func=cmd_cuda_check)

    nanochat_smoke = sub.add_parser(
        "nanochat-smoke",
        help="run the schedule-driven nanochat/D24 assembly/PTX runtime gate",
    )
    nanochat_smoke.add_argument(
        "--benchmark-prefix",
        default="nanochat_4080_smoke",
        help=(
            "schedule prefix to run, e.g. nanochat_4080_smoke, "
            "nanochat_4080_local, or nanochat_d24_speedrun"
        ),
    )
    nanochat_smoke.add_argument("--frontier-source-suffix", default="")
    nanochat_smoke.set_defaults(func=cmd_nanochat_smoke)

    nanochat_train_smoke = sub.add_parser(
        "nanochat-train-smoke",
        help="run reduced nanochat-style assembly/PTX example-corpus forward/backward training smoke",
    )
    nanochat_train_smoke.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_train_smoke.add_argument("--frontier-source-suffix", default="")
    nanochat_train_smoke.set_defaults(func=cmd_nanochat_train_smoke)

    nanochat_reduce_smoke = sub.add_parser(
        "nanochat-reduce-smoke",
        help="run reduced nanochat-style assembly/PTX gradient reduction for optimizer input",
    )
    nanochat_reduce_smoke.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_reduce_smoke.set_defaults(func=cmd_nanochat_reduce_smoke)

    nanochat_adamw_smoke = sub.add_parser(
        "nanochat-adamw-smoke",
        help="run reduced nanochat-style assembly/PTX AdamW optimizer smoke",
    )
    nanochat_adamw_smoke.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_adamw_smoke.add_argument(
        "--reuse-runtime",
        action="store_true",
        help="reuse existing schedule/backward artifacts instead of regenerating runtime skeleton",
    )
    nanochat_adamw_smoke.set_defaults(func=cmd_nanochat_adamw_smoke)

    nanochat_muon_smoke = sub.add_parser(
        "nanochat-muon-smoke",
        help="run reduced nanochat-style assembly/PTX Muon optimizer smoke",
    )
    nanochat_muon_smoke.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_muon_smoke.add_argument(
        "--reuse-gradients",
        action="store_true",
        help="reuse existing reduced gradients instead of regenerating runtime and reduction artifacts",
    )
    nanochat_muon_smoke.add_argument(
        "--frontier-source-suffix",
        default="",
        help="consume a suffixed frontier parameter source, e.g. step1",
    )
    nanochat_muon_smoke.set_defaults(func=cmd_nanochat_muon_smoke)

    nanochat_train_step = sub.add_parser(
        "nanochat-train-step",
        help="run one reduced nanochat-style assembly/PTX optimizer-step smoke",
    )
    nanochat_train_step.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_train_step.set_defaults(func=cmd_nanochat_train_step)

    native_train = sub.add_parser(
        "nanochat-train-loop",
        help="build once, then replace this wrapper with the native resident training loop",
        epilog="Legacy staged verification options are available under nanochat-staged-check. "
        "This compatibility command requires explicit D24_DATALOADER_SHARD(S). "
        "For the supported Python-free launch, prepare with bash build/build_native_train.sh "
        "PROFILE STEPS, then run bash build/run_native_train.sh PROFILE TOKEN_SHARD...",
    )
    native_train.add_argument("--benchmark-prefix", default="native_byte_small")
    native_train.add_argument("--steps", type=int, default=2)
    native_train.add_argument("--output", default="", help="output native executable path")
    native_train.set_defaults(func=cmd_nanochat_native_train)

    nanochat_train_loop = sub.add_parser(
        "nanochat-staged-check",
        help=(
            "diagnostic: compare separately launched runtime/reducer/optimizer stages "
            "using Python orchestration and optional reference checkers"
        ),
    )
    nanochat_train_loop.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_train_loop.add_argument("--steps", type=int, default=1)
    nanochat_train_loop.add_argument("--input-suffix", default="")
    nanochat_train_loop.add_argument("--output-prefix", default="step")
    nanochat_train_loop.add_argument("--start-step", type=int, default=1)
    nanochat_train_loop.add_argument(
        "--continue-latest",
        action="store_true",
        help=(
            "resume from the highest existing stepN frontier source and write "
            "the next step suffix"
        ),
    )
    nanochat_train_loop.add_argument(
        "--adamw-check",
        action="store_true",
        help=(
            "also run the AdamW executable boundary each step and carry the "
            "bounded WTE/LM-head/scalar/per-layer value-stream runtime seed "
            "files; chained steps also consume the previous AdamW "
            "parameter/first/second checkpoint"
        ),
    )
    nanochat_train_loop.add_argument(
        "--skip-reference-checks",
        action="store_true",
        help=(
            "run assembly/PTX stages without post-run Python numerical "
            "reference checkers; manifest/text preparation still uses Python"
        ),
    )
    train_text_group = nanochat_train_loop.add_mutually_exclusive_group()
    train_text_group.add_argument(
        "--train-text",
        help=(
            "UTF-8 text to inject into the train split microbatch corpus before "
            "each bounded assembly/PTX forward/backward step"
        ),
    )
    train_text_group.add_argument(
        "--train-text-file",
        help=(
            "newline-delimited UTF-8 training samples; non-empty lines rotate "
            "across bounded train-loop steps"
        ),
    )
    train_text_group.add_argument(
        "--train-token-file",
        help=(
            "newline-delimited token ID samples; IDs may be comma- or "
            "whitespace-separated and non-empty lines rotate across steps"
        ),
    )
    nanochat_train_loop.add_argument(
        "--train-token-window-stride",
        type=int,
        default=0,
        help=(
            "when using --train-token-file, treat all rows as one token stream "
            "and advance this many tokens per step; 0 keeps line rotation"
        ),
    )
    nanochat_train_loop.add_argument(
        "--train-token-window-size",
        type=int,
        default=0,
        help=(
            "stream-window token count for --train-token-window-stride; "
            "0 uses the profile train capacity"
        ),
    )
    nanochat_train_loop.add_argument(
        "--train-token-shard-count",
        type=int,
        default=1,
        help=(
            "split the token stream into this many shard files; the runtime "
            "treats their concatenation as one cursor stream, straddling shard "
            "boundaries (multi-shard rotation)"
        ),
    )
    nanochat_train_loop.add_argument(
        "--dataloader-state-file",
        default="",
        help=(
            "optional key=value state file for persistent token-stream offset "
            "and latest frontier suffix across train-loop invocations"
        ),
    )
    nanochat_train_loop.add_argument(
        "--reset-dataloader-state",
        action="store_true",
        help="ignore any existing --dataloader-state-file and overwrite it after the first step",
    )
    nanochat_train_loop.add_argument("--skip-infer", action="store_true")
    nanochat_train_loop.add_argument(
        "--lean",
        action="store_true",
        help="lean training: the runtime skips verification-only probe writes "
        "(~2x less runtime I/O at seq1024); implies --skip-reference-checks",
    )
    nanochat_train_loop.add_argument("--prompt", default="hi")
    nanochat_train_loop.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="byte",
        help="tokenizer for --train-text/--train-text-file and --prompt",
    )
    nanochat_train_loop.add_argument(
        "--tokens",
        type=parse_nanochat_tokens,
        help="comma-separated exact 0..32767 token IDs for post-loop inference",
    )
    nanochat_train_loop.add_argument("--top-k", type=int, default=5)
    nanochat_train_loop.add_argument("--verbose", action="store_true")
    nanochat_train_loop.set_defaults(func=cmd_nanochat_staged_check)

    nanochat_apply_step = sub.add_parser(
        "nanochat-apply-step",
        help="prepare a post-optimizer frontier source from local Muon optimizer outputs",
    )
    nanochat_apply_step.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_apply_step.add_argument("--suffix", default="step1")
    nanochat_apply_step.add_argument("--input-suffix", default="")
    nanochat_apply_step.add_argument(
        "--step",
        type=int,
        default=1,
        help="completed training step recorded in the runtime training-state commit",
    )
    nanochat_apply_step.add_argument(
        "--carry-adamw",
        action="store_true",
        help="also carry bounded AdamW-owned runtime seed files from the latest AdamW checkpoint",
    )
    nanochat_apply_step.set_defaults(func=cmd_nanochat_apply_step)

    nanochat_optimizer_preflight = sub.add_parser(
        "nanochat-optimizer-preflight",
        help="validate reduced nanochat-style local optimizer manifests",
    )
    nanochat_optimizer_preflight.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_optimizer_preflight.set_defaults(func=cmd_nanochat_optimizer_preflight)

    nanochat_local_status = sub.add_parser(
        "nanochat-local-status",
        help="print the current reduced nanochat local profile/artifact status",
    )
    nanochat_local_status.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_local_status.add_argument(
        "--frontier-source-suffix",
        default="",
        help="override the active suffix used in printed infer/prompt commands",
    )
    nanochat_local_status.add_argument(
        "--train-text-file",
        default="examples/nanochat_local_train.txt",
        help="optional newline-delimited local training sample file to inspect",
    )
    nanochat_local_status.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="byte",
        help="tokenizer used when inspecting --train-text-file token counts",
    )
    nanochat_local_status.add_argument(
        "--train-token-file",
        default="",
        help="optional newline-delimited local token sample file to inspect",
    )
    nanochat_local_status.add_argument(
        "--train-token-window-stride",
        type=int,
        default=0,
        help="include stream-window token dataloader arguments in printed commands",
    )
    nanochat_local_status.add_argument(
        "--train-token-window-size",
        type=int,
        default=0,
        help="include explicit stream-window size in printed commands",
    )
    nanochat_local_status.add_argument(
        "--dataloader-state-file",
        default="",
        help=(
            "state file inspected/printed for token-stream dataloader resume; "
            "defaults to tests/benchmark_schedule/<prefix>_train_state.txt"
        ),
    )
    nanochat_local_status.set_defaults(func=cmd_nanochat_local_status)

    nanochat_local_demo = sub.add_parser(
        "nanochat-local-demo",
        help="run the reduced nanochat-style 4080 assembly/PTX gate and bounded prompt inference",
    )
    nanochat_local_demo.add_argument("--prompt", default="hi")
    nanochat_local_demo.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="byte",
        help="tokenizer for --prompt",
    )
    nanochat_local_demo.add_argument(
        "--tokens",
        type=parse_nanochat_tokens,
        help="comma-separated exact 0..32767 token IDs; current default frontier uses the last two",
    )
    nanochat_local_demo.add_argument("--top-k", type=int, default=5)
    nanochat_local_demo.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_local_demo.add_argument("--frontier-source-suffix", default="")
    nanochat_local_demo.add_argument("--skip-reference-checks", action="store_true")
    nanochat_local_demo.add_argument("--verbose", action="store_true")
    nanochat_local_demo.set_defaults(func=cmd_nanochat_local_demo)

    nanochat_tokenize_local = sub.add_parser(
        "nanochat-tokenize-local",
        help=(
            "convert newline UTF-8 text samples into local nanochat token rows "
            "for --train-token-file"
        ),
    )
    nanochat_tokenize_local.add_argument(
        "--text-file",
        default="examples/nanochat_local_train.txt",
        help="newline-delimited UTF-8 local training samples",
    )
    nanochat_tokenize_local.add_argument(
        "--output",
        default="examples/nanochat_local_train_tokens_from_text.txt",
        help="token-row output consumed by diagnostic nanochat-staged-check --train-token-file",
    )
    nanochat_tokenize_local.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="byte",
        help="tokenizer used to convert text rows",
    )
    nanochat_tokenize_local.add_argument("--force", action="store_true")
    nanochat_tokenize_local.set_defaults(func=cmd_nanochat_tokenize_local)

    nanochat_kv_smoke = sub.add_parser(
        "nanochat-kv-smoke",
        help=(
            "check KV-cache PTX primitives and the nanochat frontier KV sidecar "
            "against normal attention"
        ),
    )
    nanochat_kv_smoke.add_argument(
        "--prompt",
        default="Prompt inference is bounded to the current frontier while full context is wired.",
    )
    nanochat_kv_smoke.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="gpt2",
        help="tokenizer for --prompt",
    )
    nanochat_kv_smoke.add_argument(
        "--tokens",
        type=parse_nanochat_tokens,
        help="comma-separated exact token IDs; must fit the selected bounded rows",
    )
    nanochat_kv_smoke.add_argument("--top-k", type=int, default=3)
    nanochat_kv_smoke.add_argument(
        "--benchmark-prefix",
        default="nanochat_4080_local_gpt2_ctx32",
        help="profile with enough bounded rows for the default GPT-2 prompt",
    )
    nanochat_kv_smoke.add_argument("--frontier-source-suffix", default="")
    nanochat_kv_smoke.add_argument("--skip-reference-checks", action="store_true")
    nanochat_kv_smoke.add_argument("--verbose", action="store_true")
    nanochat_kv_smoke.set_defaults(func=cmd_nanochat_kv_smoke)

    nanochat_infer = sub.add_parser(
        "nanochat-infer",
        help="run bounded prompt-seeded nanochat assembly/PTX inference",
    )
    nanochat_infer.add_argument("--prompt", default="hi")
    nanochat_infer.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="byte",
        help="tokenizer for --prompt",
    )
    nanochat_infer.add_argument(
        "--tokens",
        type=parse_nanochat_tokens,
        help="comma-separated exact 0..32767 token IDs; current default frontier uses the last two",
    )
    nanochat_infer.add_argument("--top-k", type=int, default=5)
    nanochat_infer.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_infer.add_argument("--frontier-source-suffix", default="")
    nanochat_infer.add_argument(
        "--context-mode",
        choices=("bounded", "full"),
        default="bounded",
        help=(
            "bounded uses the last profile prompt rows; full requires the "
            "entire prompt to fit in those rows"
        ),
    )
    nanochat_infer.add_argument("--skip-reference-checks", action="store_true")
    nanochat_infer.add_argument("--verbose", action="store_true")
    nanochat_infer.set_defaults(func=cmd_nanochat_infer)

    nanochat_prompt = sub.add_parser(
        "nanochat-prompt",
        aliases=["prompt"],
        help="interactive native generation; auto-decodes when the request fits the cache",
    )
    add_nanochat_generation_mode(nanochat_prompt)
    nanochat_prompt.add_argument("--max-new-tokens", type=int, default=1)
    nanochat_prompt.add_argument("--top-k", type=int, default=5)
    nanochat_prompt.add_argument("--temperature", type=float, default=1.0)
    nanochat_prompt.add_argument("--sample", action="store_true")
    nanochat_prompt.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="byte",
        help="tokenizer for prompt input and generated text decoding",
    )
    nanochat_prompt.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_prompt.add_argument("--frontier-source-suffix", default="")
    nanochat_prompt.add_argument(
        "--context-mode",
        choices=("bounded", "full"),
        default="bounded",
        help=(
            "bounded uses the last profile prompt rows; full requires the "
            "interactive prompt plus generated tokens to fit in those rows"
        ),
    )
    nanochat_prompt.add_argument("--show-steps", action="store_true")
    nanochat_prompt.add_argument("--skip-reference-checks", action="store_true")
    nanochat_prompt.add_argument("--verbose", action="store_true")
    nanochat_prompt.set_defaults(func=cmd_nanochat_prompt)

    nanochat_generate = sub.add_parser(
        "nanochat-generate",
        help="native generation; auto-decodes when the request fits the cache",
    )
    add_nanochat_generation_mode(nanochat_generate)
    nanochat_generate.add_argument("--prompt", default="hi")
    nanochat_generate.add_argument(
        "--tokens",
        type=parse_nanochat_tokens,
        help="comma-separated exact token IDs for the prompt",
    )
    nanochat_generate.add_argument("--max-new-tokens", type=int, default=1)
    nanochat_generate.add_argument("--top-k", type=int, default=5)
    nanochat_generate.add_argument("--temperature", type=float, default=1.0)
    nanochat_generate.add_argument("--sample", action="store_true")
    nanochat_generate.add_argument("--show-steps", action="store_true")
    nanochat_generate.add_argument(
        "--tokenizer",
        choices=("byte", "gpt2"),
        default="byte",
        help="tokenizer for prompt input and generated text decoding",
    )
    nanochat_generate.add_argument("--benchmark-prefix", default="nanochat_4080_local")
    nanochat_generate.add_argument("--frontier-source-suffix", default="")
    nanochat_generate.add_argument(
        "--context-mode",
        choices=("bounded", "full"),
        default="bounded",
        help=(
            "bounded uses the last profile prompt rows; full requires the "
            "prompt plus generated tokens to fit in those rows"
        ),
    )
    nanochat_generate.add_argument("--skip-reference-checks", action="store_true")
    nanochat_generate.add_argument("--verbose", action="store_true")
    nanochat_generate.set_defaults(func=cmd_nanochat_generate)

    infer = sub.add_parser("infer", help="run one assembly/PTX forward pass")
    infer.add_argument("--prompt", default="minimalgpt")
    infer.add_argument("--tokens", type=parse_tokens, help="comma-separated exact 0..63 token IDs")
    infer.add_argument("--top-k", type=int, default=5)
    infer.add_argument("--rebuild", action="store_true")
    infer.add_argument("--verbose", action="store_true")
    infer.set_defaults(func=cmd_infer)

    return parser


def main() -> None:
    args = make_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
