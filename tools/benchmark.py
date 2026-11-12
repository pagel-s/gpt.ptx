"""Compare complete training steps using prepared model plans and source weights.

The Torch path mirrors the repository's F32 model and dense AdamW/Muon updates.
Asset loading, token windows, GPU uploads, compilation and warmup precede timing.
"""

import argparse
from dataclasses import dataclass
import gc
import json
from pathlib import Path
import statistics
import struct
import time

import numpy as np


ASSETS = Path("tests/benchmark_schedule")
POLAR_BITS = (
    (0x4102813F, 0xC1B3DDC9, 0x417E0F71),
    (0x40815FAF, 0xC033C54E, 0x3F00012B),
    (0x40791116, 0xC0317061, 0x3F018D77),
    (0x405249CA, 0xC0178F6F, 0x3EEDD1AA),
    (0x40162DBC, 0xBFDADA2A, 0x3ED8B253),
)


def f32(bits):
    return struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0]


POLAR = tuple(tuple(f32(bits) for bits in row) for row in POLAR_BITS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path, columns):
    values = np.fromfile(path, dtype="<i8")
    require(values.size % columns == 0, f"ragged plan: {path}")
    return values.reshape(-1, columns)


def read_f32(path, offset, count, shape=None):
    with Path(path).open("rb") as handle:
        handle.seek(int(offset))
        values = np.fromfile(handle, dtype="<f4", count=int(count))
    require(values.size == count and np.isfinite(values).all(), f"invalid float extent: {path}")
    return values.reshape(shape) if shape else values


@dataclass
class Weight:
    label: str
    values: np.ndarray
    family: str
    group: int
    plan: np.ndarray
    key: tuple | str


class Prepared:
    def __init__(self, profile, corpus, count):
        self.profile = profile
        self.meta = dict(line.split("=", 1) for line in Path(f"build/train_{profile}.meta").read_text().splitlines())
        require(self.meta["forward_bf16"] == self.meta["frontier_bf16"] == "0", "benchmark requires F32 plans")
        require(int(self.meta["train_plan_rows"]) == 1, "benchmark requires one context per step")
        self.rows = int(self.meta["actual_context_rows"])
        self.dim = int(self.meta["model_dim"])
        self.vocab = int(self.meta["vocab_size"])
        self.layers = table(ASSETS / f"{profile}_layer_forward_plan_i64.bin", 131)
        self.heads, self.head_dim, self.half = map(int, self.layers[0, [49, 50, 51]])
        require(self.heads * self.head_dim == self.dim and self.head_dim == 2 * self.half, "invalid head dimensions")
        self.cos = read_f32(ASSETS / f"{profile}_rotary_cos_seed_f32.bin", 0, self.rows * self.half, (self.rows, self.half))
        self.sin = read_f32(ASSETS / f"{profile}_rotary_sin_seed_f32.bin", 0, self.rows * self.half, (self.rows, self.half))
        manifest = (ASSETS / f"{profile}_runtime_manifest.bin").read_bytes()
        require(manifest[:8] == b"D24RTMF1", "invalid runtime manifest")

        def entry(index, fallback):
            value = manifest[16 + index * 256:16 + (index + 1) * 256].split(b"\0", 1)[0].decode()
            return Path(value) if value else ASSETS / f"{profile}_{fallback}"

        # Always benchmark the prepared initial state. A promoted runtime
        # manifest can select trained inference weights and must not alter it.
        initial = Path(self.meta["initial_parameters"])
        source = ASSETS / f"{profile}_frontier_parameter_source_f32.bin"
        self.schedule = np.fromfile(ASSETS / f"{profile}_optimizer_schedule_f32.bin", dtype="<f4").reshape(-1, 10, 7)
        require(count <= len(self.schedule), "requested steps exceed optimizer schedule")
        self.schedule = self.schedule[:count].copy()
        tokens = np.fromfile(corpus, dtype="<i4").astype(np.int64)
        require(tokens.size > 0 and np.all((tokens >= 0) & (tokens < self.vocab)), "invalid corpus IDs")
        indexes = np.arange(count)[:, None] * self.rows + np.arange(self.rows + 1)[None, :]
        self.windows = np.ascontiguousarray(tokens[indexes % tokens.size])
        self.weights = []
        for row in table(ASSETS / f"{profile}_adamw_plan_i64.bin", 13):
            kind, layer, count_values, group = map(int, row[[3, 4, 9, 12]])
            shape = tuple(map(int, row[10:12]))
            name = {0: "wte", 1: "head", 9: "ve", 10: "resid", 11: "x0", 12: "inert12", 13: "inert13", 14: "inert14"}.get(kind)
            require(name is not None, f"unsupported AdamW kind {kind}")
            key = ("ve", layer) if kind == 9 else name
            label = f"{name}.{layer}" if kind == 9 else name
            self.weights.append(Weight(label, read_f32(initial, row[5], count_values, shape), "adamw", group, row, key))
        muon = table(ASSETS / f"{profile}_muon_matrix_plan_i64.bin", 15)
        stream = table(entry(0, "frontier_parameter_stream_i64.bin"), 11)
        for row in stream:
            layer, stage, topology, count_values = map(int, row[[2, 3, 4, 9]])
            matches = muon[muon[:, 2] == topology]
            require(len(matches) == 1, "invalid Muon topology")
            plan = matches[0]
            require(int(plan[8]) == count_values, "invalid matrix size")
            shape = tuple(map(int, plan[10:12]))
            label = f"layer{layer}." + ("q", "k", "v", "attn_out", "mlp_fc", "mlp_proj", "ve_gate")[stage]
            self.weights.append(Weight(label, read_f32(source, row[8], count_values, shape), "muon", int(plan[12]), plan, (layer, stage)))
        require(len({weight.key for weight in self.weights}) == len(self.weights), "duplicate parameter key")
        require(sum(weight.values.size for weight in self.weights) == int(self.meta["total_params"]), "incomplete parameter set")


def _torch_model(torch, prepared, device="cuda"):
    """Return a fresh differentiable model; all tensors use dense F32 storage."""
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weights = torch.nn.ParameterList([
                torch.nn.Parameter(torch.as_tensor(weight.values.copy(), device=device))
                for weight in prepared.weights
            ])
            self.index = {weight.key: index for index, weight in enumerate(prepared.weights)}
            self.register_buffer("cos", torch.as_tensor(prepared.cos, device=device)[:, None, :])
            self.register_buffer("sin", torch.as_tensor(prepared.sin, device=device)[:, None, :])
            self.initial_epsilon = f32(prepared.layers[0, 30])
            self.configs = []
            positions = torch.arange(prepared.rows, device=device)
            distance = positions[:, None] - positions[None, :]
            for index, row in enumerate(prepared.layers):
                self.register_buffer(f"allowed{index}", (distance >= 0) & (distance <= int(row[4])))
                self.configs.append((int(row[2]), f32(row[56]), f32(row[57]), f32(row[62]),
                                     bool(row[5]), int(row[45]), f32(row[48]), f32(row[95]),
                                     bool(row[114]), int(row[118]), f32(row[129])))

        def weight(self, key):
            return self.weights[self.index[key]]

        @staticmethod
        def rms(values, epsilon):
            return values * torch.rsqrt(values.square().mean(dim=-1, keepdim=True) + epsilon)

        def forward(self, ids, targets):
            x0 = self.weight("wte")[ids]
            current = x0
            normalized = self.rms(current, self.initial_epsilon)
            for index, config in enumerate(self.configs):
                layer, q_epsilon, q_scale, attention_scale, ve, gate_dim, gate_scale, mlp_epsilon, transition, scalar, next_epsilon = config
                q = normalized @ self.weight((layer, 0)).T
                k = normalized @ self.weight((layer, 1)).T
                v = normalized @ self.weight((layer, 2)).T

                def rotary(projected):
                    shaped = projected.reshape(prepared.rows, prepared.heads, prepared.head_dim)
                    first, second = shaped[..., :prepared.half], shaped[..., prepared.half:]
                    rotated = torch.cat((first * self.cos + second * self.sin,
                                         -first * self.sin + second * self.cos), dim=-1)
                    return self.rms(rotated, q_epsilon) * q_scale

                q, k = rotary(q), rotary(k)
                scores = (q.permute(1, 0, 2) @ k.permute(1, 2, 0)) * attention_scale
                scores = scores.masked_fill(~getattr(self, f"allowed{index}"), -torch.inf)
                probabilities = scores.softmax(dim=-1)
                v = v.reshape(prepared.rows, prepared.heads, prepared.head_dim)
                if ve:
                    gate = (normalized[:, :gate_dim] @ self.weight((layer, 6)).T).sigmoid() * gate_scale
                    v = v + gate[:, :, None] * self.weight(("ve", layer))[ids].reshape_as(v)
                attention = (probabilities @ v.permute(1, 0, 2)).permute(1, 0, 2).reshape(prepared.rows, prepared.dim)
                first_residual = current + attention @ self.weight((layer, 3)).T
                fc = self.rms(first_residual, mlp_epsilon) @ self.weight((layer, 4)).T
                residual = first_residual + fc.relu().square() @ self.weight((layer, 5)).T
                if transition:
                    current = self.weight("resid").flatten()[scalar] * residual + self.weight("x0").flatten()[scalar] * x0
                    normalized = self.rms(current, next_epsilon)
            logits = residual @ self.weight("head").T
            return torch.nn.functional.cross_entropy(logits, targets, reduction="mean")

    return Model()


def _torch_optimizer(torch, prepared, model):
    """Use tensor schedule scalars so compiled updates share one reusable graph."""
    class Optimizer:
        def __init__(self):
            self.first = [torch.zeros_like(parameter) for parameter in model.weights]
            self.second = []
            self.zeros = [torch.zeros_like(parameter) for parameter in model.weights]
            self.specs = [(weight.family, weight.group, bool(weight.plan[13]) if weight.family == "muon" else False,
                           1 if weight.family == "muon" and int(weight.plan[14]) else 0)
                          for weight in prepared.weights]
            for weight, parameter in zip(prepared.weights, model.weights):
                if weight.family == "adamw":
                    self.second.append(torch.zeros_like(parameter))
                else:
                    axis = 1 if int(weight.plan[14]) else 0
                    shape = list(parameter.shape)
                    shape[axis] = 1
                    self.second.append(torch.zeros(shape, device=parameter.device, dtype=parameter.dtype))

        @torch.no_grad()
        def update(self, schedule):
            for index, (spec, parameter) in enumerate(zip(self.specs, model.weights)):
                family, group, tall, axis = spec
                grad = parameter.grad if parameter.grad is not None else self.zeros[index]
                values = schedule[group]
                lr, beta1, beta2, epsilon, decay, correction1, correction2 = values.unbind()
                first, second = self.first[index], self.second[index]
                first.copy_(beta1 * first + (1 - beta1) * grad)
                if family == "adamw":
                    second.copy_(beta2 * second + (1 - beta2) * grad.square())
                    update = (first / correction1) / ((second / correction2).sqrt() + epsilon)
                    parameter.sub_(lr * (update + decay * parameter))
                else:
                    blend = (1 - beta1) * grad + beta1 * first
                    x = blend / (blend.square().sum().sqrt() * 1.01 + 1e-6)
                    for a, b, c in POLAR:
                        gram = x.T @ x if tall else x @ x.T
                        polynomial = b * gram + c * (gram @ gram)
                        x = a * x + (x @ polynomial if tall else polynomial @ x)
                    reduced = x.shape[axis]
                    variance = x.square().mean(dim=axis, keepdim=True)
                    second.copy_(beta2 * second + (1 - beta2) * variance)
                    inverse = second.clamp_min(1.000000013351432e-10).sqrt().reciprocal()
                    norm = (variance.sum() * reduced).sqrt()
                    scaled_norm = ((variance * reduced) * inverse.square()).sum().sqrt()
                    update = x * (inverse * (norm / scaled_norm.clamp_min(1.000000013351432e-10)))
                    mask = parameter * update >= 0
                    parameter.sub_(lr * (update + decay * torch.where(mask, parameter, 0.0)))

    return Optimizer()


def _checkpoint_check(torch, prepared, compiled=False):
    """Compare one complete fresh step to the native optimizer checkpoints."""
    receipt = (ASSETS / "d24_checkpoint_receipt.bin").read_bytes()
    require(len(receipt) == 312 and receipt[:8] == b"BMCNAT01", "missing native completion receipt")
    require(struct.unpack_from("<q", receipt, 8)[0] == 1, "checkpoint check requires a fresh one-step native run")
    require(receipt[16:272] == prepared.profile.encode().ljust(256, b"\0"), "native receipt profile mismatch")
    model = _torch_model(torch, prepared)
    optimizer = _torch_optimizer(torch, prepared, model)
    forward, update = model, optimizer.update
    if compiled:
        forward = torch.compile(model, fullgraph=True)
        update = torch.compile(optimizer.update, fullgraph=True)
    first_window = torch.as_tensor(prepared.windows[0], device="cuda")
    schedule = torch.as_tensor(prepared.schedule[0], device="cuda")
    loss = forward(first_window[:-1], first_window[1:])
    loss.backward()
    record = (ASSETS / "d24_train_ce_loss_mean.bin").read_bytes()
    require(record[:8] == b"D24CELOS" and struct.unpack_from("<q", record, 16)[0] == prepared.rows, "invalid native CE record")
    native_loss = struct.unpack_from("<f", record, 24)[0]
    torch_loss = loss.item()
    require(abs(native_loss - torch_loss) <= 2e-5, f"CE mismatch: native={native_loss}, torch={torch_loss}")
    metrics = {"mode": "torch_compile" if compiled else "torch_eager",
               "native_ce": native_loss, "torch_ce": torch_loss, "gradient_max_abs": 0.0, "gradient_relative_l2_max": 0.0,
               "parameter_max_abs": 0.0, "first_moment_max_abs": 0.0, "second_moment_max_abs": 0.0, "tensors": len(prepared.weights)}
    native_gradients = []
    checkpoints = {family: ASSETS / name for family, name in (
        ("adamw", "d24_adamw_optimizer_checkpoint_f32.bin"),
        ("muon", "d24_muon_gate_optimizer_checkpoint_f32.bin"))}
    for index, (weight, parameter) in enumerate(zip(prepared.weights, model.weights)):
        row = weight.plan
        moment_offset = row[7] if weight.family == "adamw" else row[6]
        beta = float(prepared.schedule[0, weight.group, 1])
        native = read_f32(checkpoints[weight.family], moment_offset, parameter.numel(), tuple(parameter.shape)) / np.float32(1 - beta)
        actual = parameter.grad.detach().cpu().numpy() if parameter.grad is not None else np.zeros_like(native)
        error = float(np.max(np.abs(native - actual)))
        relative = float(np.linalg.norm((native - actual).astype(np.float64)) / max(np.linalg.norm(native.astype(np.float64)), 1e-12))
        metrics["gradient_max_abs"] = max(metrics["gradient_max_abs"], error)
        metrics["gradient_relative_l2_max"] = max(metrics["gradient_relative_l2_max"], relative)
        require(np.allclose(actual, native, rtol=0.005, atol=4e-7), f"gradient mismatch {weight.label}: max_abs={error:.6g}, relative_l2={relative:.6g}")
        native_gradients.append(native)
    # Isolate optimizer agreement from the independently measured gradient error.
    # Both implementations consume exactly the native dense gradients here.
    for parameter, native in zip(model.weights, native_gradients):
        if parameter.grad is None:
            require(np.all(native == 0), "unused parameter has a nonzero native gradient")
        else:
            parameter.grad = torch.as_tensor(native, device="cuda")
    update(schedule)
    for index, (weight, parameter) in enumerate(zip(prepared.weights, model.weights)):
        row = weight.plan
        offsets = row[[5, 7, 8]] if weight.family == "adamw" else row[[5, 6, 7]]
        for label, actual, offset in zip(("parameter", "first_moment", "second_moment"),
                                         (parameter, optimizer.first[index], optimizer.second[index]), offsets):
            native = read_f32(checkpoints[weight.family], offset, actual.numel(), tuple(actual.shape))
            observed = actual.detach().cpu().numpy()
            error = float(np.max(np.abs(native - observed)))
            metrics[f"{label}_max_abs"] = max(metrics[f"{label}_max_abs"], error)
            require(np.allclose(observed, native, rtol=0.005, atol=3e-6), f"{label} mismatch {weight.label}: max_abs={error:.6g}")
    del forward, update, model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return metrics


def run_torch(args):
    import torch

    require(torch.cuda.is_available(), "Torch CUDA is unavailable")
    require(args.steps > 0 and args.warmup >= 1, "positive steps and at least one warmup step are required")
    repeats = getattr(args, "repeats", 1)
    require(repeats >= 1, "at least one repeat is required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(607)
    prepared = Prepared(args.profile, args.corpus, args.warmup + args.steps)
    validation = _checkpoint_check(torch, prepared, compiled=args.compile) if args.checkpoint_check else None
    torch.cuda.reset_peak_memory_stats()
    model = _torch_model(torch, prepared)
    optimizer = _torch_optimizer(torch, prepared, model)
    initial_weights = [parameter.detach().clone() for parameter in model.weights]
    windows = torch.as_tensor(prepared.windows, device="cuda")
    schedules = torch.as_tensor(prepared.schedule, device="cuda")
    # Create the views before timing: selecting/preparing data is excluded.
    batches = [(window[:-1], window[1:]) for window in windows.unbind()]
    schedule_rows = list(schedules.unbind())
    forward, update = model, optimizer.update
    mode = "torch_compile" if args.compile else "torch_eager"
    compilation_started = time.perf_counter()
    if args.compile:
        forward = torch.compile(model, fullgraph=True)
        update = torch.compile(optimizer.update, fullgraph=True)
    times = []
    losses = []
    times_by_repeat = []
    warmup_seconds = []
    for repeat in range(repeats):
        # Reset the same allocations so compiled model/update graphs can be
        # reused. Every repeat starts from identical weights, moments and data.
        with torch.no_grad():
            for parameter, initial in zip(model.weights, initial_weights):
                parameter.copy_(initial)
            for buffers in (optimizer.first, optimizer.second, optimizer.zeros):
                for buffer in buffers:
                    buffer.zero_()
        model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        repeat_started = compilation_started if repeat == 0 else time.perf_counter()
        repeat_times = []
        for index, ((ids, targets), schedule) in enumerate(zip(batches, schedule_rows)):
            torch.cuda.synchronize()
            started = time.perf_counter_ns()
            model.zero_grad(set_to_none=True)
            loss = forward(ids, targets)
            loss.backward()
            update(schedule)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - started) / 1e6
            if index + 1 == args.warmup:
                warmup_seconds.append(time.perf_counter() - repeat_started)
            if index >= args.warmup:
                times.append(elapsed)
                repeat_times.append(elapsed)
                losses.append(float(loss.detach().cpu()))
        times_by_repeat.append(repeat_times)
    require(all(np.isfinite(losses)), "nonfinite measured training losses")
    median = statistics.median(times)
    result = {
        "format": "baremetalchat_training_benchmark_v1", "revision": args.revision,
        "profile": args.profile, "mode": mode, "precision": "float32", "tf32": False,
        "device": torch.cuda.get_device_name(), "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "depth": int(prepared.meta["depth"]), "width": prepared.dim,
        "context": prepared.rows, "batch_size": 1, "parameters": int(prepared.meta["total_params"]),
        "tokens_per_step": prepared.rows, "warmup_steps": args.warmup, "measured_steps": len(times),
        "repeats": repeats, "steps_per_repeat": args.steps,
        "timing": "CPU wall time with CUDA synchronization around complete forward, backward and optimizer update; input preparation excluded",
        "step_ms": times, "median_step_ms": median, "mean_step_ms": statistics.mean(times),
        "step_ms_by_repeat": times_by_repeat,
        "tokens_per_second": prepared.rows * 1000 / median,
        "compile_and_warmup_seconds": warmup_seconds[0],
        "compile_and_warmup_seconds_by_repeat": warmup_seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "first_measured_ce": losses[0], "last_measured_ce": losses[-1],
        "validation": validation,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def run_assembly(args):
    import subprocess

    meta = dict(line.split("=", 1) for line in Path(f"build/train_{args.profile}.meta").read_text().splitlines())
    require(args.steps > 0 and args.warmup >= 1, "positive steps and warmup are required")
    measured = []
    for path in args.logs:
        intervals = [int(line.split()[1]) / 1e6 for line in path.read_text().splitlines() if line.startswith("STEP_NS ")]
        require(len(intervals) == args.warmup + args.steps - 1, f"unexpected step timing count: {path}")
        selected = intervals[args.warmup - 1:]
        require(len(selected) == args.steps and all(np.isfinite(selected)) and min(selected) > 0,
                f"invalid step timings: {path}")
        measured.append(selected)
    times = [sample for repeat in measured for sample in repeat]
    median = statistics.median(times)
    device = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    result = {
        "format": "baremetalchat_training_benchmark_v1", "revision": args.revision,
        "profile": args.profile, "mode": "assembly", "precision": "float32", "tf32": False,
        "device": device, "depth": int(meta["depth"]), "width": int(meta["model_dim"]),
        "context": int(meta["actual_context_rows"]), "batch_size": 1, "parameters": int(meta["total_params"]),
        "tokens_per_step": int(meta["actual_tokens_per_step"]), "warmup_steps": args.warmup,
        "measured_steps": len(times), "steps_per_repeat": args.steps, "repeats": len(measured),
        "timing": "Completed middle training steps; normal window loading and runtime transfers included; preparation, setup and final checkpoint writes excluded",
        "step_ms": times, "step_ms_by_repeat": measured, "median_step_ms": median,
        "mean_step_ms": statistics.mean(times), "tokens_per_second": int(meta["actual_tokens_per_step"]) * 1000 / median,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


def run_plot(args):
    import csv
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = [json.loads(path.read_text()) for path in sorted((args.directory / "data").glob("*.json"))]
    require(records, "no benchmark measurements found")
    modes = ("assembly", "torch_eager", "torch_compile")
    require(all(row["mode"] in modes for row in records), "unknown benchmark mode")
    require(len({row["revision"] for row in records}) == 1, "plot requires one source revision")
    require(len({row["device"] for row in records}) == 1, "plot requires one GPU device")
    identities = [(row["mode"], row["depth"], row["width"], row["context"], row["parameters"]) for row in records]
    require(len(identities) == len(set(identities)), "duplicate mode and model geometry")
    for row in records:
        counts = (row["warmup_steps"], row["steps_per_repeat"], row["repeats"], row["measured_steps"])
        require(all(type(count) is int and count > 0 for count in counts), "measurement counts must be positive integers")
        samples = np.asarray(row["step_ms"], dtype=np.float64)
        expected = row["steps_per_repeat"] * row["repeats"]
        require(samples.ndim == 1 and samples.size == expected == row["measured_steps"],
                "raw sample count disagrees with measurement counts")
        require(np.isfinite(samples).all() and np.all(samples > 0), "step samples must be positive and finite")
        repeated = np.asarray(row["step_ms_by_repeat"], dtype=np.float64)
        require(repeated.shape == (row["repeats"], row["steps_per_repeat"])
                and np.array_equal(repeated.ravel(), samples), "repeat samples disagree with raw samples")
        median, mean = float(np.median(samples)), float(np.mean(samples))
        require(np.isclose(row["median_step_ms"], median, rtol=1e-10, atol=0.0)
                and np.isclose(row["mean_step_ms"], mean, rtol=1e-10, atol=0.0),
                "step summary disagrees with raw samples")
        require(row["tokens_per_step"] == row["context"] * row["batch_size"]
                and np.isclose(row["tokens_per_second"], row["tokens_per_step"] * 1000 / median, rtol=1e-10, atol=0.0),
                "token throughput disagrees with step measurements")
    groups = {mode: sorted((record for record in records if record["mode"] == mode), key=lambda row: row["parameters"])
              for mode in modes}
    configurations = {(row["depth"], row["width"], row["context"], row["parameters"]) for row in groups["assembly"]}
    require(configurations and groups["torch_eager"], "assembly and eager Torch measurements are required")
    for mode, rows in groups.items():
        if rows:
            require({(row["depth"], row["width"], row["context"], row["parameters"]) for row in rows} == configurations,
                    f"incomplete geometry coverage: {mode}")
    contexts = {row["context"] for row in records}
    counts = {(row["warmup_steps"], row["steps_per_repeat"], row["repeats"]) for row in records}
    require(len(contexts) == len(counts) == 1, "plot requires matched context and measurement counts")
    require(all(row["precision"] == "float32" and row["batch_size"] == 1 and not row["tf32"] for row in records),
            "plot requires matched F32 batch-1 measurements")
    labels = {"assembly": "Baremetalchat (assembly/PTX)", "torch_eager": "PyTorch eager", "torch_compile": "PyTorch compiled"}
    colors = {"assembly": "#176b87", "torch_eager": "#d07820", "torch_compile": "#7552a3"}
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.3))
    for mode, rows in groups.items():
        if not rows:
            continue
        x = np.array([row["parameters"] / 1e6 for row in rows])
        medians = np.array([row["median_step_ms"] for row in rows])
        lower = np.array([np.percentile(row["step_ms"], 25) for row in rows])
        upper = np.array([np.percentile(row["step_ms"], 75) for row in rows])
        axes[0].plot(x, medians, "o-", color=colors[mode], label=labels[mode], linewidth=2, markersize=5)
        axes[0].fill_between(x, lower, upper, color=colors[mode], alpha=0.13)
        axes[1].plot(x, [row["tokens_per_second"] for row in rows], "o-", color=colors[mode], linewidth=2, markersize=5)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Parameters (millions)")
        ax.grid(True, which="major", alpha=0.22)
        ticks = sorted({round(row["parameters"] / 1e6, 2) for row in groups["assembly"]})
        ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("Training step time · ↓ Lower is better", loc="left", fontsize=9)
    axes[0].set_ylabel("Milliseconds per step")
    axes[1].set_title("Training throughput · ↑ Higher is better", loc="left", fontsize=9)
    axes[1].set_ylabel("Byte tokens per second")
    warmup, samples, repeats = next(iter(counts))
    fig.suptitle(f"Training scale on {records[0]['device']}", x=0.07, ha="left", fontsize=16, fontweight="bold")
    fig.text(0.07, 0.89, f"F32 · batch 1 · context {next(iter(contexts))} bytes · matching model and optimizer", fontsize=10)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.075), ncol=3, frameon=False)
    fig.text(0.07, 0.035, f"Median of {samples} steps × {repeats} runs after {warmup} warmup steps. Shading: interquartile range.\n"
             "Data preparation, compilation, startup and final checkpoint writes excluded.", fontsize=9, color="#444444")
    fig.subplots_adjust(top=0.80, bottom=0.27, left=0.09, right=0.98, wspace=0.30)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, metadata={"Description": "Measured complete training steps; see adjacent benchmark JSON for raw samples."})
    fig.savefig(args.output.with_suffix(".png"), dpi=170)
    plt.close(fig)
    import platform

    result = {"format": "baremetalchat_training_benchmark_v1", "measurements": records,
              "environment": {"python": platform.python_version(), "numpy": np.__version__,
                              "matplotlib": matplotlib.__version__}}
    for name in ("hardware.csv", "cpu.txt", "system.txt", "run.txt"):
        path = args.directory / name
        if path.is_file():
            result["environment"][name] = path.read_text()
    (args.directory / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    with (args.directory / "results.csv").open("w", newline="") as handle:
        columns = ("mode", "depth", "width", "context", "parameters", "median_step_ms", "tokens_per_second", "warmup_steps", "measured_steps", "repeats")
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    print(f"Plot and raw results: {args.directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    command = actions.add_parser("torch", help="benchmark matched Torch forward/backward/AdamW/Muon steps")
    command.add_argument("profile")
    command.add_argument("corpus", type=Path)
    command.add_argument("--steps", type=int, default=12)
    command.add_argument("--warmup", type=int, default=3)
    command.add_argument("--repeats", type=int, default=3)
    command.add_argument("--compile", action="store_true")
    command.add_argument("--checkpoint-check", action="store_true", help="verify against the current fresh K=1 native checkpoints")
    command.add_argument("--revision", default="unknown")
    command.add_argument("--output", type=Path, required=True)
    command = actions.add_parser("assembly", help="summarize completed-step measurements")
    command.add_argument("profile")
    command.add_argument("logs", type=Path, nargs="+")
    command.add_argument("--steps", type=int, required=True)
    command.add_argument("--warmup", type=int, required=True)
    command.add_argument("--revision", default="unknown")
    command.add_argument("--output", type=Path, required=True)
    command = actions.add_parser("plot", help="render the measured training scaling comparison")
    command.add_argument("directory", type=Path)
    command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"torch": run_torch, "assembly": run_assembly, "plot": run_plot}[args.action](args)


if __name__ == "__main__":
    main()
