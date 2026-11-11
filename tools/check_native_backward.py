"""Independent whole-network K=1 gradient check; runs only after native training.

All arithmetic in this reference is float64. The objective is mean causal CE
over every context row, with token-ID WTE/VE gathers, RoPE, QK RMS, local
attention, gated VE, squared ReLU MLPs and residual/x0 transitions. No runtime
intermediates or generated analytic gradients are used. Central differences
at h and h/2 must converge before checkpoint first moments are compared.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import struct

import numpy as np


ROOT = Path("tests/benchmark_schedule")


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def bits_float(bits):
    return float(struct.unpack("<f", struct.pack("<I", int(bits) & 0xFFFFFFFF))[0])


def table(path, width):
    values = np.fromfile(path, dtype="<i8")
    require(values.size % width == 0, f"ragged plan: {path}")
    return values.reshape(-1, width)


def read_values(path, offset, count):
    require(offset >= 0 and count > 0 and offset % 4 == 0, "invalid float slice")
    with Path(path).open("rb") as handle:
        handle.seek(offset)
        data = handle.read(count * 4)
    require(len(data) == count * 4, f"short float read: {path} @ {offset}")
    result = np.frombuffer(data, dtype="<f4").astype(np.float64)
    require(np.isfinite(result).all(), f"nonfinite values: {path} @ {offset}")
    return result


@dataclass
class Parameter:
    label: str
    values: np.ndarray
    gradient: np.ndarray
    category: str


class Reference:
    def __init__(self, profile, corpus, initial_cursor=0):
        self.profile = profile
        self.meta = dict(line.split("=", 1) for line in Path(f"build/native_train_{profile}.meta").read_text().splitlines())
        require(int(self.meta["steps"]) == 1, "gradient recovery requires a fresh K=1 checkpoint")
        require(int(self.meta["train_plan_rows"]) == 1, "this gate requires exactly one real microbatch")
        require(self.meta["forward_bf16"] == self.meta["frontier_bf16"] == "0", "finite differences require f32 native math")
        self.rows = int(self.meta["actual_context_rows"])
        self.dim = int(self.meta["model_dim"])
        self.vocab = int(self.meta["vocab_size"])
        tokens = np.fromfile(corpus, dtype="<i4").astype(np.int64)
        require(tokens.size > 0 and np.all((tokens >= 0) & (tokens < self.vocab)), "invalid corpus token IDs")
        window = tokens[(initial_cursor + np.arange(self.rows + 1)) % tokens.size]
        self.ids, self.targets = window[:-1], window[1:]
        require(np.unique(self.ids).size < self.ids.size, "gate corpus must include repeated token IDs")
        require(np.any(self.ids >= self.rows), "gate corpus must distinguish token IDs from positions")
        self.layers = table(ROOT / f"{profile}_layer_forward_plan_i64.bin", 131)
        self.heads, self.head_dim, self.half = map(int, self.layers[0, [49, 50, 51]])
        require(self.dim == self.heads * self.head_dim and self.head_dim == self.half * 2, "unsupported attention shape")
        self.cos = np.fromfile(ROOT / f"{profile}_rotary_cos_seed_f32.bin", dtype="<f4").astype(np.float64).reshape(-1, self.half)[:self.rows]
        self.sin = np.fromfile(ROOT / f"{profile}_rotary_sin_seed_f32.bin", dtype="<f4").astype(np.float64).reshape(-1, self.half)[:self.rows]
        manifest = (ROOT / f"{profile}_runtime_manifest.bin").read_bytes()
        require(manifest[:8] == b"D24RTMF1", "invalid runtime manifest")

        def entry(index, fallback):
            path = manifest[16 + index * 256:16 + (index + 1) * 256].split(b"\0", 1)[0].decode()
            return Path(path) if path else ROOT / f"{profile}_{fallback}"

        initial = entry(7, "native_initial_parameters_f32.bin")
        schedule = np.fromfile(ROOT / f"{profile}_optimizer_schedule_f32.bin", dtype="<f4").reshape(-1, 10, 7)
        self.parameters = []
        self.ve = {}
        self.inert_gradients = []
        adamw = ROOT / "d24_adamw_optimizer_checkpoint_f32.bin"
        for row in table(ROOT / f"{profile}_adamw_plan_i64.bin", 13):
            kind, layer, count, group = map(int, row[[3, 4, 9, 12]])
            shape = tuple(map(int, row[10:12]))
            values = read_values(initial, int(row[5]), count).reshape(shape)
            beta = float(schedule[0, group, 1])
            require(0 <= beta < 1, "invalid AdamW beta1")
            gradient = read_values(adamw, int(row[7]), count).reshape(shape) / (1.0 - beta)
            if kind in (12, 13, 14):
                self.inert_gradients.append(gradient)
                continue
            category = {0: "wte", 1: "head", 9: "ve", 10: "resid_lambda", 11: "x0_lambda"}.get(kind)
            require(category is not None, f"unsupported AdamW kind {kind}")
            label = f"{category}.{layer}" if kind == 9 else category
            self.parameters.append(Parameter(label, values, gradient, category))
            if kind == 0:
                self.wte = values
            elif kind == 1:
                self.head = values
            elif kind == 9:
                self.ve[layer] = values
            elif kind == 10:
                self.resid = values.ravel()
            elif kind == 11:
                self.x0_lambda = values.ravel()
        stream = table(entry(0, "frontier_parameter_stream_i64.bin"), 11)
        source = entry(1, "frontier_parameter_source_f32.bin")
        muon_plan = table(ROOT / f"{profile}_muon_matrix_plan_i64.bin", 15)
        self.weights = {}
        muon = ROOT / "d24_muon_gate_optimizer_checkpoint_f32.bin"
        for row in stream:
            layer, stage, topology, count = map(int, row[[2, 3, 4, 9]])
            matches = muon_plan[muon_plan[:, 2] == topology]
            require(len(matches) == 1, f"missing Muon row for topology {topology}")
            plan = matches[0]
            require(int(plan[8]) == count, "matrix parameter count mismatch")
            shape = tuple(map(int, plan[10:12]))
            values = read_values(source, int(row[8]), count).reshape(shape)
            beta = float(schedule[0, int(plan[12]), 1])
            require(0 <= beta < 1, "invalid Muon momentum")
            gradient = read_values(muon, int(plan[6]), count).reshape(shape) / (1.0 - beta)
            category = ("q", "k", "v", "attn_out", "mlp_fc", "mlp_proj", "ve_gate")[stage]
            self.parameters.append(Parameter(f"layer{layer}.{category}", values, gradient, category))
            self.weights[layer, stage] = values

    @staticmethod
    def rms(values, epsilon):
        return values / np.sqrt(np.mean(values * values, axis=-1, keepdims=True) + epsilon)

    def loss(self):
        x0 = self.wte[self.ids]
        current = x0.copy()
        normalized = self.rms(current, bits_float(self.layers[0, 30]))
        positions = np.arange(self.rows)
        for row in self.layers:
            layer = int(row[2])
            q, k, v = (normalized @ self.weights[layer, stage].T for stage in (0, 1, 2))

            def rotary(projected):
                shaped = projected.reshape(self.rows, self.heads, self.head_dim)
                first, second = shaped[:, :, :self.half], shaped[:, :, self.half:]
                rotated = np.concatenate((first * self.cos[:, None] + second * self.sin[:, None],
                                          -first * self.sin[:, None] + second * self.cos[:, None]), axis=2)
                return self.rms(rotated, bits_float(row[56])) * bits_float(row[57])

            q, k = rotary(q), rotary(k)
            scores = np.einsum("thd,shd->hts", q, k) * bits_float(row[62])
            distance = positions[:, None] - positions[None, :]
            allowed = (distance >= 0) & (distance <= int(row[4]))
            scores[:, ~allowed] = -np.inf
            probabilities = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
            probabilities /= probabilities.sum(axis=-1, keepdims=True)
            v = v.reshape(self.rows, self.heads, self.head_dim)
            if int(row[5]):
                gate_logits = normalized[:, :int(row[45])] @ self.weights[layer, 6].T
                gate = bits_float(row[48]) / (1.0 + np.exp(-gate_logits))
                v = v + gate[:, :, None] * self.ve[layer][self.ids].reshape(v.shape)
            attention = np.einsum("hts,shd->thd", probabilities, v).reshape(self.rows, self.dim)
            first_residual = current + attention @ self.weights[layer, 3].T
            fc = self.rms(first_residual, bits_float(row[95])) @ self.weights[layer, 4].T
            residual = first_residual + np.maximum(fc, 0.0) ** 2 @ self.weights[layer, 5].T
            if int(row[114]):
                index = int(row[118])
                current = self.resid[index] * residual + self.x0_lambda[index] * x0
                normalized = self.rms(current, bits_float(row[129]))
        logits = residual @ self.head.T
        maximum = logits.max(axis=1)
        loss = maximum + np.log(np.exp(logits - maximum[:, None]).sum(axis=1)) - logits[np.arange(self.rows), self.targets]
        return float(loss.mean())


def finite_difference(model, parameter, direction, step):
    original = parameter.values.copy()
    try:
        parameter.values[:] = original + step * direction
        plus = model.loss()
        parameter.values[:] = original - step * direction
        minus = model.loss()
        return (plus - minus) / (2 * step)
    finally:
        parameter.values[:] = original


def compare_probe(model, parameter, direction, name, rtol):
    step = 2e-4
    coarse = finite_difference(model, parameter, direction, step)
    fine = finite_difference(model, parameter, direction, step / 2)
    # Reject probes near nonsmooth ReLU boundaries or with cancellation noise.
    uncertainty = abs(coarse - fine)
    for _ in range(5):
        if uncertainty <= 2e-4 * abs(fine) + 2e-10:
            break
        step /= 2
        coarse = fine
        fine = finite_difference(model, parameter, direction, step / 2)
        uncertainty = abs(coarse - fine)
    require(uncertainty <= 2e-4 * abs(fine) + 2e-10,
            f"unstable finite difference {parameter.label}/{name}: {coarse} vs {fine}")
    expected = (4 * fine - coarse) / 3
    observed = float(np.sum(parameter.gradient * direction))
    require(np.isfinite(observed), f"nonfinite recovered gradient: {parameter.label}")
    # Sign is checked separately; an absolute tolerance cannot forgive it.
    if abs(expected) > max(8 * uncertainty, 1e-9):
        require(expected * observed > 0, f"gradient sign mismatch {parameter.label}/{name}: expected={expected:.9g} observed={observed:.9g}")
    error = abs(expected - observed)
    tolerance = rtol * max(abs(expected), abs(observed)) + 2e-9
    require(error <= tolerance,
            f"gradient mismatch {parameter.label}/{name}: expected={expected:.9g} observed={observed:.9g} error={error:.3g} tolerance={tolerance:.3g}")
    return {"parameter": parameter.label, "probe": name, "reference": expected,
            "native": observed, "absolute_error": error, "fd_uncertainty": uncertainty, "step": step}


def check(profile, corpus, cursor=0, rtol=0.002, output=None):
    model = Reference(profile, corpus, cursor)
    receipt = (ROOT / "d24_native_checkpoint_receipt.bin").read_bytes()
    require(len(receipt) == 312 and receipt[:8] == b"BMCNAT01", "missing completed native checkpoint receipt")
    require(struct.unpack_from("<q", receipt, 8)[0] == 1 and receipt[16:272] == profile.encode().ljust(256, b"\0"),
            "checkpoint receipt must identify this profile and exactly one completed step")
    record = (ROOT / "d24_train_ce_loss_mean.bin").read_bytes()
    require(len(record) == 32 and record[:8] == b"D24CELOS", "missing native CE record")
    require(struct.unpack_from("<q", record, 16)[0] == model.rows, "native CE token count mismatch")
    native_ce = struct.unpack_from("<f", record, 24)[0]
    reference_ce = model.loss()
    require(np.isfinite(native_ce) and abs(native_ce - reference_ce) <= 2e-5 * max(1, abs(reference_ce)),
            f"whole-network CE mismatch: native={native_ce:.10g}, reference={reference_ce:.10g}")
    print(f"{profile}: whole-network CE native={native_ce:.10g} float64_reference={reference_ce:.10g}", flush=True)
    require(all(np.all(g == 0) for g in model.inert_gradients), "unused AdamW parameter received gradients")
    probes = []
    rng = np.random.default_rng(607)
    for parameter in model.parameters:
        first_probe = len(probes)
        if parameter.category in ("wte", "ve"):
            unseen = np.setdiff1d(np.arange(model.vocab), model.ids)
            require(np.all(parameter.gradient[unseen] == 0), f"{parameter.label}: token IDs absent from inputs received gradients")
        # Deterministic full-array directions test the chain rule even if the
        # native implementation incorrectly emits an entirely zero gradient.
        for index in range(2):
            direction = rng.choice([-1.0, 1.0], size=parameter.values.shape)
            probes.append(compare_probe(model, parameter, direction, f"rademacher{index}", rtol))
        # An individual coordinate checks layout and the largest native update;
        # selecting it does not replace the independent full-array probes.
        direction = np.zeros_like(parameter.values)
        coordinate = tuple(int(index) for index in np.unravel_index(np.argmax(np.abs(parameter.gradient)), direction.shape))
        direction[coordinate] = 1.0
        probes.append(compare_probe(model, parameter, direction, "coordinate" + str(coordinate), rtol))
        require(any(abs(probe["reference"]) > 1e-8 for probe in probes[first_probe:]),
                f"{parameter.label}: no independently measurable gradient; this tensor was not meaningfully tested")
        print(f"{parameter.label}: two directional derivatives and coordinate {coordinate} verified", flush=True)
    result = {"profile": profile, "native_ce": native_ce, "reference_ce": reference_ce,
              "relative_tolerance": rtol, "parameters": len(model.parameters), "probes": probes}
    if output:
        Path(output).write_text(json.dumps(result, indent=2) + "\n")
    print(f"NATIVE BACKWARD VERIFIED: {len(probes)} independent finite-difference probes across {len(model.parameters)} parameter tensors.")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile")
    parser.add_argument("corpus", type=Path, help="the exact flat i32 corpus used for fresh K=1 training")
    parser.add_argument("--initial-cursor", type=int, default=0)
    parser.add_argument("--rtol", type=float, default=0.002)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    check(args.profile, args.corpus, args.initial_cursor, args.rtol, args.json)
