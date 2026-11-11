# Hardening

Five fresh audit contexts used 2, 3, 3, 3 and 2 investigation/change attempts.
Nine selected fixes are assembly. Combined acceptance below measures source
`3bd80c0` on Linux/RTX 4080; complete reports and failing controls are retained in
[the validation record](hardening-validation.json).

## Corrected behavior

- Promotion validates matching frontier stream/Muon checkpoint offsets,
  positive aligned F32 spans, readable input extents and disjoint destinations.
- Output paths are checked by name and file identity, including hardlinks and
  symlinks, before truncation. Fixed-width manifest paths require terminators.
- Promotion checks output completion and atomically replaces its training-state
  marker through a complete, closed temporary file. Optional cursors require
  valid records; a missing cursor remains supported.
- CUDA allocation preserves the first non-OOM error while retaining OOM retry
  and optional-cache fallback. Optional graph capture falls back for explicit
  recoverable errors and preserves fatal driver or resource-destruction errors.
- Fatal reporting exits promptly when its summary cannot be written.
- Sampling maps a negative-infinite softmax exponent to zero. Finite inputs
  retain their existing path.
- Startup token probes fit contexts shorter than eight. Value-gate probe tables
  cover 13–16 heads and retain their original bytes for smaller models.

## Combined verification

| Area | Passing checks |
|---|---|
| Driver and promotion failures | 12 allocator, 29 graph and 45 promotion cases |
| CPU suite | 32 tests |
| Complete workflows | Three A8/K3 train, cursor-wrap, checkpoint, promotion and decode/replay workflows |
| Independent training | Five model-size K1 gates and five K3 trajectories |
| Sampling | 28 focused cases against independent stable softmax |
| Regression | Three paired K41 geometries, complete gradients and optimizer images byte-identical |

The five K1 models use context 128 and depths/widths `4/128`, `6/192`, `8/256`,
`12/384` and `16/512`. Fully independent K3 cases are `4/64/S1/A1`,
`4/128/S37/A3`, `8/256/S513/A2`, `8/256/S2048/A1` and `8/256/S512/A8`.
Loss, every gradient tensor, parameters and both optimizer moments pass the
original tolerances. Maximum independent workflow logit error is `2.14577e-6`.

Component checks additionally cover six short/tail/depth-edge K3 cases,
short-context generation, 21 generation-boundary cases, six rejected requests
and 18 sampled complete-model cases. The compiler audit covers 3,772 executions
and 3,556 unique geometries, with all 130,800 integer-table comparisons matching
the independent reference. Compiler acceptance and numerical coverage are
separate scopes.

Real-driver graph checks cover 29 cases. Ten recoverable cases preserve complete
training state. The optional-buffer audit includes eleven injected-OOM cases
and two normal controls across odd/accumulated and long-context models. Faults
were injected at API boundaries, in mock drivers and through syscall tracing;
physical device faults and exhausted VRAM were outside this experiment.

The final marker replacement is atomic. Snapshot files remain separate writes;
power-loss durability and concurrent external filesystem replacement require
further work. Supported launchers serialize their own access.

## Numerical limits

All four newly enabled head counts pass initial-update checks at widths 832,
896, 960 and 1,024. Further strict checks retain two boundaries:

- `4/1024/S129/A1/K3` fails the WTE gradient check. Recomputing step three from
  native step-two state still fails at one coordinate, `[49,0]`: native
  `-0.0005333960`, reference `-0.0005301977`, absolute error `3.198e-6` versus
  allowed `3.051e-6`. This remains unresolved. A separate float64 diagnostic
  confirms that trajectory divergence alone does not explain the discrepancy.
- `6/960/S65/A3/K3` fails the WTE parameter check, with maximum error `5.242e-6`.
  Its native-step-two-seeded final-step comparison passes every original gate.

Production arithmetic and tolerances are unchanged. Initial-update passes do
not establish a full K3 pass for these wider configurations. Complete failures,
per-tensor results and isolated checks are retained in the validation record.
Earlier large-model K41 and accumulation-64 boundaries remain in the
[performance history](performance-history.md). Language quality needs separate
held-out evaluation.

## Performance provenance

All builds, reference work and GPU jobs share one exclusive lock; measurements
use CPUs 0–15. Paired W10/N30/R3 checks retain ninety samples per version and
geometry. Final gradients and complete optimizer images agree byte for byte
after 41 updates.

| 8 layers × width 256 | Before hardening ms/update | Hardened ms/update |
|---|---:|---:|
| S128, A1 | 7.9050 | 7.9043 |
| S2048, A1 | 27.5800 | 27.5254 |
| S512, A8 | 36.2616 | 36.2582 |

These regression checks belong to hardening source `3bd80c0`. The preceding
PyTorch comparison measured `d994d5b`; subsequent performance results are in the
[current scaling report](scaling.md). Original plots, raw samples and every
earlier optimization milestone remain retained.
