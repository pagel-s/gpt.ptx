# minimalgpt

A minimal, understandable, end-to-end nanoGPT-like inference runtime built with pure x86-64 assembly and PTX.

## Platform Assumptions
- Linux x86-64
- SysV ABI
- NASM syntax for assembly
- ELF64 binaries
- NVIDIA GPU with PTX JIT through libcuda (`libcuda.so.1`)
- FP32 first

## Philosophy
- Correctness over cleverness
- Simplicity over peak speed
- Inspectability over abstraction
- Incremental vertical slices
- Every new subsystem must come with a runnable test

## Rules ("Pure PTX + x86-64 assembly")
**Allowed in the core runtime:**
- x86-64 assembly (NASM)
- PTX kernels
- CUDA Driver API (called dynamically via `libcuda` from assembly)
- Build/linker/shell scripts

**Forbidden in the core runtime:**
- CUDA C++, C, C++, Rust, Triton
- High-level math libraries (cuBLAS, cuDNN, NCCL, etc.)
- Complex parsers (prefer flat binaries)
- Magic macros (unless they materially reduce duplication)

**Tools:**
Python/PyTorch are allowed ONLY in the `/tools` directory for offline weight exporting and golden test vector generation. They are strictly excluded from the runtime.

## Current Status
- Tiny FP32 inference is implemented and checked against exported reference tensors.
- Training work now has verified loss-gradient, SGD, AdamW, embedding backward,
  matmul backward, layernorm backward, GELU backward, attention backward, and
  tiny MLP, causal-attention, transformer-block, and tied-embedding tiny
  transformer training-step slices.
- The external training target is the `nanochat` Time-to-GPT-2 leaderboard; see `docs/training_roadmap.md`.
# baremetalchat
