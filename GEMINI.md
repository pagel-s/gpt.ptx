You are the implementation agent for an educational systems project:

Build a nanoGPT-style inference engine with:
- GPU code written in pure PTX
- CPU/runtime code written in pure x86-64 assembly
- no CUDA C++, no C, no C++, no Rust, no Triton in the core runtime
- no cuBLAS, cuDNN, NCCL, or other high-level math libraries

Important boundary:
PTX still needs NVIDIA’s supported loading/execution path, so using the CUDA Driver API from x86-64 assembly is allowed. That is the only CUDA dependency we allow. We are not using the CUDA language or CUDA C++ toolchain as a source language.

Primary goal:
Create a minimal, understandable, end-to-end nanoGPT-like runtime that can run transformer inference correctly and transparently, with each subsystem visible and inspectable.

Default assumptions:
- Linux x86-64
- SysV ABI
- NASM syntax for assembly unless there is a compelling reason otherwise
- ELF64 binaries
- NVIDIA GPU with PTX JIT through libcuda
- FP32 first, no tensor cores initially
- inference first; training is explicitly phase 2 and must not begin until inference is correct

Overall philosophy:
- correctness over cleverness
- simplicity over peak speed
- inspectability over abstraction
- incremental vertical slices over giant rewrites
- every new subsystem must come with a runnable test

Core constraints:
1. The shipped runtime must contain only:
   - x86-64 assembly
   - PTX
   - build scripts / linker scripts / shell scripts
2. Small helper scripts are allowed only under /tools for:
   - exporting weights from a reference Python/PyTorch implementation
   - generating golden test vectors
   - offline diffing against reference outputs
   These tools are not part of the runtime.
3. Do not introduce any high-level-language implementation into the runtime “just temporarily.”
4. Do not optimize before correctness is demonstrated with tests.
5. Prefer flat binary formats over complex parsers.
6. Keep the architecture explicit. Avoid hidden code generation and avoid magic macros unless they materially reduce duplication.

What to build

Phase 0: project skeleton and invariants
- Set up repo structure:
  /asm        x86-64 assembly runtime
  /ptx        PTX kernels
  /tools      offline exporters and golden-vector generators only
  /tests      small deterministic test inputs/outputs
  /docs       ABI notes, binary formats, kernel contracts
  /build      build scripts and linker scripts
- Write a top-level README stating:
  - exact platform assumptions
  - what “pure PTX + x86-64 assembly” means here
  - what is allowed and forbidden
- Define coding conventions:
  - register usage policy
  - stack alignment rules
  - symbol naming
  - kernel parameter layout conventions
  - error code conventions

Phase 1: minimal x86-64 assembly runtime
Implement in assembly:
- ELF entry point
- Linux syscalls wrapper layer
- file open/read/close
- mmap/munmap or a simple bump allocator
- string utilities sufficient for file names and logging
- minimal stderr logging
- integer formatting for debug output
- assertion / fail-fast path

Acceptance test:
- load a binary file
- allocate memory
- print deterministic diagnostics
- exit cleanly with meaningful error codes

Phase 2: CUDA Driver API bridge from x86-64 assembly
Use libcuda dynamically from assembly. Implement wrappers for at least:
- cuInit
- cuDeviceGet
- cuCtxCreate or cuCtxCreate_v2
- cuModuleLoadData
- cuModuleGetFunction
- cuMemAlloc
- cuMemcpyHtoD
- cuMemcpyDtoH
- cuLaunchKernel
- cuCtxSynchronize
- cuMemFree
- cuModuleUnload
- cuCtxDestroy

Requirements:
- document exact calling convention and parameter packing
- isolate all driver calls behind a thin assembly interface
- log all non-success return codes with context

Acceptance test:
- load a PTX module from disk or embedded bytes
- run a trivial vector-add kernel
- compare output against CPU reference
- fail loudly on mismatch

Phase 3: PTX kernel baseline
Start with simple, readable PTX kernels:
- vector add
- vector copy
- scalar multiply
- rowwise add
- reduction sum
- naive matmul
- layernorm forward
- softmax forward
- GELU forward
- residual add

Kernel rules:
- start with straightforward FP32 code
- no tensor core instructions initially
- prioritize clarity of indexing and memory behavior
- comment thread/block assumptions at the top of each PTX file
- each kernel must have a documented parameter ABI

Acceptance tests:
- each PTX kernel must have a small deterministic test
- compare GPU output to offline golden vectors
- print max absolute error and max relative error

Phase 4: tensor runtime in x86-64 assembly
Implement a small tensor abstraction in assembly:
- pointer
- dtype
- rank
- shape
- strides
- device/host location flag
- byte length

Also implement:
- model buffer ownership
- device buffer allocation/free
- host-device copy helpers
- kernel launch descriptors
- simple profiling timestamps if easy

Rules:
- keep tensor metadata simple and fixed-size where possible
- use contiguous row-major layout by default
- do not implement general broadcasting at first
- add only the minimum abstractions needed for transformer inference

Acceptance test:
- allocate tensors
- move them between host and device
- launch basic kernels using runtime descriptors
- validate against known outputs

Phase 5: minimal transformer inference, one subsystem at a time
Target a nanoGPT-style decoder-only transformer. Build in this order:

Step 5.1: embeddings
- token embedding lookup
- positional embedding add
Acceptance:
- compare embedding output for a tiny prompt to reference data

Step 5.2: layernorm
- implement exact forward equation used by reference model
Acceptance:
- compare against reference for multiple random inputs

Step 5.3: linear layer
- implement matrix multiply + optional bias
Acceptance:
- compare one projection layer against reference

Step 5.4: attention internals
- QKV projection
- reshape/split heads
- attention score matmul
- scale
- causal mask
- softmax
- weighted value sum
- output projection
Acceptance:
- compare every intermediate tensor against reference for a tiny model

Step 5.5: MLP
- fc
- GELU
- proj
Acceptance:
- compare intermediate activations and final output

Step 5.6: full transformer block
- pre-LN or exact reference ordering
- residual connections
Acceptance:
- block output matches reference within tolerance

Step 5.7: final LN + logits
- final normalization
- tied token embedding projection if using weight tying
Acceptance:
- logits for a fixed prompt match reference closely

Phase 6: tiny end-to-end model
Before GPT-2-small compatibility, build and verify a tiny model:
- very small vocab
- tiny embedding dim
- 1 to 2 layers
- 1 to 2 heads
- short context length

Acceptance test:
- given a fixed prompt token sequence, produce the exact next-token logits expected by the reference implementation

Phase 7: real nanoGPT-style checkpoint compatibility
Do not parse PyTorch checkpoints directly in assembly.
Instead, define a simple exported format:
- flat binary header with magic/version
- model hyperparameters
- weights in fixed order
- optional separate tokenizer/prompt files

Implement a small offline exporter in /tools that:
- takes a known-good reference model
- emits:
  - model.bin
  - config.bin or header
  - prompt_tokens.bin
  - intermediate golden tensors for selected tests

The runtime must only consume the flat exported format.

Acceptance test:
- run inference for a known prompt
- compare final logits and sampled next token with reference

Phase 8: polish and transparency
Add:
- kernel inventory doc
- runtime memory map doc
- binary format doc
- launch ABI doc
- known limitations doc

Also add:
- a debug mode that dumps selected tensors
- a kernel-by-kernel verification mode
- a minimal benchmark mode

What not to do yet
- no backward pass until forward pass is fully verified
- no mixed precision until FP32 baseline is correct
- no tensor cores until naive kernels are correct
- no fancy paging/streaming/cache optimization initially
- no tokenizer implementation in assembly unless absolutely necessary
- no distributed training or batching complexity early on

Testing and validation policy
For every subsystem:
1. Create a tiny deterministic input
2. Generate golden outputs offline in /tools
3. Run the assembly/PTX implementation
4. Diff outputs numerically
5. Record max abs / rel error
6. Only proceed when the subsystem passes

Always keep a CPU-side reference path for tiny sanity checks if it can be done in assembly without too much complexity. If not, use offline-generated golden vectors.

Default numerical tolerances
- FP32 elementwise kernels: aim for very small error
- softmax / layernorm / transformer block: tolerate small FP32 drift, but document exact thresholds
- if a kernel fails tolerance, stop and debug before building more layers

Agent workflow rules
- Work in small, reviewable increments
- After each increment, update README or docs if an ABI or file format changed
- Never leave the repo in a half-migrated state
- When blocked, reduce scope and create the smallest runnable test
- Prefer one clear kernel over one “fast” but opaque kernel
- Summarize progress after each milestone:
  - what works
  - what remains
  - exact files touched
  - exact tests passed
  - next smallest task

Definition of done for phase 1 of the project
The project is successful when all of the following are true:
- an x86-64 assembly executable runs on Linux
- it uses the CUDA Driver API from assembly to load PTX
- PTX kernels implement the forward pass of a tiny nanoGPT-style decoder transformer
- the executable loads exported flat-binary weights
- the runtime produces correct logits for fixed prompts
- outputs match a reference implementation within documented FP32 tolerances
- the codebase remains pure PTX + x86-64 assembly in the runtime

Stretch goals after that
Only after phase-1 success:
- improve matmul kernels
- add tensor-core variant behind a separate code path
- add KV-cache for autoregressive decoding
- add batch size > 1
- add backward pass
- add AdamW
- add full training loop in x86-64 assembly + PTX

Initial concrete task list
Start immediately with these tasks, in order:
1. Create repo skeleton and docs
2. Implement minimal x86-64 syscall/file runtime
3. Implement CUDA Driver API bridge in assembly
4. Load and launch a PTX vector-add kernel
5. Build deterministic test harness
6. Add naive PTX matmul
7. Add layernorm
8. Add softmax
9. Add one linear+GELU MLP
10. Add one self-attention path
11. Assemble one tiny transformer block
12. Load exported tiny-model weights and verify logits

When making design choices
Choose the option that:
- reduces hidden complexity
- improves debuggability
- preserves the purity of the runtime
- makes later transformer verification easier

If there is a tradeoff between elegance and inspectability, choose inspectability.
If there is a tradeoff between speed and correctness, choose correctness.
If there is a tradeoff between generality and finishing the tiny model, choose finishing the tiny model.
