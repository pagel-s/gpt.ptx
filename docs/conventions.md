# Coding Conventions

## x86-64 Assembly (NASM)

### Register Usage Policy
- Follow standard SysV AMD64 ABI:
  - Arguments 1-6: `rdi`, `rsi`, `rdx`, `rcx`, `r8`, `r9`
  - Return value: `rax`
  - Callee-saved: `rbx`, `rbp`, `r12`, `r13`, `r14`, `r15`
  - Caller-saved: `rax`, `rcx`, `rdx`, `rdi`, `rsi`, `r8`, `r9`, `r10`, `r11`
- Temporary variables should prefer caller-saved registers to minimize stack pushes/pops unless preserving across calls.

### Stack Alignment Rules
- The stack pointer (`rsp`) MUST be 16-byte aligned before making any external `call` (e.g., to `libcuda` or `libc` if ever used).
- Upon function entry, `push rbp` and `mov rbp, rsp` aligns the stack to 16 bytes (assuming it was 8-byte misaligned by the `call` instruction).

### Symbol Naming
- Global functions: `[module]_[action]`, e.g., `cuda_init`, `tensor_alloc`, `file_read`
- Local labels: `.loop`, `.end`, `.error`
- Constants: UPPER_CASE

### Error Code Conventions
- Functions returning a status use standard Linux syscall conventions or CUDA `CUresult` where applicable.
- Assembly functions should return `0` on success and negative error codes (or specific `CUresult` positive values) on failure.
- Fail-fast: If an error is detected, jump to an error handler that logs the error and exits.

## PTX Kernels

### Kernel Parameter Layout Conventions
- Follow strict FP32 alignment.
- Use explicit `.param` declarations.
- Pointers must be `.u64`.
- Sizes/strides should typically be `.u32` or `.u64` as appropriate.
- Document the exact parameter ABI at the top of every `.ptx` file.

### Formatting
- Comment thread block assumptions at the top.
- Clear indentation for branch targets.
