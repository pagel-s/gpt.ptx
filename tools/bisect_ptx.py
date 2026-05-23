import subprocess
import re

with open('ptx/kernels.ptx', 'r') as f:
    text = f.read()

parts = re.split(r'(\.visible \.entry )', text)

prefix = parts[0]
kernels = []
for i in range(1, len(parts), 2):
    kernels.append(parts[i] + parts[i+1])

print(f"Total kernels to test: {len(kernels)}")

for i, k in enumerate(kernels):
    test_ptx = prefix + k
    with open('ptx/test_bisect.ptx', 'w') as f:
        f.write(test_ptx)
    
    asm = """%include "sys.inc"
%include "cuda.inc"
extern sys_exit
section .data
    ptx_src incbin "ptx/test_bisect.ptx"
    db 0
section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
section .text
global _start
_start:
    push rbp
    mov rbp, rsp
    and rsp, -16
    xor rdi, rdi
    call cuda_init
    lea rdi, [cu_device]
    xor rsi, rsi
    call cuda_device_get
    lea rdi, [cu_ctx]
    xor rsi, rsi
    mov edx, [cu_device]
    call cuda_ctx_create
    lea rdi, [cu_module]
    lea rsi, [ptx_src]
    call cuda_module_load_data
    mov rax, 231
    mov rdi, 0
    syscall
"""
    with open('build/bisect.asm', 'w') as f:
        f.write(asm)
    
    subprocess.run("nasm -Iasm/ -f elf64 build/bisect.asm -o build/bisect.o", shell=True)
    subprocess.run("ld build/sys.o build/cuda.o build/bisect.o -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/bisect", shell=True)
    res = subprocess.run("./build/bisect", shell=True)
    name = k.split('(')[0].strip()
    if res.returncode != 0:
        print(f"FAILED: {name}")
    else:
        print(f"PASSED: {name}")
