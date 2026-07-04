import os

kernels = [
    {
        'name': 'scalar_mul',
        'inputs': [('tests/golden/scalar_mul_in.bin', 1024 * 4)],
        'outputs': [('tests/golden/scalar_mul_gpu.bin', 1024 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'out_0'),
            ('f32', 2.5),
            ('u32', 1024)
        ],
        'grid': (4, 1, 1),
        'block': (256, 1, 1)
    },
    {
        'name': 'rowwise_add',
        'inputs': [('tests/golden/rowwise_add_A.bin', 32 * 64 * 4),
                   ('tests/golden/rowwise_add_B.bin', 64 * 4)],
        'outputs': [('tests/golden/rowwise_add_gpu.bin', 32 * 64 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'in_1'),
            ('ptr', 'out_0'),
            ('u32', 32),
            ('u32', 64)
        ],
        'grid': (8, 1, 1),
        'block': (256, 1, 1)
    },
    {
        'name': 'reduce_sum',
        'inputs': [('tests/golden/reduce_sum_in.bin', 32 * 64 * 4)],
        'outputs': [('tests/golden/reduce_sum_gpu.bin', 32 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'out_0'),
            ('u32', 32),
            ('u32', 64)
        ],
        'grid': (32, 1, 1),
        'block': (64, 1, 1)
    },
    {
        'name': 'naive_matmul',
        'inputs': [('tests/golden/matmul_A.bin', 16 * 32 * 4),
                   ('tests/golden/matmul_B.bin', 32 * 16 * 4)],
        'outputs': [('tests/golden/matmul_gpu.bin', 16 * 16 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'in_1'),
            ('ptr', 'out_0'),
            ('u32', 16),
            ('u32', 32),
            ('u32', 16)
        ],
        'grid': (1, 1, 1),
        'block': (16, 16, 1)
    },
    {
        'name': 'tiled_matmul_f32',
        'tag': 'tiled_matmul',
        'inputs': [('tests/golden/tiled_matmul_A.bin', 31 * 19 * 4),
                   ('tests/golden/tiled_matmul_B.bin', 19 * 27 * 4)],
        'outputs': [('tests/golden/tiled_matmul_gpu.bin', 31 * 27 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'in_1'),
            ('ptr', 'out_0'),
            ('u32', 31),
            ('u32', 19),
            ('u32', 27)
        ],
        'grid': (2, 2, 1),
        'block': (16, 16, 1)
    },
    {
        'name': 'muon_gram_tiled_f32',
        'tag': 'muon_gram_tall',
        'inputs': [('tests/golden/muon_gram_tall_X.bin', 31 * 19 * 4)],
        'outputs': [('tests/golden/muon_gram_tall_gpu.bin', 19 * 19 * 4)],
        'args': [('ptr', 'in_0'), ('ptr', 'out_0'), ('u32', 31), ('u32', 19), ('u32', 1)],
        'grid': (2, 2, 1),
        'block': (16, 16, 1)
    },
    {
        'name': 'muon_gram_tiled_f32',
        'tag': 'muon_gram_wide',
        'inputs': [('tests/golden/muon_gram_wide_X.bin', 19 * 31 * 4)],
        'outputs': [('tests/golden/muon_gram_wide_gpu.bin', 19 * 19 * 4)],
        'args': [('ptr', 'in_0'), ('ptr', 'out_0'), ('u32', 19), ('u32', 31), ('u32', 0)],
        'grid': (2, 2, 1),
        'block': (16, 16, 1)
    },
    {
        'name': 'layernorm',
        'inputs': [('tests/golden/layernorm_in.bin', 32 * 64 * 4),
                   ('tests/golden/layernorm_w.bin', 64 * 4),
                   ('tests/golden/layernorm_b.bin', 64 * 4)],
        'outputs': [('tests/golden/layernorm_gpu.bin', 32 * 64 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'in_1'),
            ('ptr', 'in_2'),
            ('ptr', 'out_0'),
            ('u32', 32),
            ('u32', 64),
            ('f32', 1e-5)
        ],
        'grid': (32, 1, 1),
        'block': (64, 1, 1)
    },
    {
        'name': 'softmax',
        'inputs': [('tests/golden/softmax_in.bin', 32 * 64 * 4)],
        'outputs': [('tests/golden/softmax_gpu.bin', 32 * 64 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'out_0'),
            ('u32', 32),
            ('u32', 64)
        ],
        'grid': (32, 1, 1),
        'block': (64, 1, 1)
    },
    {
        'name': 'gelu',
        'inputs': [('tests/golden/gelu_in.bin', 32 * 64 * 4)],
        'outputs': [('tests/golden/gelu_gpu.bin', 32 * 64 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'out_0'),
            ('u32', 32 * 64)
        ],
        'grid': (8, 1, 1),
        'block': (256, 1, 1)
    },
    {
        'name': 'residual_add',
        'inputs': [('tests/golden/residual_add_A.bin', 32 * 64 * 4),
                   ('tests/golden/residual_add_B.bin', 32 * 64 * 4)],
        'outputs': [('tests/golden/residual_add_gpu.bin', 32 * 64 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'in_1'),
            ('ptr', 'out_0'),
            ('u32', 32 * 64)
        ],
        'grid': (8, 1, 1),
        'block': (256, 1, 1)
    },
    {
        'name': 'embedding',
        'inputs': [('tests/golden/emb_w_tok.bin', 50257 * 64 * 4),
                   ('tests/golden/emb_w_pos.bin', 1024 * 64 * 4),
                   ('tests/golden/emb_tokens.bin', 32 * 4)],
        'outputs': [('tests/golden/emb_gpu.bin', 32 * 64 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'in_1'),
            ('ptr', 'in_2'),
            ('ptr', 'out_0'),
            ('u32', 32), # seq_len
            ('u32', 64)  # hidden_dim
        ],
        'grid': (32, 1, 1),
        'block': (64, 1, 1)
    },
    {
        'name': 'qkv_split',
        'inputs': [('tests/golden/qkv.bin', 32 * 3 * 64 * 4)],
        'outputs': [('tests/golden/qkv_split_out_0.bin', 4 * 32 * 16 * 4),
                    ('tests/golden/qkv_split_out_1.bin', 4 * 32 * 16 * 4),
                    ('tests/golden/qkv_split_out_2.bin', 4 * 32 * 16 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'out_0'),
            ('ptr', 'out_1'),
            ('ptr', 'out_2'),
            ('u32', 32), # seq_len
            ('u32', 4),  # num_heads
            ('u32', 16)  # head_dim
        ],
        'grid': (4, 32, 1),
        'block': (16, 1, 1)
    },
    {
        'name': 'bmm_qk_trans',
        'inputs': [('tests/golden/Q_out.bin', 4 * 32 * 16 * 4),
                   ('tests/golden/K_out.bin', 4 * 32 * 16 * 4)],
        'outputs': [('tests/golden/bmm_qk_trans_gpu.bin', 4 * 32 * 32 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'in_1'),
            ('ptr', 'out_0'),
            ('u32', 32), # seq_len
            ('u32', 4),  # num_heads
            ('u32', 16)  # head_dim
        ],
        'grid': (4, 32, 1),
        'block': (32, 1, 1)
    },
    {
        'name': 'causal_mask_scale',
        'inputs': [('tests/golden/scores_out.bin', 4 * 32 * 32 * 4)],
        'outputs': [('tests/golden/causal_mask_scale_gpu.bin', 4 * 32 * 32 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'out_0'),
            ('u32', 32), # seq_len
            ('u32', 4),  # num_heads
            ('f32', 1.0 / (16 ** 0.5)) # scale
        ],
        'grid': (4, 32, 1),
        'block': (32, 1, 1)
    },
    {
        'name': 'bmm_sv',
        'inputs': [('tests/golden/attn_probs.bin', 4 * 32 * 32 * 4),
                   ('tests/golden/V_out.bin', 4 * 32 * 16 * 4)],
        'outputs': [('tests/golden/bmm_sv_gpu.bin', 4 * 32 * 16 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'in_1'),
            ('ptr', 'out_0'),
            ('u32', 32), # seq_len
            ('u32', 4),  # num_heads
            ('u32', 16)  # head_dim
        ],
        'grid': (4, 32, 1),
        'block': (16, 1, 1)
    },
    {
        'name': 'transpose_out',
        'inputs': [('tests/golden/attn_out.bin', 4 * 32 * 16 * 4)],
        'outputs': [('tests/golden/transpose_out_gpu.bin', 32 * 64 * 4)],
        'args': [
            ('ptr', 'in_0'),
            ('ptr', 'out_0'),
            ('u32', 32), # seq_len
            ('u32', 4),  # num_heads
            ('u32', 16)  # head_dim
        ],
        'grid': (32, 4, 1),
        'block': (16, 1, 1)
    }
]

asm = """%include "sys.inc"
%include "cuda.inc"

extern sys_exit
extern sys_print
extern sys_open
extern sys_write
extern sys_close
extern print_uint

section .data
    ptx_src incbin "ptx/kernels.ptx"
    db 0
"""

for k in kernels:
    tag = k.get('tag', k['name'])
    asm += f"    {tag}_name db \"{k['name']}\", 0\n"
    for i, inp in enumerate(k['inputs']):
        asm += f"    {tag}_in_{i} incbin \"{inp[0]}\"\n"
    for i, out in enumerate(k['outputs']):
        asm += f"    {tag}_out_{i}_file db \"{out[0]}\", 0\n"

asm += """
section .bss
    cu_device resd 1
    cu_ctx resq 1
    cu_module resq 1
    cu_func resq 1
    kernel_args resq 16
    fd resq 1
    d_ptrs resq 16
    h_out resb 1000000

section .text
global _start

_start:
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
"""

import struct
def float_to_hex(f):
    return hex(struct.unpack('<I', struct.pack('<f', f))[0])

for k in kernels:
    tag = k.get('tag', k['name'])
    asm += f"\n    ;;;;;;;;;;;;;;;;;;;; {tag} ;;;;;;;;;;;;;;;;;;;;\n"
    asm += f"    lea rdi, [cu_func]\n"
    asm += f"    mov rsi, [cu_module]\n"
    asm += f"    lea rdx, [{tag}_name]\n"
    asm += f"    call cuda_module_get_function\n\n"
    
    # Alloc inputs
    for i, inp in enumerate(k['inputs']):
        asm += f"    lea rdi, [d_ptrs + {i*8}]\n"
        asm += f"    mov rsi, {inp[1]}\n"
        asm += f"    call cuda_mem_alloc\n"
        asm += f"    mov rdi, [d_ptrs + {i*8}]\n"
        asm += f"    lea rsi, [{tag}_in_{i}]\n"
        asm += f"    mov rdx, {inp[1]}\n"
        asm += f"    call cuda_memcpy_htod\n"
        
    num_inputs = len(k['inputs'])
    
    # Alloc outputs
    for i, out in enumerate(k['outputs']):
        idx = num_inputs + i
        asm += f"    lea rdi, [d_ptrs + {idx*8}]\n"
        asm += f"    mov rsi, {out[1]}\n"
        asm += f"    call cuda_mem_alloc\n"

    # Setup args
    for i, arg in enumerate(k['args']):
        if arg[0] == 'ptr':
            # find index
            if arg[1].startswith('in_'):
                idx = int(arg[1].split('_')[1])
            else:
                idx = num_inputs + int(arg[1].split('_')[1])
            asm += f"    lea rax, [d_ptrs + {idx*8}]\n"
            asm += f"    mov [kernel_args + {i*8}], rax\n"
        elif arg[0] == 'u32':
            asm += f"    push {arg[1]}\n"
            asm += f"    mov rax, rsp\n"
            asm += f"    mov [kernel_args + {i*8}], rax\n"
        elif arg[0] == 'f32':
            asm += f"    mov eax, {float_to_hex(arg[1])}\n"
            asm += f"    push rax\n"
            asm += f"    mov rax, rsp\n"
            asm += f"    mov [kernel_args + {i*8}], rax\n"

    # Launch
    asm += f"    mov rdi, [cu_func]\n"
    asm += f"    mov rsi, {k['grid'][0]}\n"
    asm += f"    mov rdx, {k['grid'][1]}\n"
    asm += f"    mov rcx, {k['grid'][2]}\n"
    asm += f"    mov r8, {k['block'][0]}\n"
    asm += f"    mov r9, {k['block'][1]}\n"
    asm += f"    push 0\n"
    asm += f"    lea rax, [kernel_args]\n"
    asm += f"    push rax\n"
    asm += f"    push 0\n"
    asm += f"    push 0\n"
    asm += f"    push {k['block'][2]}\n"
    asm += f"    call cuda_launch_kernel\n"
    asm += f"    add rsp, 40\n"
    
    # cleanup value pushes
    num_vals = sum(1 for arg in k['args'] if arg[0] != 'ptr')
    if num_vals > 0:
        asm += f"    add rsp, {num_vals * 8}\n"

    asm += "    call cuda_ctx_synchronize\n"

    # Copy back and save
    for i, out in enumerate(k['outputs']):
        idx = num_inputs + i
        asm += f"    lea rdi, [h_out]\n"
        asm += f"    mov rsi, [d_ptrs + {idx*8}]\n"
        asm += f"    mov rdx, {out[1]}\n"
        asm += f"    call cuda_memcpy_dtoh\n"
        
        asm += f"    mov rdi, {tag}_out_{i}_file\n"
        asm += f"    mov rsi, 577\n"
        asm += f"    mov rdx, 420\n"
        asm += f"    call sys_open\n"
        asm += f"    mov [fd], rax\n"
        asm += f"    mov rdi, [fd]\n"
        asm += f"    lea rsi, [h_out]\n"
        asm += f"    mov rdx, {out[1]}\n"
        asm += f"    mov rax, 1\n"
        asm += f"    syscall\n"
        asm += f"    mov rdi, [fd]\n"
        asm += f"    call sys_close\n"

    # Free memory
    total_ptrs = num_inputs + len(k['outputs'])
    for i in range(total_ptrs):
        asm += f"    mov rdi, [d_ptrs + {i*8}]\n"
        asm += f"    call cuda_mem_free\n"

asm += """
    mov rdi, 0
    call sys_exit
"""

with open('tests/test_all_ptx.asm', 'w') as f:
    f.write(asm)
print("Generated tests/test_all_ptx.asm")
