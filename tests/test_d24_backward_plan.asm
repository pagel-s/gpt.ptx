%include "sys.inc"

extern sys_exit
extern sys_open
extern sys_write
extern sys_close
extern sys_print

%define ROWS 24
%define FIELDS 49
%define ROW_BYTES (FIELDS * 8)
%define LAYER_FIELDS 21
%define LAYER_ROW_BYTES (LAYER_FIELDS * 8)
%define SLOT_FIELDS 5
%define SLOT_ROW_BYTES (SLOT_FIELDS * 8)

%define B_VERSION 0
%define B_REVERSE_ORDINAL 1
%define B_LAYER_IDX 2
%define B_FORWARD_ORDINAL 3
%define B_HAS_VALUE 4
%define B_HAS_PREDECESSOR 5
%define B_Q_TOPOLOGY 6
%define B_GATE_TOPOLOGY 10
%define B_Q_PARAM 13
%define B_GATE_PARAM 17
%define B_Q_SCRATCH 20
%define B_GATE_SCRATCH 24
%define B_Q_ACCUM 27
%define B_GATE_ACCUM 31
%define B_OUTPUT_GRAD_PHYSICAL 45
%define B_INPUT_GRAD_PHYSICAL 46
%define B_RECOMPUTE_MASK 47
%define B_BACKWARD_MASK 48

%define L_HAS_VALUE 2
%define L_Q_TOPOLOGY 3
%define L_GATE_TOPOLOGY 7
%define L_Q_PARAM 11
%define L_GATE_PARAM 15

%define SLOT_PARAM 0
%define SLOT_ACCUM 1
%define SLOT_SCRATCH 2

%define SUMMARY_VALUES 11
%define SUMMARY_BYTES (SUMMARY_VALUES * 8)

section .data
    msg_ok db "D24 backward plan passed", 10
    msg_ok_len equ $ - msg_ok
    msg_fail db "D24 backward plan failed", 10
    msg_fail_len equ $ - msg_fail
    output_file db "tests/benchmark_schedule/d24_backward_plan_summary_i64.bin", 0
    backward_plan incbin "tests/benchmark_schedule/nanochat_d24_speedrun_backward_plan_i64.bin"
    layer_plan incbin "tests/benchmark_schedule/nanochat_d24_speedrun_layer_param_index_i64.bin"
    slot_plan incbin "tests/benchmark_schedule/nanochat_d24_speedrun_device_slot_index_i64.bin"

section .bss
    fd resq 1
    summary resq SUMMARY_VALUES

section .text
global _start

_start:
    mov qword [summary + 0 * 8], ROWS
    mov qword [summary + 1 * 8], FIELDS
    xor r12, r12
    xor r15, r15
.row_loop:
    cmp r12, ROWS
    jge .rows_done
    mov r13, r12
    imul r13, ROW_BYTES
    cmp qword [backward_plan + r13 + B_VERSION * 8], 1
    jne fail
    cmp r12, [backward_plan + r13 + B_REVERSE_ORDINAL * 8]
    jne fail
    mov r14, ROWS - 1
    sub r14, r12
    cmp r14, [backward_plan + r13 + B_LAYER_IDX * 8]
    jne fail
    cmp r14, [backward_plan + r13 + B_FORWARD_ORDINAL * 8]
    jne fail
    test r12, r12
    jne .not_first
    mov [summary + 2 * 8], r14
.not_first:
    cmp r12, ROWS - 1
    jne .not_last
    mov [summary + 3 * 8], r14
.not_last:

    mov r10, r14
    imul r10, LAYER_ROW_BYTES
    mov rax, [layer_plan + r10 + L_HAS_VALUE * 8]
    cmp rax, [backward_plan + r13 + B_HAS_VALUE * 8]
    jne fail
    test rax, rax
    jz .value_done
    inc qword [summary + 4 * 8]
.value_done:
    test r14, r14
    jz .terminal
    cmp qword [backward_plan + r13 + B_HAS_PREDECESSOR * 8], 1
    jne fail
    inc qword [summary + 5 * 8]
    jmp .predecessor_done
.terminal:
    cmp qword [backward_plan + r13 + B_HAS_PREDECESSOR * 8], 0
    jne fail
    inc qword [summary + 6 * 8]
.predecessor_done:

    mov rax, r12
    and rax, 1
    cmp rax, [backward_plan + r13 + B_OUTPUT_GRAD_PHYSICAL * 8]
    jne fail
    xor rax, 1
    cmp rax, [backward_plan + r13 + B_INPUT_GRAD_PHYSICAL * 8]
    jne fail
    inc qword [summary + 7 * 8]
    mov rax, [backward_plan + r13 + B_RECOMPUTE_MASK * 8]
    cmp rax, [backward_plan + r13 + B_BACKWARD_MASK * 8]
    jne fail

    xor rcx, rcx
.parameter_loop:
    cmp rcx, 7
    jge .parameter_done
    mov rax, [backward_plan + r13 + B_Q_TOPOLOGY * 8 + rcx * 8]
    mov rbx, [layer_plan + r10 + L_Q_TOPOLOGY * 8 + rcx * 8]
    cmp rax, rbx
    jne fail
    cmp rax, -1
    je .inactive_parameter
    mov r11, rax
    imul r11, SLOT_ROW_BYTES
    mov rbx, [backward_plan + r13 + B_Q_PARAM * 8 + rcx * 8]
    cmp rbx, [slot_plan + r11 + SLOT_PARAM * 8]
    jne fail
    mov rbx, [backward_plan + r13 + B_Q_SCRATCH * 8 + rcx * 8]
    cmp rbx, [slot_plan + r11 + SLOT_SCRATCH * 8]
    jne fail
    mov rbx, [backward_plan + r13 + B_Q_ACCUM * 8 + rcx * 8]
    cmp rbx, [slot_plan + r11 + SLOT_ACCUM * 8]
    jne fail
    inc qword [summary + 8 * 8]
    jmp .parameter_next
.inactive_parameter:
    cmp qword [backward_plan + r13 + B_Q_PARAM * 8 + rcx * 8], -1
    jne fail
    cmp qword [backward_plan + r13 + B_Q_SCRATCH * 8 + rcx * 8], -1
    jne fail
    cmp qword [backward_plan + r13 + B_Q_ACCUM * 8 + rcx * 8], -1
    jne fail
.parameter_next:
    inc rcx
    jmp .parameter_loop
.parameter_done:
    xor rcx, rcx
.field_loop:
    cmp rcx, FIELDS
    jge .field_done
    mov rax, [backward_plan + r13 + rcx * 8]
    xor r15, rax
    inc rcx
    jmp .field_loop
.field_done:
    inc r12
    jmp .row_loop

.rows_done:
    mov [summary + 9 * 8], r15
    mov qword [summary + 10 * 8], 1
    mov rdi, output_file
    mov rsi, O_WRONLY | O_CREAT | O_TRUNC
    mov rdx, 420
    call sys_open
    test rax, rax
    js fail
    mov [fd], rax
    mov rdi, rax
    lea rsi, [summary]
    mov rdx, SUMMARY_BYTES
    call sys_write
    cmp rax, SUMMARY_BYTES
    jne fail
    mov rdi, [fd]
    call sys_close
    mov rdi, msg_ok
    mov rsi, msg_ok_len
    call sys_print
    xor rdi, rdi
    call sys_exit

fail:
    mov rdi, msg_fail
    mov rsi, msg_fail_len
    call sys_print
    mov rdi, 1
    call sys_exit
