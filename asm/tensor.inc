; Tensor Abstraction Offsets
%define TENSOR_SIZE 64
%define T_PTR 0
%define T_DTYPE 8
%define T_RANK 12
%define T_SHAPE 16
%define T_STRIDES 32
%define T_LOC 48
%define T_LEN 56

%define DTYPE_FP32 0
%define LOC_HOST 0
%define LOC_DEVICE 1

; Kernel Launch Descriptor Offsets
%define KERNEL_DESC_SIZE 40
%define K_FUNC 0
%define K_GRID_X 8
%define K_GRID_Y 12
%define K_GRID_Z 16
%define K_BLOCK_X 20
%define K_BLOCK_Y 24
%define K_BLOCK_Z 28
%define K_SHARED 32
