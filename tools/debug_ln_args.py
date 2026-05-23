import struct
import numpy as np

# A = k_args[0]
# W = k_args[8]
# B = k_args[16]
# C_out = k_args[24]
# R (seq_len) = k_args[32]
# C (hidden_dim) = k_args[40]
# eps = k_args[48]

# wait, how are we pushing seq_len in asm?
# push qword [seq_len] -> seq_len is a 32-bit int, pushing a qword might read 32 bits of seq_len + 32 bits of garbage!

