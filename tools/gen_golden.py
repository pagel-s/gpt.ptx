import torch
import struct
import os

def save_tensor(t, filename):
    with open(filename, 'wb') as f:
        f.write(t.cpu().numpy().tobytes())

os.makedirs('tests/golden', exist_ok=True)

# 1. vector copy
N = 1024
A = torch.randn(N, dtype=torch.float32)
save_tensor(A, 'tests/golden/vec_copy_in.bin')
save_tensor(A, 'tests/golden/vec_copy_out.bin')

# 2. scalar multiply
A = torch.randn(N, dtype=torch.float32)
alpha = 2.5
B = A * alpha
save_tensor(A, 'tests/golden/scalar_mul_in.bin')
save_tensor(B, 'tests/golden/scalar_mul_out.bin')

# 3. rowwise add
R, C = 32, 64
A = torch.randn(R, C, dtype=torch.float32)
B = torch.randn(C, dtype=torch.float32)
C_out = A + B.unsqueeze(0)
save_tensor(A, 'tests/golden/rowwise_add_A.bin')
save_tensor(B, 'tests/golden/rowwise_add_B.bin')
save_tensor(C_out, 'tests/golden/rowwise_add_C.bin')

# 4. reduction sum (row-wise)
A = torch.randn(R, C, dtype=torch.float32)
B = A.sum(dim=1)
save_tensor(A, 'tests/golden/reduce_sum_in.bin')
save_tensor(B, 'tests/golden/reduce_sum_out.bin')

# 5. naive matmul
M, K, N_mat = 16, 32, 16
A = torch.randn(M, K, dtype=torch.float32)
B = torch.randn(K, N_mat, dtype=torch.float32)
C_out = A @ B
save_tensor(A, 'tests/golden/matmul_A.bin')
save_tensor(B, 'tests/golden/matmul_B.bin')
save_tensor(C_out, 'tests/golden/matmul_C.bin')

# 6. layernorm forward
A = torch.randn(R, C, dtype=torch.float32)
weight = torch.randn(C, dtype=torch.float32)
bias = torch.randn(C, dtype=torch.float32)
eps = 1e-5
C_out = torch.nn.functional.layer_norm(A, (C,), weight, bias, eps)
save_tensor(A, 'tests/golden/layernorm_in.bin')
save_tensor(weight, 'tests/golden/layernorm_w.bin')
save_tensor(bias, 'tests/golden/layernorm_b.bin')
save_tensor(C_out, 'tests/golden/layernorm_out.bin')

# 7. softmax forward
A = torch.randn(R, C, dtype=torch.float32)
C_out = torch.nn.functional.softmax(A, dim=-1)
save_tensor(A, 'tests/golden/softmax_in.bin')
save_tensor(C_out, 'tests/golden/softmax_out.bin')

# 8. GELU forward
A = torch.randn(R, C, dtype=torch.float32)
C_out = torch.nn.functional.gelu(A, approximate='tanh')
save_tensor(A, 'tests/golden/gelu_in.bin')
save_tensor(C_out, 'tests/golden/gelu_out.bin')

# 9. residual add
A = torch.randn(R, C, dtype=torch.float32)
B = torch.randn(R, C, dtype=torch.float32)
C_out = A + B
save_tensor(A, 'tests/golden/residual_add_A.bin')
save_tensor(B, 'tests/golden/residual_add_B.bin')
save_tensor(C_out, 'tests/golden/residual_add_C.bin')

print("Golden vectors generated.")

# 10. embeddings
vocab_size = 50257
max_seq_len = 1024
seq_len = 32
hidden_dim = 64
w_tok = torch.randn(vocab_size, hidden_dim, dtype=torch.float32)
w_pos = torch.randn(max_seq_len, hidden_dim, dtype=torch.float32)
tokens = torch.randint(0, vocab_size, (seq_len,), dtype=torch.int32)

tok_emb = w_tok[tokens.to(torch.long)] # [seq_len, hidden_dim]
pos_emb = w_pos[:seq_len] # [seq_len, hidden_dim]
out = tok_emb + pos_emb

save_tensor(w_tok, 'tests/golden/emb_w_tok.bin')
save_tensor(w_pos, 'tests/golden/emb_w_pos.bin')
with open('tests/golden/emb_tokens.bin', 'wb') as f:
    f.write(tokens.numpy().tobytes())
save_tensor(out, 'tests/golden/emb_out.bin')

print("Golden vectors generated for embeddings.")

# Shared-memory tiled matmul with non-multiple dimensions.
M_tiled, K_tiled, N_tiled = 31, 19, 27
tiled_a = torch.randn(M_tiled, K_tiled, dtype=torch.float32)
tiled_b = torch.randn(K_tiled, N_tiled, dtype=torch.float32)
tiled_out = tiled_a @ tiled_b
save_tensor(tiled_a, 'tests/golden/tiled_matmul_A.bin')
save_tensor(tiled_b, 'tests/golden/tiled_matmul_B.bin')
save_tensor(tiled_out, 'tests/golden/tiled_matmul_out.bin')

gram_tall = torch.randn(31, 19, dtype=torch.float32)
gram_wide = torch.randn(19, 31, dtype=torch.float32)
save_tensor(gram_tall, 'tests/golden/muon_gram_tall_X.bin')
save_tensor(gram_tall.T @ gram_tall, 'tests/golden/muon_gram_tall_out.bin')
save_tensor(gram_wide, 'tests/golden/muon_gram_wide_X.bin')
save_tensor(gram_wide @ gram_wide.T, 'tests/golden/muon_gram_wide_out.bin')

# 11. qkv_split
seq_len = 32
hidden_dim = 64
num_heads = 4
head_dim = hidden_dim // num_heads

qkv = torch.randn(seq_len, 3 * hidden_dim, dtype=torch.float32)
# QKV format: [seq_len, 3, num_heads, head_dim] -> we want Q, K, V as [num_heads, seq_len, head_dim]
qkv_reshaped = qkv.view(seq_len, 3, num_heads, head_dim)
Q = qkv_reshaped[:, 0, :, :].permute(1, 0, 2).contiguous() # [num_heads, seq_len, head_dim]
K = qkv_reshaped[:, 1, :, :].permute(1, 0, 2).contiguous()
V = qkv_reshaped[:, 2, :, :].permute(1, 0, 2).contiguous()

save_tensor(qkv, 'tests/golden/qkv.bin')
save_tensor(Q, 'tests/golden/Q_out.bin')
save_tensor(K, 'tests/golden/K_out.bin')
save_tensor(V, 'tests/golden/V_out.bin')

# 12. bmm_qk_trans
# Q @ K^T
# Q: [num_heads, seq_len, head_dim]
# K: [num_heads, seq_len, head_dim]
# Out: [num_heads, seq_len, seq_len]
scores = torch.bmm(Q, K.transpose(1, 2)).contiguous()
save_tensor(scores, 'tests/golden/scores_out.bin')

# 13. causal_mask_scale
# scale = 1.0 / sqrt(head_dim)
scale = 1.0 / (head_dim ** 0.5)
scaled_scores = scores * scale
# mask
mask = torch.tril(torch.ones(seq_len, seq_len)).view(1, seq_len, seq_len)
masked_scores = scaled_scores.masked_fill(mask == 0, float('-inf'))
save_tensor(masked_scores, 'tests/golden/masked_scores_out.bin')

# 14. softmax (we can just use the existing softmax on masked_scores)
attn_probs = torch.nn.functional.softmax(masked_scores, dim=-1)
save_tensor(attn_probs, 'tests/golden/attn_probs.bin')

# 15. bmm_sv
# Scores @ V
# Scores: [num_heads, seq_len, seq_len]
# V: [num_heads, seq_len, head_dim]
# Out: [num_heads, seq_len, head_dim]
attn_out = torch.bmm(attn_probs, V).contiguous()
save_tensor(attn_out, 'tests/golden/attn_out.bin')

# 16. transpose_out
# Input: [num_heads, seq_len, head_dim]
# Output: [seq_len, hidden_dim]
final_out = attn_out.permute(1, 0, 2).reshape(seq_len, hidden_dim).contiguous()
save_tensor(final_out, 'tests/golden/final_out.bin')

print("Golden vectors generated for attention internals.")
