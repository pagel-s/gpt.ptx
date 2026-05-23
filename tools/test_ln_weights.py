import numpy as np

actual = np.fromfile('tests/model/out_debug_ln1.bin', dtype=np.float32)

with open('tests/model/tiny_model.bin', 'rb') as f:
    f.read(28) # skip header
    f.read(64*64*4)
    f.read(32*64*4)
    ln1_w = np.frombuffer(f.read(64*4), dtype=np.float32)
    ln1_b = np.frombuffer(f.read(64*4), dtype=np.float32)
    qkv_w = np.frombuffer(f.read(192*64*4), dtype=np.float32)
    qkv_b = np.frombuffer(f.read(192*4), dtype=np.float32)

print("actual row 0:", actual[:10])
print("ln1_w:", ln1_w[:10])
print("ln1_b:", ln1_b[:10])
print("qkv_w:", qkv_w[:10])
print("qkv_b:", qkv_b[:10])
