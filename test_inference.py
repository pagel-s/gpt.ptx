import numpy as np

golden = np.fromfile('tests/model/golden_logits.bin', dtype=np.float32)
actual = np.fromfile('tests/model/out_logits.bin', dtype=np.float32)

print("golden shape:", golden.shape)
print("actual shape:", actual.shape)

for i in range(10):
    print(f"{golden[i]:.6f} vs {actual[i]:.6f} (diff {abs(golden[i]-actual[i]):.6f})")

print("max abs diff:", np.max(np.abs(golden - actual)))
