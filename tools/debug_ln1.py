import numpy as np

actual = np.fromfile('tests/model/out_debug_ln1.bin', dtype=np.float32)
golden = np.fromfile('tests/model/debug_ln1.bin', dtype=np.float32)

print(f"actual mean: {np.mean(actual)}")
print(f"actual std: {np.std(actual)}")
print(f"golden mean: {np.mean(golden)}")
print(f"golden std: {np.std(golden)}")

a_row = actual[:64]
g_row = golden[:64]
print(f"a_row[:5] = {a_row[:5]}")
print(f"g_row[:5] = {g_row[:5]}")

