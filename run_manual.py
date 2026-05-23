import subprocess, re
with open('ptx/kernels.ptx', 'r') as f: text = f.read()
parts = re.split(r'(\.visible \.entry )', text)
prefix = parts[0]
k = parts[5] + parts[6] # 3rd kernel: 1 is parts[1]+[2], 2 is [3]+[4], 3 is [5]+[6]
with open('ptx/test_bisect.ptx', 'w') as f: f.write(prefix + k)
