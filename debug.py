import subprocess
import re

res = subprocess.run(["strace", "-e", "trace=write", "./build/infer"], capture_output=True, text=True)
print(res.stderr[-500:])
