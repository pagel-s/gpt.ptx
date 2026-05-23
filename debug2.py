import subprocess
res = subprocess.run(["strace", "-e", "trace=write", "./build/infer"], capture_output=True, text=True)
print(res.stderr[-2000:])
