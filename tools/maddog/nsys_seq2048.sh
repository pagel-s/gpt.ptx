#!/bin/bash
# nsys the standalone seq2048 RACE runtime step and dump a kernel ranking.
# Same binary as tools/maddog/run_seq2048.sh, so its numbers are comparable.
#   OUT=prof_x DEV=1 bash tools/maddog/nsys_seq2048.sh
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH

PREFIX=${PREFIX:-nanochat_d24_speedrun_seq2048}
DEV=${DEV:-1}
OUT=${OUT:-prof_seq2048}

echo "=== building $PREFIX RACE runtime ==="
BENCHMARK_PREFIX=$PREFIX \
FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_RACE=1 \
D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 D24_INRUNTIME_REDUCE=1 D24_LEAN=1 \
  bash build/build_test_d24_runtime_plan_skeleton.sh > "${OUT}_build.log" 2>&1

nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
nasm -Iasm/ -f elf64 tools/maddog/fuse_stub.asm -o build/fuse_stub.o
ld build/sys.o build/cuda.o \
   build/test_d24_runtime_plan_skeleton_fusemuon.o build/fuse_stub.o \
   -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/nsys_runtime

BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
BENCHMARK_PREFIX=$PREFIX ./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null

echo "=== nsys profile -> $OUT ==="
rm -f "$OUT.nsys-rep" "$OUT.sqlite"
CUDA_VISIBLE_DEVICES=$DEV nsys profile --trace=cuda --force-overwrite=true \
  -o "$OUT" ./build/nsys_runtime > "${OUT}_run.log" 2>&1
nsys export --type sqlite --force-overwrite=true -o "$OUT.sqlite" "$OUT.nsys-rep" >/dev/null 2>&1

./.venv/bin/python - "$OUT.sqlite" <<'PY'
import sqlite3, sys
c = sqlite3.connect(sys.argv[1])
busy = list(c.execute('select sum(k.[end]-k.start)/1e9 from CUPTI_ACTIVITY_KIND_KERNEL k'))[0][0]
span = list(c.execute('select (max(k.[end])-min(k.start))/1e9 from CUPTI_ACTIVITY_KIND_KERNEL k'))[0][0]
print(f"kernel span {span:.2f}s   GPU busy (sum) {busy:.2f}s")
print(f"{'kernel':46} {'total':>8} {'calls':>8} {'us/call':>9}")
for name, t, n, a in c.execute(
        'select s.value, sum(k.[end]-k.start)/1e9, count(*), avg(k.[end]-k.start)/1e3 '
        'from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on k.demangledName=s.id '
        'group by s.value order by 2 desc limit 20'):
    print(f"{name[:46]:46} {t:7.2f}s {n:8,} {a:9.1f}")
PY
