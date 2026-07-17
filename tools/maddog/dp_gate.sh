#!/bin/bash
# DP compute-correctness gate: single-GPU golden reduced-grad vs SUM of 2 per-rank
# partials (each a masked-plan build folding its 16-microstep subset). Proves the
# data-parallel split is correct (partial0 + partial1 ~= golden, fp-tolerance since
# the fold order differs). Sequential builds on one GPU (compute correctness; the
# parallel exec + in-runtime all-reduce is the next, separately-verified increment).
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH
export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT=/mnt/STORAGE7/sebastian; DEV=${DEV:-2}; PREFIX=nanochat_d24_speedrun_seq2048
cd "$ROOT/minimalgpt_tc" || exit 1
SCHED=tests/benchmark_schedule
PLAN=$SCHED/${PREFIX}_microbatch_plan_i64.bin
EMIT=$SCHED/d24_frontier_reduced_parameter_grads_f32.bin

export BENCHMARK_PREFIX=$PREFIX
export D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 FUSE_RACE=1

build_fused () {   # rebuild the 3-binary fused K=1 runtime against the current plan
  FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=1 \
    D24_INRUNTIME_REDUCE=1 D24_SKIP_REFERENCE_CHECKS=1 \
    bash build/build_test_d24_runtime_plan_skeleton.sh > "$ROOT/dpg_rt.log" 2>&1
  FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=1 \
    D24_ADAMW_RESIDENT_STEPS=1 bash build/build_test_d24_adamw_optimizer.sh > "$ROOT/dpg_ad.log" 2>&1
  FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=1 \
    MUON_RESIDENT_STEPS=1 bash build/build_test_d24_muon_gate_optimizer.sh > "$ROOT/dpg_mu.log" 2>&1
  nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
  nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
  ld build/sys.o build/cuda.o build/test_d24_runtime_plan_skeleton_fusemuon.o \
     build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
     -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/dpg
  ./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
  ./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
  ./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null
}
run_emit () {  # $1 = label; rebuild-run, save the reduced-grad emit
  rm -f "$EMIT"
  build_fused
  grep -aoE "MICRO_SMOKE_ROW=[0-9]+" "$ROOT/dpg_rt.log" | tail -1
  CUDA_VISIBLE_DEVICES=$DEV ./build/dpg > "$ROOT/dpg_run_$1.log" 2>&1 || echo "run $1 EXIT=$?"
  if [ -f "$EMIT" ]; then cp "$EMIT" "$ROOT/dpg_$1.bin"; ls -l "$ROOT/dpg_$1.bin"; else echo "NO EMIT for $1"; fi
}

# base schedule (db=16), pristine plan copy
D24_DEVICE_BATCH_SIZE_OVERRIDE=16 D24_OVERRIDE_TARGET=$PREFIX \
  ./.venv/bin/python tools/gen_benchmark_schedule.py > "$ROOT/dpg_gen.log" 2>&1
cp "$PLAN" "$ROOT/dpg_plan_base.bin"

echo "=== GOLDEN (world=1, full plan) ==="
cp "$ROOT/dpg_plan_base.bin" "$PLAN"; run_emit golden
echo "=== RANK 0/2 (masked) ==="
./.venv/bin/python tools/dp_mask_microbatch_plan.py "$ROOT/dpg_plan_base.bin" "$PLAN" --rank 0 --dp-world 2
run_emit r0
echo "=== RANK 1/2 (masked) ==="
./.venv/bin/python tools/dp_mask_microbatch_plan.py "$ROOT/dpg_plan_base.bin" "$PLAN" --rank 1 --dp-world 2
run_emit r1
# restore base plan
cp "$ROOT/dpg_plan_base.bin" "$PLAN"

echo "=== GATE: partial0 + partial1 vs golden ==="
./.venv/bin/python - "$ROOT/dpg_golden.bin" "$ROOT/dpg_r0.bin" "$ROOT/dpg_r1.bin" <<'PY'
import sys, numpy as np
g=np.fromfile(sys.argv[1],dtype=np.float32)
a=np.fromfile(sys.argv[2],dtype=np.float32)
b=np.fromfile(sys.argv[3],dtype=np.float32)
print("sizes:", g.size, a.size, b.size)
s=a+b
den=np.maximum(np.abs(g),1e-8)
rel=np.abs(s-g)/den
nz=g!=0
print(f"golden nonzero={int(nz.sum())}  L2(sum-golden)/L2(golden)={np.linalg.norm(s-g)/max(np.linalg.norm(g),1e-12):.3e}")
print(f"max abs diff={np.max(np.abs(s-g)):.3e}  max rel (nonzero)={np.max(rel[nz]) if nz.any() else 0:.3e}")
ok = np.linalg.norm(s-g)/max(np.linalg.norm(g),1e-12) < 1e-4
print("DP CORRECTNESS GATE:", "PASS" if ok else "FAIL")
PY
echo "=== DPG_DONE ==="
