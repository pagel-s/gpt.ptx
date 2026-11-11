#!/bin/bash
# FUSE_PROFILE phase split of one fused K-loop step: P<F|A|M> lines give
# forward+backward+reduce / AdamW / Muon+promote in ns.
#
# bench_d24_kloop.sh sends the binary's stdout to /dev/null, so the marks are
# lost there. This builds the same K=1 fused binary and runs it directly.
set -e
export PATH=/mnt/STORAGE7/sebastian/local/bin:$PATH

PREFIX=${PREFIX:-nanochat_d24_speedrun_seq2048}
DEV=${DEV:-1}
K=${K:-1}   # K>=2 separates per-step cost from one-time optimizer-state init
export BENCHMARK_PREFIX=$PREFIX
# reuse = fast startup but must be OFF to match dp_profile.sh (no-reuse) for a fair per-step
# comparison (the PS step-delta mark cancels the one-time no-reuse regen anyway).
export D24_REUSE_D24_RUNTIME=${D24_REUSE_D24_RUNTIME-1} D24_REUSE_D24_GRADIENTS=${D24_REUSE_D24_GRADIENTS-1}
export D24_FORWARD_BF16=1 D24_FRONTIER_BF16=1 FUSE_RACE=1 FUSE_PROFILE=1

echo "=== building fused K=1 with FUSE_PROFILE ==="
FUSE_MUON_BUILD=1 FUSE_ADAMW_CHAIN=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  D24_INRUNTIME_REDUCE=1 D24_LEAN=1 D24_SKIP_REFERENCE_CHECKS=1 \
  bash build/build_test_d24_runtime_plan_skeleton.sh > prof_phase_rt.log 2>&1
FUSE_ADAMW_CHAIN_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  D24_ADAMW_RESIDENT_STEPS=1 \
  bash build/build_test_d24_adamw_optimizer.sh > prof_phase_adamw.log 2>&1
FUSE_MUON_BUILD=1 FUSE_KLOOP=1 FUSE_KLOOP_STEPS=$K \
  MUON_RESIDENT_STEPS=1 \
  bash build/build_test_d24_muon_gate_optimizer.sh > prof_phase_muon.log 2>&1

nasm -Iasm/ -f elf64 asm/sys.asm -o build/sys.o
nasm -Iasm/ -f elf64 asm/cuda.asm -o build/cuda.o
ld build/sys.o build/cuda.o \
  build/test_d24_runtime_plan_skeleton_fusemuon.o \
  build/test_d24_adamw_optimizer.o build/test_d24_muon_gate_optimizer.o \
  -lcuda -dynamic-linker /lib64/ld-linux-x86-64.so.2 -o build/prof_kloop

./.venv/bin/python tools/gen_d24_runtime_manifest.py >/dev/null
./.venv/bin/python tools/gen_d24_dataloader_manifest.py >/dev/null
./.venv/bin/python tools/gen_d24_generation_manifest.py >/dev/null

echo "=== running (phase marks on stdout) ==="
start=$(date +%s.%N)
CUDA_VISIBLE_DEVICES=$DEV ./build/prof_kloop > prof_kloop_out.log 2>&1
end=$(date +%s.%N)
echo "wall: $(echo "$end - $start" | bc)s"

echo "=== phase marks ==="
grep -aE "^P" prof_kloop_out.log | sort | uniq -c | head -20
echo "=== per-step phase marks ==="
grep -aE "^P[A-Za-z] " prof_kloop_out.log | awk '{printf "%s  %.3fs\n", $1, $2/1e9}'
cat <<'LEGEND'
  Pp pass start        Pw fwd+head done      Pb pass end (last microstep)
  Pm grad means scaled + written             Pa anchor merge (+emit, final step)
  PF fwd/bwd/reduce tail                     PR grad reload from disk
  PS grad assembly (parameter pwrite)        PI state init (ftruncate/reopen)
  PU adamw_update      PA AdamW total-since-U                PM Muon+promote
LEGEND
