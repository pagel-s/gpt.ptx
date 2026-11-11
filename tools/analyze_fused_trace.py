"""Where does the fused step's wall time go? GPU busy vs idle, and who owns the idle."""
import bisect
import sqlite3
import sys

db = sqlite3.connect(sys.argv[1])
q = lambda s: list(db.execute(s))

kern = q("select start, [end] from CUPTI_ACTIVITY_KIND_KERNEL")
memc = q("select start, [end] from CUPTI_ACTIVITY_KIND_MEMCPY")
gpu = sorted(kern + memc)
merged = []
for a, b in gpu:
    if merged and a <= merged[-1][1]:
        merged[-1][1] = max(merged[-1][1], b)
    else:
        merged.append([a, b])
busy = sum(b - a for a, b in merged)
span = merged[-1][1] - merged[0][0]
print(f"GPU span (first->last GPU op) {span/1e9:8.2f}s")
print(f"GPU busy (kernels + memcpy)   {busy/1e9:8.2f}s  ({100*busy/span:.1f}%)")
print(f"GPU IDLE inside the span      {(span-busy)/1e9:8.2f}s")
print()

starts = [a for a, _ in merged]
def idle_overlap(s, e):
    """Time in [s,e) with the GPU idle."""
    i = max(bisect.bisect_right(starts, s) - 1, 0)
    covered = 0
    while i < len(merged) and merged[i][0] < e:
        lo, hi = merged[i]
        if hi > s:
            covered += min(e, hi) - max(s, lo)
        i += 1
    return max((e - s) - covered, 0)

rows = q("""select s.value, r.start, r.[end]-r.start
            from CUPTI_ACTIVITY_KIND_RUNTIME r join StringIds s on r.nameId=s.id""")
agg = {}
for name, st, dur in rows:
    tot, n, idle = agg.get(name, (0, 0, 0))
    agg[name] = (tot + dur, n + 1, idle + idle_overlap(st, st + dur))

print("Host CUDA API calls, ranked by time spent with the GPU IDLE:")
print(f"  {'api':26} {'total':>9} {'gpu-idle':>10} {'calls':>10}")
for name, (tot, n, idle) in sorted(agg.items(), key=lambda kv: -kv[1][2])[:10]:
    print(f"  {name[:26]:26} {tot/1e9:8.2f}s {idle/1e9:9.2f}s {n:10,}")

acct = sum(v[2] for v in agg.values())
print()
print(f"GPU-idle time inside CUDA API calls: {acct/1e9:.2f}s of {(span-busy)/1e9:.2f}s total idle")
print(f"GPU-idle time OUTSIDE any CUDA API : {((span-busy)-acct)/1e9:.2f}s  <- pure host compute / syscalls")
