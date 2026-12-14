# Performance root cause — evidence-backed status (R12 / 4x H200 SXM)

This file records only what the supplied evidence bundle and the pinned source support. It deliberately separates
measurements from estimates and does **not** claim the target throughput has been reproduced: no isolated C1 benchmark
trace exists in the bundle, and no new cluster run is asserted here.

## Evidence used

* `runtime-selected-telemetry.log` (2,160 lines, 1,525 `ND_EVPROF` windows = 780,800 steps, plus 442
  `ND_ACCSTAT` snapshots).
* `metrics-snapshot-20261214T060039Z.prom` / `metrics-summary-20261214T060039Z.json`.
* `launch-flags-and-environment.json` (effective non-secret environment; `ENG_PM_FUSED=0`).
* `deploy/h200/native.env`, `deploy/h200/site.env`, `serve-fpr-exact.sh`, `startup-build-weights.log`,
  `complete-native-lifecycle-memory-timeline.jsonl`.
* The pinned engine at `9d6c967` (R12) and the restored `moe_route.cu` donor `e251a4f`.

## Measured

### Step time vs megakernel coverage (the strongest signal in the bundle)

Grouping the 1,525 `ND_EVPROF` windows by their own `mega` count:

| Window group | Windows | Median step | Mean step | Median `mega` share |
|---|---:|---:|---:|---:|
| all windows | 1,525 | 9.569 ms | 9.811 ms | 38% |
| `mega` ≥ 90% of steps | 343 | **7.450 ms** | 7.275 ms | 99% |
| 10% < `mega` < 90% | 630 | 9.031 ms | 9.130 ms | 50% |
| `mega` ≤ 10% of steps | 552 | **12.122 ms** | 12.165 ms | 0% |

The overall mean agrees with a coverage-weighted blend of the two extremes
(`0.429 × 6.7–7.3 ms + 0.571 × 12.1–12.2 ms ≈ 9.8–10.0 ms`). In other words, the measured 9.8 ms average is what a
42.9 % megakernel coverage produces from a ~7.4 ms full-megakernel step and a ~12.1 ms non-megakernel step. High-coverage
windows reach the upstream 7.8 ms class; low-coverage windows do not.

This makes **megakernel eligibility/coverage the largest measured contributor to step time**, not a speculative one.
The remaining question is why coverage is 42.9 % on this deployment and workload. The new logger reports the nd
handle's megakernel owner per step (`mega`, from nd API 327) and the worker's native/embedded routing, so an isolated
run can separate "not eligible" from "eligible but refused" instead of guessing.

### Drafter acceptance

Latest `ND_ACCSTAT` (k=7) tokens per step by context bin:

| Context | tok/step |
|---|---:|
| < 8K | 5.071 |
| 8K–64K | 4.182–4.218 |
| 64K–262K | 3.733–3.796 |
| ≥ 262K | 4.102–4.152 |

R12's own 7.8 ms/800 tok/s class needs about 6.24 output tokens per verification step. The measured C1
`< 8K` value (5.07) is **18.7 % short** of that. At a 9.8 ms step, 5.07 tok/step corresponds to ~517 tok/s
of pure decode, before prefill/mixed interference. Acceptance is therefore a real contributor but cannot by itself
produce the reported 350–356 tok/s gap; the bundle has no paired step-time+acceptance trace for the benchmark workload.

### Request/context mix

From the 06:00:39Z metrics snapshot:

* prompt tokens 7,533,625,840; completion tokens 229,189,863; 209,845 completed observations.
* prefix hits / queries = 7,017,722,560 / 7,535,392,548 = **93.13 %**; prefill/KV computed tokens 517,210,160.
* 0 preemptions; 8 running, 0 waiting; 1.0757 % KV usage at the snapshot.
* finishes: 207,999 stop, 1,844 length, 0 abort, 2 error, 0 repetition.

The production stream is long-context and mixed with a 93 % prefix-cache hit rate. It is not the upstream synthetic
C1 8K/2048 workload, so its 350–356 tok/s number must not be compared with the C1 727–805 tok/s number without an
exact-workload bridge.

## Estimates / open items (not measured here)

1. **Workload difference.** The production trace is mixed long-context traffic; the target is one C1 8K/2048 stream.
   The bundle has no isolated C1 trace, so this share cannot be quantified from the evidence.
2. **Native fallback (`beta0b span: moe variant -1`).** The bundle contains no `decode_refusals` / `mixed_refusals`
   counters or per-request fallback timeline. The new stats logger exposes the worker's cumulative refusal map in debug
   mode and in its Prometheus textfile; that is the measurement needed before ranking this item by time lost.
3. **`ENG_PM_FUSED=0`.** The effective environment in the bundle has it off (the previous fused attempt hung). The
   R12 source's own A/B (88.0 ms → 86.9 ms for one production MoE comparison) says this is not a 2x explanation.
4. **`FPR_WARM`.** The launcher defaults to warm-up, but the OICM wrapper's actual warm state is not recorded in the
   bundle; reproduce external warm-up and compare cold/warm step windows before attributing cost here.
5. **CPU/NUMA and GPU operating point.** The bundle has no `lscpu`, `numactl`, cgroup throttling, SM clock/power or
   NVLink counters. Do not attribute the gap to CPU/NUMA or H200 SXM vs NVL without those measurements.
6. **Frontend/network.** No client-observed streaming trace is present; the server-side committed-token rates in the
   new logs must be compared with a client stream before assigning cost here.

## What is not claimed

* No performance fix is declared correct because it is plausible; each change must show a before/after on identical
  prompts, seeds, graph warm state, 600 W-equivalent conditions and repeated runs.
* Percentages are not forced to sum: megakernel coverage, acceptance and fallback can overlap. The report keeps them
  separate until paired measurements exist.
* No number in this file is extrapolated from scheduled rows, cached prompt tokens, or peak windows of unrelated requests.

## 2026-12-14 live audit: fused mode, environment and CPU/NUMA

This section adds read-only evidence from the live pod; it still does **not**
claim a new C1 throughput measurement. See [ENVIRONMENT_DIFF.md](ENVIRONMENT_DIFF.md)
and [CPU_NUMA_AUDIT.md](CPU_NUMA_AUDIT.md) for the full tables.

### The fused-mode stall is a packaging failure, not an R12 kernel deadlock

The R12 engine defaults `ENG_PM_FUSED` to **1**; the OICM deployment ConfigMap
sets it to **0**. The live tree has no `mpf_pm_fused.so`, no `agrs_pm_rs.so` and
no `agrs_pm_rs_ws.so` (their build directories are empty). Setting
`ENG_PM_FUSED=1` therefore makes the first Python/embedded production-MoE call
run `torch.utils.cpp_extension.load()`/NVCC on the engine's main thread. With
`FPR_WARM=0` this happens during live traffic: the first mixed step can complete
and the next mixed/embedded step waits in the compiler with no output token.
That matches the reported "second mixed/embedded step" stall.

The fix is to build the fused extensions at image time with the restored
`moe_route.cu` and assert their presence (wrapper `prebuild-fused.sh` and the
Dockerfile check). Turning `ENG_PM_FUSED=1` without those artifacts only moves
the failure. The accepted image's loader gate intentionally excluded `pmf`
because R12 lacked the source; after the source restoration that exemption is no
longer valid.

`ENG_PM_FUSED=0` is also not a harmless performance toggle: `moe_decide.cpp`
returns `MOE_PY` whenever `!pm_fused`, so the native worker records
`moe variant -1 (Python moe)` and the whole production-MoE step leaves the
native dispatch. This is larger than the isolated 88.0 ms → 86.9 ms MoE
comparison.

### Megakernel eligibility diagnostic

The worker now samples nd's exact `mega_owner_of(batches, tables)` predicate
(API 328) before routing and reports one of:

```text
eligible_executed | eligible_refused | not_eligible |
missing_graph | unsupported_spec | other
```

The interval log, JSONL object, Prometheus textfile
(`ds41h_megakernel_gate_total{gate=...}`) and per-request completion line carry
these counters. The existing `mega` owner log remains, but the gate makes the
difference between "owner absent" and "eligible but refused" measurable.

### CPU / NUMA result

The host is 2x Intel Xeon Platinum 8558, 48 cores/socket, SMT on, 2 NUMA nodes,
192 logical CPUs. The container has a 32-CPU quota but `cpuset=0-191` and
`mems=0-1`, so the quota may span both sockets. In practice 69/70 engine threads
and 94% of Engram are on NUMA 1, the same node as all four H200s; cgroup
throttling was 82.6 ms over 3.25M periods and scheduler wait was 0.05% of
runtime. This does not support CPU/NUMA as the primary bottleneck. Pinning to
32 NUMA-1 logical CPUs remains a one-variable A/B candidate, not a proven fix.
Upstream documentation does not specify the maintainer's CPU model or vCPU
count, so no exact parity target exists.

### Updated open items

1. Build and verify the fused extensions, then run one isolated fused C1 test
   with `FPR_WARM=1` and `ENG_PM_FUSED=1`; do not enable them on production
   without authorization.
2. Collect the new gate counters on the same workload as the existing
   `mega`-coverage windows; the 42.9% coverage number can now be decomposed into
   eligibility, refusal and graph-miss causes.
3. Run the CPU pinning and Engram placement A/Bs only after the fused baseline;
   one variable at a time.
4. The C1 before/after tok/s table remains empty until an authorized isolated
   H200 deployment is available. No production restart or configuration change
   was made by this audit.

## 2026-12-14 first live C1 attempt (not an isolated baseline)

The production endpoint was probed read-only with the BRRR coding prompt
(Apache-2.0, `bench/brrr_c1.py`), 8,227 prompt tokens, 2,048 forced output
tokens, temperature 1.0, top_p 1.0, thinking off, one sequential client
request. The engine already had **2-3 other running requests** during the
probe, so this is **not** the required exactly-one-active-request C1 and must
not be compared directly with 727-805 tok/s. The first probe repeated the
BRRR suffix with each task copy; `bench/brrr_c1.py` now appends the suffix once,
as BRRR does. The engine-side `ND_ACCSTAT` acceptance below is independent of
that prompt-structure difference.

| Measurement | Value |
|---|---:|
| client decode window, run 1 | 333.8 tok/s |
| client decode window, run 2 (forced 2048) | 289.9 tok/s |
| client decode window, usage-arrival timing | 255.6 tok/s |
| client TTFT | 0.10-0.23 s |
| generated output | 1,791 natural EOS / 2,048 forced |
| engine `ND_ACCSTAT`, C1 (`<8K`, 1 request/step) | **5.039 tok/step** |
| target implied by 727-805 tok/s at 7.8 ms | 5.67-6.28 tok/step |
| engine `ND_EVPROF` windows during the probe | 7.45-12.41 ms/step |
| high-mega window (330/512 steps) | 7.45 ms/step, 676 tok/s at 5.039 tok/step |
| low-mega windows | 10.3-12.4 ms/step |
| CPU-side `pre + head + gap` | ~0.15-0.4 ms/step |

The engine-side C1 acceptance is **19% short** of the target at the measured
step time, and the per-window mega coverage varied from 0 to 330 of 512 steps.
The client rate is lower than the engine-side rate because the probe shared the
engine with other requests and included frontend streaming; it is not a clean
single-stream result.

This first attempt establishes the measurement path and the size of the
remaining gap, but it does **not** establish a before/after for any change.
The isolated C1 and the A/B table require exclusive use of the four H200s and
the fused image, which is the next authorization step.
