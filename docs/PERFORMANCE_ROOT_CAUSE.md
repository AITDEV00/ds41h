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
