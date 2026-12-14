# Native dispatch and fallback analysis (`beta0b span: moe variant -1`)

This note identifies the exact source predicate behind the production refusal class the briefing calls out, from the
pinned R12 source (`9d6c967`) and the restored `moe_route.cu` donor `e251a4f`. It does not claim a runtime measurement
that the bundle does not contain.

## Exact predicate

The native mixed executor refuses a step in `fpr/core/src/core2b/native_worker.cc`:

```cpp
if (var[(size_t)r] < 0) return "moe variant -1 (Python moe)";
```

`var[r]` is `p0::moe_decide(...)`, the C++ port of `fpr/engine/mixed_cxx/mixed_cxx_moe.py::decide`. The `-1` value is
`p0::MOE_PY`: the decision says the step needs Python's `p_moe`, which a native executor cannot issue, so the step is
refused and runs embedded instead.

## What returns `MOE_PY`

`fpr/core/src/p0/moe_decide.cpp`:

```cpp
if (!b.prod) return MOE_PY;                                            // s.get("moe") != "prod"
if (vcount > m.prefill_moe_switch || !b.has_ecs) {                     // p_moe -> p_moe_prod
  if (!m.prod_ok || !m.pm_fused || vcount <= m.small_T) return MOE_PY;  // unfused prod: Python
  if (m.pf_act8 && ndec >= 0) return MOE_PY;                           // ENG_PF_ACT8's layer8
  if (m.nt) return MOE_PY;                                             // narrow-tile kernels
  const int64_t cap = (b.device >= 0 && b.device < kMoeMaxDev) ? m.ws_cap[b.device] : 0;
  if (!m.ws || vcount > cap) return MOE_PY;                            // above the workspace's rows
  if (m.agrs_rsf && b.R >= m.min_r) return MOE_PROD_RSF;
  return m.cxx_fused ? MOE_PROD_FUSED : MOE_PY;
}
if (!m.fork_ok || m.dump_moe || b.rs_lb128) return MOE_PY;
const int64_t Tall = (int64_t)m.W * b.R;
if (Tall <= 2048 && m.moe_v4 && m.v4_mixed) return MOE_FORK_V4;
return MOE_FORK_RAW;
```

The production environment in the evidence bundle has `ENG_PM_FUSED=0`, so `m.pm_fused = 0`. In the
`p_moe -> p_moe_prod` branch that alone returns `MOE_PY` for every such step, before `ENG_MOE_CXX_FUSED`,
`ENG_MOE_X2`, `ENG_ARGS_RSF` or workspace checks are reached. That is consistent with a large, steady
`moe variant -1` refusal count regardless of the restored donor file.

The other `MOE_PY` arms are bucket state (`!b.prod`), `vcount` above `prefill_moe_switch` with `!has_ecs`, the
`ENG_PF_ACT8` layer-8 case, narrow-tile (`m.nt`), a missing or too-small mode-2 workspace, `!fork_ok`, `DUMP_MOE`, and
the `rs_lb128` bucket flag.

## `moe_route.cu`

The restored file (SHA-256 `edb7fe2e…`, donor `e251a4f`) supplies the production MoE loaders' source; both fused and
unfused production MoE loaders require it. It does not change `moe_decide` or the `MOE_PY` decision. Restoring it
therefore cannot by itself remove the `moe variant -1` class; enabling `ENG_PM_FUSED=1` changes the decision, and the
previous fused attempt hung, so that is the path that needs an isolated diagnosis.

## What to measure next

1. On an isolated instance, `DS41H_STATS_DEBUG=1` (and the Prometheus textfile) now exposes the worker's cumulative
   `decode_refusals` / `mixed_refusals` map. Diff it per interval and rank by measured time lost, not occurrence count.
2. The native mixed refusal's frequency must be read from the worker's own census, not inferred from cumulative lifetime
   counts. The bundle contains no such census; it must be captured on the host.
3. If `ENG_PM_FUSED=1` is tested, change only that flag (with the same release and graph state), confirm startup, then
   compare repeated identical prompts and mixed workloads; the R12 source's own A/B was 88.0 ms → 86.9 ms for one
   production MoE comparison, so do not expect this flag alone to explain the 350–356 tok/s gap.
4. If the fused step hangs again, capture the first divergent step's `EVPROF` window and the worker's last refusal class
   before changing the source; the `moe_decide` arms above are the checklist of what the native executor refused and why.
