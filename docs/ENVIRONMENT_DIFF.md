# R12 environment parity: upstream launcher vs the running OICM pod

Scope: `AITDEV00/ds41h` R12 (`9d6c9673ff42b770892dd8f5b29a5611c8bd370e`) against the
live production pod `j-07894c12-b352-4ccb-a248-023acc041018-7764c84df4-zwcnc`
(namespace `adeo`, node `adeo-gpu-03`). This is a read-only comparison of:

- the upstream R12 launcher files (`deploy/h200/native.env`, `deploy/h200/run_native.sh`,
  `scripts/serve_fpr.sh`, `fpr/config/h200_r11_dynk.env`);
- the pod's effective PID 1 environment (`/proc/1/environ`);
- the engine process environment (`VLLM::EngineCore`, PID 747 at the time of the audit);
- the deployment ConfigMap that adds OICM-specific variables;
- the filesystem under `/tmp/ds41h/tree/ds41h`, including the generated CUDA extensions.

The source checkout is exactly R12 plus two deliberate container changes: the
`fpr/tools/wcache.py` concurrent-cache patch and the restored untracked
`ds41h/kernels/moe_route.cu`. The deployment also selects `ENG_PM_FUSED=0` in its
ConfigMap. No tracked R12 source was changed.

## What the upstream launcher actually sets

R12 does **not** ship `ENG_PM_FUSED` in `native.env` or `h200_r11_dynk.env`.
`fpr/engine/engine.py` defaults it to **1**:

```text
PM_FUSED = os.environ.get("ENG_PM_FUSED", "1") == "1"
```

`run_native.sh` defaults `FPR_WARM=1` (and supplies the TLS/auth warm-up URL);
with `FPR_WARM=0` it `exec`s `vllm serve` and the API server becomes PID 1. The
upstream launcher does **not** set `KMP_AFFINITY`, `OMP_NUM_THREADS` or
`MKL_NUM_THREADS`. It does set `MAX_BATCHED_TOKENS=34048`, `MAX_SEQS=256`,
`STATE_SLOTS=320`, `FPR_STEP_LOG=60`, `PHYS_KEEP_GRAPHS=1` and the full R12
`NATIVE_SW` switch set, all of which match the pod.

The upstream benchmark documentation describes a 4x H200 **NVL** machine at a
600 W power limit, one x86_64 node, about 195 GiB of host memory for Engram, and
does not name a CPU model, socket count or vCPU count. `docs/ENGRAM.md` says the
Engram tables were tested on a single NUMA node and suggests
`numactl --interleave=all` when several nodes exist.

## Effective differences

Values are the live values, not the comments in `startup.sh`.

| # | Key / fact | Upstream R12 | Running pod | Category |
|---|---|---|---|---|
| 1 | `ENG_PM_FUSED` | unset -> **1** in `engine.py` | **0** (ConfigMap `configmap-07894c12...-main`) | **Potential regression** |
| 2 | `FPR_WARM` | **1** (`run_native.sh`) | **0** (`runtime.sh`, `WARM` unset) | **Potential regression** |
| 3 | fused MoE `.so` files | built by `prebuild_native.py` when the source exists | `mpf_pm_fused/` is **empty**; `agrs_pm_rs/` and `agrs_pm_rs_ws/` are **empty** | **Potential regression / root cause of the fused stall** |
| 4 | `KMP_AFFINITY` | unset | `granularity=fine,compact,1,0` (ConfigMap) | Performance-affecting, needs A/B |
| 5 | `OMP_NUM_THREADS` | unset | `1` (ConfigMap) | Performance-affecting, needs A/B |
| 6 | `MKL_NUM_THREADS` | unset | `1` (ConfigMap) | Performance-affecting, needs A/B |
| 7 | effective max model length | 655360 (`serve_fpr.sh` default) | 524288 (`EXTRA_ARGS` in ConfigMap overrides `MAXLEN=655360`) | Performance-affecting / OICM adaptation |
| 8 | CPU quota / cpuset | host default | `cpu.max=3200000 100000` (32 CPUs), `cpuset.cpus.effective=0-191`, `mems=0-1` | Required Kubernetes adaptation; performance-affecting if not pinned |
| 9 | CPU topology | docs: one x86_64 node; no model | 2x Intel Xeon Platinum 8558, 48 cores/socket, SMT on, 2 NUMA nodes, 192 logical CPUs | Performance-affecting / hardware difference |
| 10 | GPU topology | 4x H200 NVL, 600 W | 4x H200 SXM, 700 W limit; all four on NUMA 1; NV18 between all pairs | Hardware difference (SXM expected faster) |
| 11 | Engram placement | docs: single NUMA tested; interleave suggested otherwise | 201.8 GiB on NUMA 1, 12.5 GiB on NUMA 0 (94% on the GPU node) | Required adaptation; currently well placed |
| 12 | `NVIDIA_VISIBLE_DEVICES` | `all` in the image | `void` in PID 1; absent in PID 747; GPUs are mounted and `nvidia-smi` works | Irrelevant to the running processes (container-runtime variable, not CUDA selection) |
| 13 | `MAX_BATCHED_TOKENS` | 34048 | 34048 | Same |
| 14 | `MAX_SEQS`, `STATE_SLOTS` | 256, 320 | 256, 320 | Same |
| 15 | `FPR_STEP_LOG` | 60 | 60 | Same |
| 16 | `PHYS_KEEP_GRAPHS` | 1 | 1 | Same |
| 17 | `ENG_MIXED_CXX_PIECES` | all pieces in `native.env` | all pieces (`embed,engram,bd,router,ag,rs,final,moe,attn_a,idx,attn_b,attn_pf`) | Same (the shorter list in `h200_r11_dynk.env` is overridden by `native.env`, as upstream) |
| 18 | `TOKENIZERS_PARALLELISM` | `true` (`serve_fpr.sh`) | `true` in PID 1 (ConfigMap `false` is overridden) | Same |
| 19 | `ENG_AGRS_RSF/AGCE/SUM528/WS` | 1/1/1/2 | 1/1/1/2 | Same |
| 20 | engine-only `VLLM_USE_BREAKABLE_CUDAGRAPH=1`, `VLLM_USE_DEEP_GEMM_E8M0=1`, `VLLM_WORKER_MULTIPROC_METHOD=spawn` | not in the shell launcher; set by the R12/vLLM runtime | present only in PID 747 | Irrelevant / runtime defaults |
| 21 | engine-only `DS41H_DECODER_DEFINES=COARSE=0,ROUTED_MMA=0,DENSE_MMA=0`, `DS41H_PREFILL_*`, `DS41H_PROLOGUE_MMA=hmma` | set by the R12 plugin at import | same | Same |
| 22 | `wcache.py` concurrent `.tmp` fix | upstream unpatched | patched (`r12-concurrent-cache-v1`) | Required reliability adaptation; not a throughput change |
| 23 | restored `ds41h/kernels/moe_route.cu` | R12 deleted it while keeping its consumers | exact `e251a4f` file, SHA-256 `edb7fe2e...` | Required for either MoE branch; not itself a performance difference |

## The two differences that explain the fused-mode failure

### 1. `ENG_PM_FUSED=0` changes the selected MoE path

`fpr/core/src/p0/moe_decide.cpp` returns `MOE_PY` when the production branch is
not fused:

```text
if (!m.prod_ok || !m.pm_fused || vcount <= m.small_T) return MOE_PY;
```

With `ENG_PM_FUSED=0`, `m.pm_fused` is 0 for every such step. The native worker
then records `moe variant -1 (Python moe)` and runs the Python/embedded MoE.
This is not the 1.27% isolated MoE difference; it removes the entire fused
production path from the native dispatch.

### 2. The fused extensions are not in the image

The live tree contains:

```text
fpr/kernels/moe_prefill/build/mpf_pm_fused/      # empty
fpr/kernels/agrs/build/agrs_pm_rs/               # empty
fpr/kernels/agrs/build/agrs_pm_rs_ws/            # empty
fpr/kernels/moe_prefill/build/mpf_pm_swiglu/mpf_pm_swiglu.so   # present
fpr/engine/build/eng_ds41h_moe/eng_ds41h_moe.so                 # present
fpr/kernels/agrs/build/agrs_pmws_c/agrs_pmws_c.so               # present
```

`prebuild_native.py` lists `pm_fused`, `pm_swiglu` and `agrs_pmws`, but the
accepted image's build left the first three directories empty. With
`ENG_PM_FUSED=1`, the first Python/embedded production-MoE call reaches
`pm_fused.ext()` / `agrs_pm.ext()` and `torch.utils.cpp_extension.load()`
compiles `moe_route.cu` + `moe_prefill.cu` on the engine's main thread. Under
`FPR_WARM=0` that compile happens during live traffic; the first mixed step can
return, and the next mixed/embedded step waits in NVCC with no output token.
This is the observed "second mixed/embedded step" stall. It is a container
packaging defect, not an upstream R12 kernel defect.

The fix is to prebuild `mpf_pm_fused`, `mpf_pm_swiglu`, `agrs_pm_rs` and
`agrs_pm_rs_ws` with the restored `moe_route.cu` at image build time (the
wrapper now has `prebuild-fused.sh` and a Dockerfile assertion), or to run the
same build once during a warm-up before the endpoint is considered ready.
Merely setting `ENG_PM_FUSED=1` without the artifacts would move the failure,
not fix it.

## Method / evidence

```bash
kubectl exec -n adeo $POD -c main -- cat /proc/1/environ   > pid1.environ
kubectl exec -n adeo $POD -c main -- cat /proc/747/environ > pid747.environ
kubectl get configmap -n adeo configmap-07894c12-b352-4ccb-a248-023acc041018-main -o yaml
kubectl exec -n adeo $POD -c main -- sh -c 'cd /tmp/ds41h/tree/ds41h && git status --porcelain -uno && git log -1 --oneline'
kubectl exec -n adeo $POD -c main -- sh -c 'ls -l fpr/kernels/moe_prefill/build/mpf_pm_fused fpr/kernels/agrs/build/agrs_pm_rs fpr/kernels/agrs/build/agrs_pm_rs_ws'
```

The environment dumps are not committed (they contain no secrets but are large);
the commands above reproduce them read-only.
