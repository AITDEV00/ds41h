# CPU / NUMA / GPU-affinity audit (read-only)

Host: `adeo-gpu-03`, production pod
`j-07894c12-b352-4ccb-a248-023acc041018-7764c84df4-zwcnc` (namespace `adeo`).
Engine process: `VLLM::EngineCore`, PID 747. No experiment was run; every value
below was read from `/proc`, `/sys/fs/cgroup`, `/dev/shm` accounting and
`nvidia-smi` while the pod was serving.

## CPU identity and topology

```text
model name : INTEL(R) XEON(R) PLATINUM 8558
arch       : x86_64
sockets    : 2
cores      : 48 per socket (96 physical cores)
threads    : 2 per core (SMT on, 192 logical CPUs)
NUMA nodes : 2
node 0     : CPUs 0-47,96-143
node 1     : CPUs 48-95,144-191
```

`lscpu` reported `CPU(s) scaling MHz: 26%`; the sampled `/proc/cpuinfo`
frequencies ranged from 799 MHz to 3000 MHz. Across all 192 CPUs, 149 were
below 0.9 GHz, 17 were between 0.9 and 2.0 GHz, 25 were at 2.0-2.2 GHz and one
was at 3.0 GHz. This is a mostly idle host with a few boosted CPUs, not a
sustained low-clock condition.

## Container CPU limits

```text
cgroup v2 cpu.max              : 3200000 100000   (32 CPUs)
cpuset.cpus.effective          : 0-191
cpuset.mems.effective          : 0-1
cpu.stat nr_periods            : 3,249,116
cpu.stat nr_throttled          : 7
cpu.stat throttled_usec        : 82,602 us
```

Consequences:

- The container is entitled to 32 CPUs, but its affinity mask is **all 192
  logical CPUs**. The 32 vCPUs can therefore span both physical sockets and both
  SMT siblings; nothing pins them to one socket.
- The quota is not the constraint: only 7 periods out of 3.25 million were
  throttled, for 82.6 ms total. CPU throttling is not the bottleneck.
- There is no `cpuset` narrowing to the GPU/NUMA-1 side and no `numactl` or
  `taskset` in the launcher.

## Engine threads: placement, migrations and wait time

At sample time PID 747 had 70 threads:

```text
NUMA 0 : 1 thread
NUMA 1 : 69 threads
Cpus_allowed_list      : 0-191
Mems_allowed_list      : 0-1
nr_migrations          : 58,638
schedstat running      : 11,969,396,002,109 ns  (~11,969 s)
schedstat waiting      :      5,719,498,793 ns  (~5.72 s)
schedstat timeslices   : 3,823,231
voluntary_ctxt_switches: 3,538,882
nonvoluntary_ctxt_switches: 284,363
```

The engine's threads are effectively on NUMA 1, which is the GPU node. The one
NUMA-0 thread and the 58k migrations over ~12k seconds (~4.9 migrations/s) did
not produce meaningful run-queue waiting: 5.72 s waiting against 11,969 s
running is about **0.05%**. This does not support a CPU-scheduling-delay
explanation for the throughput gap.

The 70 engine threads' currently sampled CPU frequencies were:

```text
58 threads < 0.9 GHz
 3 threads 0.9-2.0 GHz
 9 threads 2.0-2.2 GHz
 0 threads >= 2.2 GHz
average ~998 MHz
```

Most of the 70 threads are idle/waiting (GPU workers block on device work), which
is consistent with the low sampled frequencies. The active threads are at the
2.1 GHz base clock. There is no evidence that the engine is running its active
workers at 800 MHz.

## Engram placement

`/proc/747/numa_maps` for the Engram mappings:

```text
NUMA 0 : 3,287,586 pages  (~12.5 GiB)
NUMA 1 : 52,909,874 pages (~201.8 GiB)
```

About **94% of Engram is on NUMA 1**, the same node as all four H200s
(`nvidia-smi topo -m`: CPU affinity `48-95,144-191`, NUMA affinity 1 for GPU0-3,
all pairs NV18). `/dev/shm` is the 256 GiB memory-backed `emptyDir`, so the
tables are memory-resident and NUMA-local to the GPUs. This is the correct
placement for this host; interleaving would move half of the table to the
non-GPU socket.

## GPU-to-CPU topology

```text
GPU0-GPU3 : NV18 (NVLink), CPU affinity 48-95,144-191, NUMA 1
```

There is no PCIe/NUMA crossing for GPU traffic. The engine threads and Engram
are predominantly on the same NUMA node as the GPUs.

## Do the 32 vCPUs span multiple sockets or share physical cores?

Yes to both in principle: `cpuset.cpus.effective=0-191` covers both sockets and
both SMT siblings, so the scheduler may place the 32-CPU quota on any mixture.
In practice, 69 of 70 engine threads were on NUMA 1 at the sample. There is no
per-thread pinning and no evidence of cross-NUMA memory access in the measured
counters, but the mask allows it.

A controlled A/B should pin the engine's native workers to 32 logical CPUs on
NUMA 1, preferably one thread per physical core, for example `48-79` (32
distinct physical cores on socket 1, no SMT siblings), with memory policy
`membind=1`. This is an optimization experiment, not a proven fix; the current
migrations and wait time are low.

## Upstream documentation

The R12 README specifies only:

- 4x H200 NVL or SXM in one x86_64 node, NVLink between all four;
- CUDA 13, g++ >= 13, CMake >= 3.20;
- ~195 GiB host RAM for Engram in `/dev/shm`.

It does **not** specify a CPU model, socket count, vCPU count or CPU affinity.
`docs/ENGRAM.md` says the tables were tested on a single NUMA node and suggests
`numactl --interleave=all` on multi-node hosts. The benchmark pages say the
measurements were on 4x H200 NVL at 600 W and do not name the CPU. There is no
upstream documentation of the maintainer's CPU configuration to match.

## Conclusion

The CPU/NUMA audit does **not** show the primary performance bottleneck:

- no cgroup throttling worth naming (82.6 ms total);
- negligible scheduler wait (0.05% of runtime);
- 69/70 engine threads and 94% of Engram on the GPU's NUMA node;
- active engine threads at the 2.1 GHz base clock, not at 800 MHz;
- all four GPUs on NVLink and NUMA 1.

The remaining CPU-side risk is the unpinned 32-vCPU mask spanning two sockets.
It should be tested as one variable (pin to `48-79`, `membind=1`) after the
fused-MoE and warm-up parity fixes. The larger measured gaps are the
`ENG_PM_FUSED=0` route and the missing fused extensions; see
[ENVIRONMENT_DIFF.md](ENVIRONMENT_DIFF.md).

## Read-only commands used

```bash
lscpu
grep -m1 'model name' /proc/cpuinfo
cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpu.stat
cat /sys/fs/cgroup/cpuset.cpus.effective /sys/fs/cgroup/cpuset.mems.effective
grep -E 'Cpus_allowed_list|Mems_allowed_list|nr_migrations|voluntary_ctxt' /proc/747/status
cat /proc/747/schedstat
awk '/^([0-9a-f]+) .*N[01]=/{...}' /proc/747/numa_maps
nvidia-smi topo -m
```
