# DS41H production observability

This document describes the `DS41H_STATS_*` instrumentation added to the C++ engine loop
(`fpr/core/src/core/stats.{h,cc}`, wired in `fpr/core/src/core/core.cc`). It is deliberately
independent of `ND_EVPROF`, `ND_ACCSTAT` and `PHYS_CXX_IO_LOG`: those stay available for diagnosis,
but the aggregate production view does not require them and does not turn them on.

## Where the numbers come from

The engine runs one `fpr::ICore` loop. The loop is the only writer of the aggregate lines, so a
four-rank (or TP=1 controller owning four GPUs) process emits **one** line per interval, never four.

| Measurement | Authoritative point |
|---|---|
| Committed output tokens | `EngineCoreOutput.new_token_ids` returned by `Lifecycle::update_from_output`. This is after stop-string trimming, so rejected drafts, placeholders and replayed tokens are excluded. |
| Decode step latency | `Core::Pending::t_dispatch` (set at `sample()`) to the worker wait returning in `result()`. This is the engine step wall time; it is not a sum of overlapping kernel times. |
| Prefill rows | `SchedOut.plan.work` entries with `kind == "prefill"`; `w.n` is the number of prompt rows actually computed by that step. `w.cached_upto` is the request's cached prefix and is never added to prefill throughput. |
| Prefill cache accounting | `EngineCoreOutput.prefill_stats` (`num_prompt_tokens`, `num_cached_tokens`, `num_computed_tokens`) emitted with the request's first output token. `num_computed_tokens` excludes the cached prefix. |
| Request timestamps | `EngineCoreOutput.events` (`QUEUED` = 1, `SCHEDULED` = 2); timestamp on `EngineCoreOutputs` is the first/last token time. |
| Running / waiting / KV | `Lifecycle` at the interval boundary (`num_running()`, `num_waiting()`, `kv_usage()`). |
| Native vs embedded | `IWorker::step_native()` for the step (the worker's own routing decision). |

All timestamps are `time.monotonic()` seconds, the same clock vLLM uses for request events.

## Formulas

* **Aggregate generation rate** = committed decode tokens in the interval / interval wall time. This is a
  rolling wall-clock rate: an idle or stalled interval lowers it, it is not a peak-window rate.
* **Request generation speed** = that request's committed tokens / that request's own active window
  (first commit to last commit). It is a request-level number. It is never aggregate throughput
  divided by `running`.
* **accept/step** = committed decode tokens / decode verification steps. A speculative burst of `1 + k`
  tokens counts as `1 + k` tokens in **one** step.
* **TTFT** = first token timestamp - `QUEUED` event timestamp.
* **Prefill speed** = `prefill_stats.num_computed_tokens` / (first token - `SCHEDULED`). Cached prompt
  tokens are reported separately; a fully cached prompt has zero prefill throughput.
* **cache hit** = cached / (cached + computed) over requests whose prefill completed in the interval.
* **Native share** = native decode steps / decode steps; **embedded share** is the remainder.
* **k3 / k7** = decode steps whose scheduled verification depth was 3 or 7 (from `SeqWork.n - 1`).

## Output formats

Text (default), one Decode line every interval, one Prefill line only when prefill work occurred:

```
[DS41H] Decode batch: running=8, waiting=0, gen=3840.0 tok/s, mean_req=480.0 tok/s, req_p50=475.0 tok/s, req_p95=510.0 tok/s, accept=4.82 tok/step, step=10.04ms, k3=12%, k7=88%, native=100%, mega=NA, kv_used=1.8%
[DS41H] Prefill batch: new_reqs=4, uncached_tokens=32768, cached_tokens=98240, prefill=64820.0 tok/s, mean_req_pf=16205.0 tok/s, cache_hit=75.0%, ttft_p50=0.42s, ttft_p95=0.81s, running_decode=8, waiting=0
```

`DS41H_STATS_FORMAT=jsonl` switches every line to one JSON object with `event` = `interval` or
`request_complete`. Request completion lines are emitted only with `DS41H_STATS_REQUEST_LOG=1`:

```
[DS41H] Request complete: id=<opaque-request-id>, prompt=32768, cached=30000, computed=2768, output=2048, ttft=0.42s, prefill=42584.6 tok/s, decode=612.5 tok/s, e2e=3.76s, accept=5.31, mega_eligible_hit=98%, finish=stop
```

No prompt text, response text, credentials or headers are ever logged. Request ids are opaque; they are
not user identifiers.

## Environment

| Variable | Default | Meaning |
|---|---|---|
| `DS41H_STATS_ENABLE` | `1` | `0` disables every counter and line |
| `DS41H_STATS_INTERVAL_SEC` | `5` | rolling wall-clock interval |
| `DS41H_STATS_FORMAT` | `text` | `text` or `jsonl` |
| `DS41H_STATS_REQUEST_LOG` | `0` | `1` = a line per finished request |
| `DS41H_STATS_DEBUG` | `0` | `1` = native refusal deltas and extra counters |
| `DS41H_STATS_PROM_PATH` | unset | writable path for a Prometheus textfile |

`DS41H_STATS_PROM_PATH` writes an atomically replaced textfile (for example `/tmp/ds41h.prom`) with
`ds41h:*` counters and gauges, so a node-exporter textfile collector can scrape native data without a
change to the API-server `/metrics` handler. A read-only root filesystem is fine as long as the chosen
path is on a writable emptyDir / tmpfs.

## Overhead

The per-step work is O(scheduled work entries) map-free counting plus the `EngineCoreOutput` scan the
loop already performs; no CUDA API call is added, no stream is synchronised and no device readback is
introduced. Validate the overhead with the existing `PHYS_CXX_STEP_LOG`/benchmark harness using four
arms: original, stats disabled, stats enabled, full diagnostic logging; compare whole-run and
decode-window throughput and report the result rather than assuming the <1% target.

## Known limits

* `mega` is read per step from `nd::IEngine2b::handle_mega` (nd API 328). `mega_gate` is sampled from
  `nd::IEngine2b::mega_owner_of`, the same bucket/C1 predicate the dispatcher uses: `eligible_executed`,
  `eligible_refused`, `not_eligible`, `missing_graph`, `unsupported_spec` or `other`. `NA` means the step had no
  C1 megakernel owner (or the worker is a fake); it is not inferred from the aggregate line. The longer
  `ND_EVPROF` windows remain the place for the per-segment GPU breakdown.
* The aggregate line is emitted by the C++ engine loop. The Python-vLLM frontend path (`NATIVE_FE=py`)
  uses vLLM's Python EngineCore and is out of scope for this instrumentation.
