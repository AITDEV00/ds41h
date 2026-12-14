// stats.h -- production throughput / request-lifecycle observability for the C++ engine loop.
//
// One aggregate writer per engine process (not per GPU rank): Core calls on_step() once per executed step, on_update()
// with the step's committed EngineCoreOutputs, and maybe_emit() from the loop. The logger never touches the device and
// never waits on it: all rates use the loop's own monotonic clock and the step's COMMITTED tokens (EngineCoreOutput's
// new_token_ids, after stop trimming), never the scheduled rows.
//
// Environment (all optional; defaults are the production values):
//   DS41H_STATS_ENABLE=1           0 = every counter and every log line off
//   DS41H_STATS_INTERVAL_SEC=5     wall-clock interval of the aggregate lines (rolling, not per-step)
//   DS41H_STATS_FORMAT=text        text | jsonl
//   DS41H_STATS_REQUEST_LOG=0      1 = one line per finished request (no prompt / output text)
//   DS41H_STATS_DEBUG=0            1 = native refusal histogram deltas and extra counters
//   DS41H_STATS_PROM_PATH=         writable path for a Prometheus textfile (e.g. /tmp/ds41h.prom); "" = off
//
// Semantics of the numbers (see docs/OBSERVABILITY.md):
//   * generation tokens = committed output tokens (EngineCoreOutput.new_token_ids), including the bonus token of a
//     speculative step, excluding rejected drafts, placeholders, stop-trimmed tokens and cached prompt tokens.
//   * prefill tokens = rows the scheduler actually computes (SeqWork.kind == "prefill"); cached prompt tokens are
//     reported separately and never counted as prefill throughput.
//   * per-request speed = that request's committed tokens / its own elapsed window. It is a request-level number, not a
//     user-level number (one user may have several requests) and never aggregate/running_requests.
//   * accept/step = committed decode tokens / decode verification steps (the 1+k burst counts as 1+k tokens, 1 step).
//   * native/embedded, k3/k7 and mega coverage are per step, from the worker's own routing decision.
#pragma once
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "core.h"
#include "lifecycle.h"

namespace fpr {
namespace core {

struct StatsConfig {
  bool enabled = true;
  double interval_s = 5.0;
  enum class Format { kText, kJsonl } format = Format::kText;
  bool request_log = false;
  bool debug = false;
  std::string prom_path;   // "" = no Prometheus textfile
  static StatsConfig from_env();
};

// Per-request state: timestamps are time.monotonic() seconds (the same clock as v1::Event), counters are committed
// tokens. Erased on finish; an aborted request without an output is finalized by on_abort().
struct ReqStat {
  double queued = 0.0, sched = 0.0, first_out = 0.0, last_out = 0.0;
  int64_t out_tokens = 0;         // committed output tokens (all of them, first token included)
  int64_t prompt = 0, cached = 0, computed = 0;   // from PrefillStats at the first emitted token
  int64_t prefill_steps = 0, decode_steps = 0, native_steps = 0, mega_steps = 0;
  int64_t mega_eligible_steps = 0, mega_executed_steps = 0;   // C1 gate, per request (step granularity)
  int64_t interval_tokens = 0;    // committed since the last aggregate line
  double interval_first = 0.0, interval_last = 0.0;
  bool finished = false;
};

class Stats {
 public:
  explicit Stats(const StatsConfig& cfg = StatsConfig::from_env(), FILE* out = stderr);
  // after a step's worker wait: kind, wall time of the step, and the worker's routing for the whole step
  void on_step(const SchedOut& so, double step_ms, bool native, int mega, StepGate gate);
  // after Lifecycle::update_from_output: the step's authoritative committed outputs
  void on_update(const SchedOut& so, const UpdateOut& u, double now);
  // aborts are finished requests without an EngineCoreOutput
  void on_abort(const std::vector<Rid>& rids, double now);
  // called from the loop; prints / writes when the interval elapsed. runtime + the worker's refusal map are read here
  bool maybe_emit(double now, int64_t running, int64_t waiting, double kv_usage,
                  const std::map<std::string, int64_t>& refusals);
  void flush_final(double now);   // shutdown: one last line with the counters accumulated so far
  void reset();                   // engine restart: every counter and per-request state back to zero
  // cheap loop test: true when maybe_emit() has work (unarmed, or the interval elapsed); no map copies
  bool due(double now) const {
    return cfg_.enabled && (interval_start_ < 0.0 || now - interval_start_ >= cfg_.interval_s);
  }

  // Test / embedding seams (not used by the loop)
  int64_t interval_generation_tokens() const { return gen_tokens_; }
  int64_t interval_decode_steps() const { return decode_steps_; }
  int64_t interval_prefill_rows() const { return prefill_rows_; }
  int64_t interval_new_reqs() const { return new_reqs_; }
  int64_t total_generation_tokens() const { return cum_gen_tokens_; }
  int64_t total_decode_steps() const { return cum_decode_steps_; }
  int64_t interval_gate(StepGate g) const { return gate_[(int)g]; }
  int64_t total_gate(StepGate g) const { return cum_gate_[(int)g]; }

 private:
  void log_request(const Rid& rid, ReqStat& r, const char* finish) const;
  void write_prom(int64_t running, int64_t waiting, double kv_usage);
  void clear_interval();

  StatsConfig cfg_;
  FILE* out_ = nullptr;
  double interval_start_ = -1.0;   // first maybe_emit arms it; -1 = not armed yet
  std::unordered_map<Rid, ReqStat> reqs_;

  // interval counters (reset by every emitted line)
  int64_t steps_ = 0, new_reqs_ = 0, decode_steps_ = 0, prefill_steps_ = 0, mixed_steps_ = 0;
  int64_t prefill_rows_ = 0;            // physical prompt rows computed in the interval
  int64_t gen_tokens_ = 0;              // committed tokens of steps with decode work
  int64_t native_decode_steps_ = 0, mega_decode_steps_ = 0;
  int64_t gate_[7] = {};                // StepGate counts: eligible executed / refused / not eligible / ...
  int64_t k_steps_[9] = {};             // decode steps by k = SeqWork.n - 1
  int64_t prefill_cached_tokens_ = 0, prefill_computed_tokens_ = 0;   // requests whose prefill ended in the interval
  double decode_ms_sum_ = 0.0;
  std::vector<double> req_rates_;        // per-request committed-tokens / elapsed, interval samples
  std::vector<double> prefill_rates_;    // per-request uncached prefill tokens / prefill wall time
  std::vector<double> ttft_s_;           // first token - queued

  // cumulative counters (Prometheus, reset())
  int64_t cum_steps_ = 0, cum_new_reqs_ = 0, cum_decode_steps_ = 0, cum_prefill_steps_ = 0, cum_mixed_steps_ = 0;
  int64_t cum_prefill_rows_ = 0, cum_gen_tokens_ = 0, cum_native_decode_steps_ = 0, cum_mega_decode_steps_ = 0;
  int64_t cum_gate_[7] = {};
  int64_t cum_prefill_cached_tokens_ = 0, cum_prefill_computed_tokens_ = 0;
  double cum_decode_ms_sum_ = 0.0;
  std::map<std::string, int64_t> cum_finish_;       // finish reason -> requests
  std::map<std::string, int64_t> cum_refusals_;     // the worker's cumulative refusal map (last value wins)
  std::map<std::string, int64_t> last_refusals_;    // previous interval's values, for the debug deltas
  bool final_done_ = false;
};

}  // namespace core
}  // namespace fpr
