// stats_test.cc -- unit tests for fpr/core/src/core/stats.{h,cc}.
//
// No engine, no GPU, no Python: synthetic SchedOut / UpdateOut values drive the same callbacks the C++ loop uses.
// Run: make -f core.mk stats_test OUT=/tmp/ds41h-stats
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "stats.h"

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

std::string slurp(FILE* f) {
  std::fflush(f);
  std::rewind(f);
  std::string s;
  char b[4096];
  size_t n;
  while ((n = std::fread(b, 1, sizeof(b), f)) > 0) s.append(b, n);
  return s;
}

bool has(const std::string& s, const char* what) { return s.find(what) != std::string::npos; }

fpr::core::SchedOut decode_step(const char* rid, int64_t k) {
  fpr::core::SchedOut so;
  so.phys_step = 7;
  so.has_plan = true;
  so.plan.step = 7;
  fpr::SeqWork w;
  w.rid = rid;
  w.rank = 0;
  w.kind = "decode";
  w.start = 0;
  w.n = k + 1;
  so.plan.work.push_back(w);
  so.num_scheduled.emplace_back(rid, w.n);
  so.total = w.n;
  return so;
}

fpr::core::UpdateOut emit(const char* rid, std::vector<int32_t> ids, double ts, int finish = fpr::v1::FR_NONE,
                          bool prefill = false) {
  fpr::v1::EngineCoreOutputs e;
  e.timestamp = ts;
  fpr::v1::EngineCoreOutput o;
  o.request_id = rid;
  o.new_token_ids = std::move(ids);
  o.finish_reason = finish;
  o.events = std::vector<fpr::v1::Event>{{1, ts - 0.50}, {2, ts - 0.49}};
  if (prefill) {
    fpr::v1::PrefillStats p;
    p.num_prompt_tokens = 100;
    p.num_computed_tokens = 100;
    o.prefill_stats = p;
  }
  e.outputs.push_back(std::move(o));
  fpr::core::UpdateOut u;
  u.outputs.emplace_back(0, std::move(e));
  return u;
}

}  // namespace

int main() {
  // ---- decode: 4 committed tokens in one native k=3 step with the C1 megakernel owner
  {
    FILE* f = std::tmpfile();
    fpr::core::StatsConfig cfg;
    cfg.interval_s = 5.0;
    fpr::core::Stats st(cfg, f);
    check(st.maybe_emit(100.0, 0, 0, 0.0, {}) == false, "first maybe_emit arms the interval");
    const auto so = decode_step("r-decode", 3);
    st.on_step(so, 10.0, true, 2, fpr::StepGate::kEligibleExecuted);
    st.on_update(so, emit("r-decode", {11, 12, 13, 14}, 101.0), 101.0);
    check(st.interval_generation_tokens() == 4, "4 committed decode tokens");
    check(st.interval_decode_steps() == 1, "1 decode step");
    check(st.interval_gate(fpr::StepGate::kEligibleExecuted) == 1, "C1 gate: eligible and executed");
    check(st.total_gate(fpr::StepGate::kEligibleExecuted) == 1, "C1 gate cumulative");
    check(st.maybe_emit(105.1, 1, 0, 0.018, {}) == true, "the 5 s interval fires");
    const std::string log = slurp(f);
    check(has(log, "[DS41H] Decode batch:"), "decode line is printed");
    check(has(log, "gen=0.8 tok/s"), "4 tokens / 5 s");
    check(has(log, "accept=4.00 tok/step"), "4 tokens / 1 step");
    check(has(log, "step=10.00ms"), "measured step time");
    check(has(log, "k3=100%"), "k=3 share");
    check(has(log, "native=100%"), "native share");
    check(has(log, "mega=100%"), "megakernel share");
    check(has(log, "mega_gate=exec:1/ref:0/not:0/graph:0/spec:0/other:0"), "C1 gate line distinguishes executed");
    check(has(log, "kv_used=1.8%"), "kv usage");
    check(!has(log, "[DS41H] Prefill batch:"), "no prefill line without prefill work");
    std::fclose(f);
  }

  // ---- prefill: prefix cache hit accounted separately, TTFT and per-request prefill speed
  {
    FILE* f = std::tmpfile();
    fpr::core::StatsConfig cfg;
    cfg.interval_s = 5.0;
    fpr::core::Stats st(cfg, f);
    st.maybe_emit(200.0, 0, 0, 0.0, {});
    fpr::core::SchedOut so;
    so.phys_step = 3;
    so.has_plan = true;
    so.plan.step = 3;
    fpr::SeqWork pre;
    pre.rid = "r-prefill";
    pre.rank = 0;
    pre.kind = "prefill";
    pre.start = 0;
    pre.n = 100;
    so.plan.work.push_back(pre);
    so.num_scheduled.emplace_back("r-prefill", 100);
    so.new_reqs.push_back(fpr::core::ReqInit{});
    so.new_reqs.back().rid = "r-prefill";
    so.total = 100;
    st.on_step(so, 20.0, false, -1, fpr::StepGate::kOther);
    st.on_update(so, emit("r-prefill", {1}, 201.0, fpr::v1::FR_NONE, true), 201.0);
    check(st.interval_prefill_rows() == 100, "100 physical prefill rows");
    check(st.interval_new_reqs() == 1, "1 newly admitted request");
    check(st.maybe_emit(205.1, 8, 0, 0.02, {}) == true, "prefill interval fires");
    const std::string log = slurp(f);
    check(has(log, "[DS41H] Prefill batch:"), "prefill line is printed");
    check(has(log, "uncached_tokens=100"), "physical uncached rows");
    check(has(log, "cache_hit=0.0%"), "no cached tokens here");
    check(has(log, "ttft_p50=0.50s"), "TTFT from QUEUED/FIRST_TOKEN timestamps");
    std::fclose(f);
  }

  // ---- Prometheus textfile: the same counters, atomically written, with no frontend /metrics change
  {
    FILE* f = std::tmpfile();
    const char* prom = "/tmp/ds41h-stats-test.prom";
    std::remove(prom);
    fpr::core::StatsConfig cfg;
    cfg.interval_s = 1.0;
    cfg.prom_path = prom;
    fpr::core::Stats st(cfg, f);
    st.maybe_emit(500.0, 0, 0, 0.0, {{"decode:x", 3}});
    const auto so = decode_step("r-prom", 7);
    st.on_step(so, 8.0, true, -1, fpr::StepGate::kNotEligible);
    st.on_update(so, emit("r-prom", {1, 2, 3, 4, 5, 6, 7, 8}, 501.0), 501.0);
    check(st.maybe_emit(501.5, 1, 0, 0.02, {{"decode:x", 3}}) == true, "1 s interval fires");
    FILE* p = std::fopen(prom, "r");
    check(p != nullptr, "Prometheus textfile exists");
    std::string prom_txt;
    if (p != nullptr) {
      prom_txt = slurp(p);
      std::fclose(p);
    }
    check(has(prom_txt, "ds41h_generation_tokens_total 8"), "committed tokens in Prometheus");
    check(has(prom_txt, "ds41h_native_decode_steps_total 1"), "native decode steps in Prometheus");
    check(has(prom_txt, "ds41h_native_refusals_total{reason=\"decode:x\"} 3"), "refusal census in Prometheus");
    std::remove(prom);
    std::fclose(f);
  }

  // ---- request log: committed token pace per request, finish reason, no prompt/output text
  {
    FILE* f = std::tmpfile();
    fpr::core::StatsConfig cfg;
    cfg.interval_s = 5.0;
    cfg.request_log = true;
    fpr::core::Stats st(cfg, f);
    const auto so = decode_step("r-log", 7);
    st.on_step(so, 10.0, true, -1, fpr::StepGate::kNotEligible);
    st.on_update(so, emit("r-log", {100, 101, 102, 103, 104, 105, 106, 107}, 300.0, fpr::v1::FR_STOP), 300.0);
    const std::string log = slurp(f);
    check(has(log, "[DS41H] Request complete: id=r-log"), "request line is printed");
    check(has(log, "output=8"), "8 committed output tokens");
    check(has(log, "finish=stop"), "finish reason");
    check(!has(log, "prompt text"), "no prompt content in the line");
    std::fclose(f);
  }

  // ---- abort without an output is finalized once, and reset() clears every counter
  {
    FILE* f = std::tmpfile();
    fpr::core::StatsConfig cfg;
    cfg.interval_s = 5.0;
    cfg.request_log = true;
    fpr::core::Stats st(cfg, f);
    const auto so = decode_step("r-abort", 3);
    st.on_step(so, 5.0, false, -1, fpr::StepGate::kOther);
    st.on_update(so, emit("r-abort", {9}, 400.0), 400.0);
    st.on_abort({"r-abort", "r-unknown"}, 401.0);
    const std::string log = slurp(f);
    check(has(log, "[DS41H] Request complete: id=r-abort, prompt=0, cached=0, computed=0, output=1"), "aborted line");
    check(has(log, "finish=abort"), "abort finish reason");
    st.reset();
    check(st.total_generation_tokens() == 0 && st.total_decode_steps() == 0, "reset clears the counters");
    std::fclose(f);
  }

  if (failures != 0) {
    std::fprintf(stderr, "%d test(s) failed\n", failures);
    return 1;
  }
  std::printf("stats_test: all checks passed\n");
  return 0;
}
