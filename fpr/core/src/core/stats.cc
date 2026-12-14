// stats.cc -- see stats.h.
#include "stats.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>

namespace fpr {
namespace core {
namespace {

double env_double(const char* k, double dflt) {
  const char* v = std::getenv(k);
  if (v == nullptr || *v == '\0') return dflt;
  char* end = nullptr;
  const double x = std::strtod(v, &end);
  return end != nullptr && end != v ? x : dflt;
}

bool env_flag(const char* k, bool dflt) {
  const char* v = std::getenv(k);
  if (v == nullptr || *v == '\0') return dflt;
  return std::strcmp(v, "0") != 0;
}

const char* finish_name(int fr) {
  switch (fr) {
    case v1::FR_STOP: return "stop";
    case v1::FR_LENGTH: return "length";
    case v1::FR_ABORT: return "abort";
    case v1::FR_ERROR: return "error";
    case v1::FR_REPETITION: return "repetition";
    default: return "none";
  }
}

const char* gate_name(StepGate g) {
  switch (g) {
    case StepGate::kEligibleExecuted: return "eligible_executed";
    case StepGate::kEligibleRefused: return "eligible_refused";
    case StepGate::kNotEligible: return "not_eligible";
    case StepGate::kMissingGraph: return "missing_graph";
    case StepGate::kUnsupportedSpec: return "unsupported_spec";
    case StepGate::kOther: return "other";
    case StepGate::kNone:
    default: return "none";
  }
}

double percentile(const std::vector<double>& v, double q) {
  if (v.empty()) return 0.0;
  std::vector<double> s(v);
  std::sort(s.begin(), s.end());
  const double pos = q * (double)(s.size() - 1);
  const size_t lo = (size_t)std::floor(pos), hi = (size_t)std::ceil(pos);
  return s[lo] + (s[hi] - s[lo]) * (pos - (double)lo);
}

double mean_of(const std::vector<double>& v) {
  if (v.empty()) return 0.0;
  double s = 0.0;
  for (double x : v) s += x;
  return s / (double)v.size();
}

std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': o += "\\\""; break;
      case '\\': o += "\\\\"; break;
      case '\n': o += "\\n"; break;
      case '\r': o += "\\r"; break;
      case '\t': o += "\\t"; break;
      default:
        if ((unsigned char)c < 0x20) {
          char b[8];
          std::snprintf(b, sizeof(b), "\\u%04x", (unsigned)c);
          o += b;
        } else {
          o += c;
        }
    }
  }
  return o;
}

}  // namespace

StatsConfig StatsConfig::from_env() {
  StatsConfig c;
  c.enabled = env_flag("DS41H_STATS_ENABLE", true);
  c.interval_s = std::max(0.1, env_double("DS41H_STATS_INTERVAL_SEC", 5.0));
  const char* f = std::getenv("DS41H_STATS_FORMAT");
  c.format = (f != nullptr && std::strcmp(f, "jsonl") == 0) ? StatsConfig::Format::kJsonl : StatsConfig::Format::kText;
  c.request_log = env_flag("DS41H_STATS_REQUEST_LOG", false);
  c.debug = env_flag("DS41H_STATS_DEBUG", false);
  const char* p = std::getenv("DS41H_STATS_PROM_PATH");
  c.prom_path = p != nullptr ? p : "";
  return c;
}

Stats::Stats(const StatsConfig& cfg, FILE* out) : cfg_(cfg), out_(out) {}

void Stats::on_step(const SchedOut& so, double step_ms, bool native, int mega, StepGate gate) {
  if (!cfg_.enabled || !so.has_plan || so.plan.work.empty()) return;
  bool has_pf = false, has_dec = false;
  for (const auto& w : so.plan.work) {
    if (w.kind == "prefill") has_pf = true;
    else if (w.kind == "decode") has_dec = true;
  }
  if (!has_pf && !has_dec) return;
  ++steps_;
  ++cum_steps_;
  new_reqs_ += (int64_t)so.new_reqs.size();
  cum_new_reqs_ += (int64_t)so.new_reqs.size();
  if (has_pf) {
    ++prefill_steps_;
    ++cum_prefill_steps_;
    for (const auto& w : so.plan.work)
      if (w.kind == "prefill") {
        prefill_rows_ += w.n;
        cum_prefill_rows_ += w.n;
      }
  }
  if (has_dec) {
    ++decode_steps_;
    ++cum_decode_steps_;
    const int gi = (int)gate;
    if (gi >= 0 && gi < 7) {
      ++gate_[gi];
      ++cum_gate_[gi];
    }
    decode_ms_sum_ += step_ms;
    cum_decode_ms_sum_ += step_ms;
    if (native) {
      ++native_decode_steps_;
      ++cum_native_decode_steps_;
    }
    if (mega >= 0) {
      ++mega_decode_steps_;
      ++cum_mega_decode_steps_;
    }
    int k = -1;
    for (const auto& w : so.plan.work)
      if (w.kind == "decode") {
        const int wk = (int)(w.n - 1);
        if (k < 0) k = wk;
      }
    if (k >= 0 && k < 9) ++k_steps_[k];
  }
  if (has_pf && has_dec) {
    ++mixed_steps_;
    ++cum_mixed_steps_;
  }
  for (const auto& w : so.plan.work) {
    if (w.kind != "decode" && w.kind != "prefill") continue;
    ReqStat& r = reqs_[w.rid];
    if (w.kind == "decode") {
      ++r.decode_steps;
      if (native) ++r.native_steps;
      if (mega >= 0) ++r.mega_steps;
      if (gate == StepGate::kEligibleExecuted || gate == StepGate::kEligibleRefused) ++r.mega_eligible_steps;
      if (gate == StepGate::kEligibleExecuted) ++r.mega_executed_steps;
    } else {
      ++r.prefill_steps;
    }
  }
}

void Stats::on_update(const SchedOut& so, const UpdateOut& u, double now) {
  if (!cfg_.enabled) return;
  std::vector<Rid> dec_work;
  if (so.has_plan)
    for (const auto& w : so.plan.work)
      if (w.kind == "decode") dec_work.push_back(w.rid);
  for (const auto& kv : u.outputs) {
    const v1::EngineCoreOutputs& e = kv.second;
    const double ts = e.timestamp;
    for (const auto& o : e.outputs) {
      if (o.new_token_ids.empty() && o.finish_reason == v1::FR_NONE) continue;
      ReqStat& r = reqs_[o.request_id];
      if (o.events) {
        for (const auto& ev : *o.events) {
          if (ev.type == 1) r.queued = ev.timestamp;   // EngineCoreEventType.QUEUED
          else if (ev.type == 2) r.sched = ev.timestamp;   // EngineCoreEventType.SCHEDULED
        }
      }
      const int64_t n = (int64_t)o.new_token_ids.size();
      if (n > 0) {
        if (r.out_tokens == 0 && r.first_out <= 0.0) r.first_out = ts;
        r.out_tokens += n;
        r.interval_tokens += n;
        if (r.interval_first <= 0.0) r.interval_first = ts;
        r.interval_last = ts;
        if (std::find(dec_work.begin(), dec_work.end(), o.request_id) != dec_work.end()) {
          gen_tokens_ += n;
          cum_gen_tokens_ += n;
        }
      }
      if (o.prefill_stats) {
        const v1::PrefillStats& p = *o.prefill_stats;
        r.prompt = p.num_prompt_tokens;
        r.cached = p.num_cached_tokens;
        r.computed = p.num_computed_tokens;
        prefill_cached_tokens_ += p.num_cached_tokens;
        cum_prefill_cached_tokens_ += p.num_cached_tokens;
        prefill_computed_tokens_ += p.num_computed_tokens;
        cum_prefill_computed_tokens_ += p.num_computed_tokens;
        if (r.queued > 0.0 && ts > r.queued) ttft_s_.push_back(ts - r.queued);
        if (r.sched > 0.0 && ts > r.sched)
          prefill_rates_.push_back((double)p.num_computed_tokens / (ts - r.sched));
      }
      if (o.finish_reason != v1::FR_NONE) {
        const char* f = finish_name(o.finish_reason);
        ++cum_finish_[f];
        r.finished = true;
        if (r.interval_last > r.interval_first)
          req_rates_.push_back((double)r.interval_tokens / (r.interval_last - r.interval_first));
        if (cfg_.request_log) log_request(o.request_id, r, f);
        reqs_.erase(o.request_id);
      }
    }
  }
  (void)now;
}

void Stats::on_abort(const std::vector<Rid>& rids, double now) {
  if (!cfg_.enabled || !cfg_.request_log) return;
  for (const auto& rid : rids) {
    auto it = reqs_.find(rid);
    if (it == reqs_.end() || it->second.finished) continue;
    ReqStat& r = it->second;
    r.finished = true;
    ++cum_finish_["abort"];
    if (r.interval_last > r.interval_first)
      req_rates_.push_back((double)r.interval_tokens / (r.interval_last - r.interval_first));
    log_request(rid, r, "abort");
    reqs_.erase(it);
  }
  (void)now;
}

bool Stats::maybe_emit(double now, int64_t running, int64_t waiting, double kv_usage,
                       const std::map<std::string, int64_t>& refusals) {
  if (!cfg_.enabled) return false;
  for (const auto& kv : refusals) cum_refusals_[kv.first] = kv.second;
  if (interval_start_ < 0.0) {
    interval_start_ = now;
    return false;
  }
  const double elapsed = now - interval_start_;
  if (elapsed < cfg_.interval_s) return false;

  // Per-request speeds of this interval: active requests still publishing and ones that finished in it.
  for (auto& kv : reqs_) {
    ReqStat& r = kv.second;
    if (r.interval_tokens > 0 && r.interval_last > r.interval_first)
      req_rates_.push_back((double)r.interval_tokens / (r.interval_last - r.interval_first));
    r.interval_tokens = 0;
    r.interval_first = r.interval_last = 0.0;
  }
  const double mean_req = mean_of(req_rates_);
  const double p50 = percentile(req_rates_, 0.50);
  const double p95 = percentile(req_rates_, 0.95);
  const double gen_rate = (double)gen_tokens_ / elapsed;
  const double accept = decode_steps_ > 0 ? (double)gen_tokens_ / (double)decode_steps_ : 0.0;
  const double step_ms = decode_steps_ > 0 ? decode_ms_sum_ / (double)decode_steps_ : 0.0;
  const double k3 = decode_steps_ > 0 ? 100.0 * (double)k_steps_[3] / (double)decode_steps_ : 0.0;
  const double k7 = decode_steps_ > 0 ? 100.0 * (double)k_steps_[7] / (double)decode_steps_ : 0.0;
  const double native_pct = decode_steps_ > 0 ? 100.0 * (double)native_decode_steps_ / (double)decode_steps_ : 0.0;
  const bool have_mega = mega_decode_steps_ > 0;
  const double mega_pct = have_mega ? 100.0 * (double)mega_decode_steps_ / (double)decode_steps_ : 0.0;
  const double pf_rate = (double)prefill_rows_ / elapsed;
  const double pf_mean = mean_of(prefill_rates_);
  const double pf_hit = (prefill_cached_tokens_ + prefill_computed_tokens_) > 0
                            ? 100.0 * (double)prefill_cached_tokens_ /
                                  (double)(prefill_cached_tokens_ + prefill_computed_tokens_)
                            : 0.0;
  const double ttft_p50 = percentile(ttft_s_, 0.50);
  const double ttft_p95 = percentile(ttft_s_, 0.95);

  if (cfg_.format == StatsConfig::Format::kJsonl) {
    std::fprintf(out_,
                 "{\"event\":\"interval\",\"t\":%.6f,\"interval_s\":%.3f,"
                 "\"decode\":{\"steps\":%lld,\"gen_tokens\":%lld,\"gen_tok_s\":%.1f,\"mean_req_tok_s\":%.1f,"
                 "\"req_p50_tok_s\":%.1f,\"req_p95_tok_s\":%.1f,\"accept_tok_per_step\":%.3f,\"step_ms\":%.3f,"
                 "\"k3\":%.1f,\"k7\":%.1f,\"native_pct\":%.1f,\"mega_pct\":%s,\"kv_used\":%.3f,"
                 "\"mega_gate\":{\"eligible_executed\":%lld,\"eligible_refused\":%lld,\"not_eligible\":%lld,"
                 "\"missing_graph\":%lld,\"unsupported_spec\":%lld,\"other\":%lld}},"
                 "\"prefill\":{\"new_reqs\":%lld,\"uncached_tokens\":%lld,\"cached_tokens\":%lld,\"prefill_tok_s\":%.1f,"
                 "\"mean_req_pf_tok_s\":%.1f,\"cache_hit_pct\":%.1f,\"ttft_p50_s\":%.3f,\"ttft_p95_s\":%.3f},"
                 "\"runtime\":{\"running\":%lld,\"waiting\":%lld},"
                 "\"mixed_steps\":%lld}\n",
                 now, elapsed, (long long)decode_steps_, (long long)gen_tokens_, gen_rate, mean_req, p50, p95, accept,
                 step_ms, k3, k7, native_pct,
                 have_mega ? (std::to_string((long long)(mega_pct + 0.5)) + "%").c_str() : "\"NA\"",
                 kv_usage, (long long)gate_[(int)StepGate::kEligibleExecuted],
                 (long long)gate_[(int)StepGate::kEligibleRefused], (long long)gate_[(int)StepGate::kNotEligible],
                 (long long)gate_[(int)StepGate::kMissingGraph], (long long)gate_[(int)StepGate::kUnsupportedSpec],
                 (long long)gate_[(int)StepGate::kOther],
                 (long long)new_reqs_, (long long)prefill_rows_, (long long)prefill_cached_tokens_, pf_rate, pf_mean,
                 pf_hit, ttft_p50, ttft_p95, (long long)running, (long long)waiting, (long long)mixed_steps_);
  } else {
    std::fprintf(out_,
                 "[DS41H] Decode batch: running=%lld, waiting=%lld, gen=%.1f tok/s, mean_req=%.1f tok/s, "
                 "req_p50=%.1f tok/s, req_p95=%.1f tok/s, accept=%.2f tok/step, step=%.2fms, k3=%.0f%%, k7=%.0f%%, "
                 "native=%.0f%%, mega=%s, mega_gate=exec:%lld/ref:%lld/not:%lld/graph:%lld/spec:%lld/other:%lld, "
                 "kv_used=%.1f%%\n",
                 (long long)running, (long long)waiting, gen_rate, mean_req, p50, p95, accept, step_ms, k3, k7,
                 native_pct,
                 have_mega ? (std::to_string((long long)(mega_pct + 0.5)) + "%").c_str() : "NA",
                 (long long)gate_[(int)StepGate::kEligibleExecuted], (long long)gate_[(int)StepGate::kEligibleRefused],
                 (long long)gate_[(int)StepGate::kNotEligible], (long long)gate_[(int)StepGate::kMissingGraph],
                 (long long)gate_[(int)StepGate::kUnsupportedSpec], (long long)gate_[(int)StepGate::kOther],
                 100.0 * kv_usage);
    if (prefill_rows_ > 0 || new_reqs_ > 0 || !prefill_rates_.empty() || !ttft_s_.empty())
      std::fprintf(out_,
                   "[DS41H] Prefill batch: new_reqs=%lld, uncached_tokens=%lld, cached_tokens=%lld, prefill=%.1f tok/s, "
                   "mean_req_pf=%.1f tok/s, cache_hit=%.1f%%, ttft_p50=%.2fs, ttft_p95=%.2fs, running_decode=%lld, "
                   "waiting=%lld\n",
                   (long long)new_reqs_, (long long)prefill_rows_, (long long)prefill_cached_tokens_, pf_rate, pf_mean,
                   pf_hit, ttft_p50, ttft_p95, (long long)running, (long long)waiting);
  }

  if (cfg_.debug) {
    std::string line = "[DS41H] Native refusal deltas:";
    int n = 0;
    for (const auto& kv : refusals) {
      const auto it = last_refusals_.find(kv.first);
      const int64_t prev = it == last_refusals_.end() ? 0 : it->second;
      if (kv.second == prev) continue;
      line += " " + kv.first + "=" + std::to_string(kv.second - prev);
      last_refusals_[kv.first] = kv.second;
      if (++n >= 12) break;
    }
    if (n > 0) std::fprintf(out_, "%s\n", line.c_str());
  }
  write_prom(running, waiting, kv_usage);
  clear_interval();
  interval_start_ = now;
  return true;
}

void Stats::flush_final(double now) {
  if (!cfg_.enabled || final_done_) return;
  final_done_ = true;
  if (interval_start_ < 0.0 || now - interval_start_ < cfg_.interval_s) interval_start_ = now - cfg_.interval_s - 1.0;
  maybe_emit(now, 0, 0, 0.0, std::map<std::string, int64_t>());
}

void Stats::clear_interval() {
  steps_ = new_reqs_ = decode_steps_ = prefill_steps_ = mixed_steps_ = 0;
  prefill_rows_ = gen_tokens_ = native_decode_steps_ = mega_decode_steps_ = 0;
  std::fill(std::begin(gate_), std::end(gate_), 0);
  std::fill(std::begin(k_steps_), std::end(k_steps_), 0);
  prefill_cached_tokens_ = prefill_computed_tokens_ = 0;
  decode_ms_sum_ = 0.0;
  req_rates_.clear();
  prefill_rates_.clear();
  ttft_s_.clear();
}

void Stats::log_request(const Rid& rid, ReqStat& r, const char* finish) const {
  const double ttft = (r.queued > 0.0 && r.first_out > 0.0) ? r.first_out - r.queued : 0.0;
  const double prefill = (r.sched > 0.0 && r.first_out > r.sched)
                             ? (double)r.computed / (r.first_out - r.sched)
                             : 0.0;
  const double decode = (r.last_out > r.first_out)
                            ? (double)std::max<int64_t>(0, r.out_tokens - 1) / (r.last_out - r.first_out)
                            : 0.0;
  const double e2e = r.queued > 0.0 ? r.last_out - r.queued : 0.0;
  const double accept = r.decode_steps > 0 ? (double)std::max<int64_t>(0, r.out_tokens - 1) / (double)r.decode_steps : 0.0;
  const double mega_hit = r.mega_eligible_steps > 0
                              ? 100.0 * (double)r.mega_executed_steps / (double)r.mega_eligible_steps
                              : 0.0;
  if (cfg_.format == StatsConfig::Format::kJsonl) {
    std::fprintf(out_,
                 "{\"event\":\"request_complete\",\"id\":\"%s\",\"prompt\":%lld,\"cached\":%lld,\"computed\":%lld,"
                 "\"output\":%lld,\"ttft_s\":%.6f,\"prefill_tok_s\":%.1f,\"decode_tok_s\":%.1f,\"e2e_s\":%.6f,"
                 "\"accept_tok_per_step\":%.3f,\"mega_eligible_hit_pct\":%.1f,\"finish\":\"%s\"}\n",
                 json_escape(rid).c_str(), (long long)r.prompt, (long long)r.cached, (long long)r.computed,
                 (long long)r.out_tokens, ttft, prefill, decode, e2e, accept, mega_hit, finish);
  } else {
    std::fprintf(out_,
                 "[DS41H] Request complete: id=%s, prompt=%lld, cached=%lld, computed=%lld, output=%lld, ttft=%.2fs, "
                 "prefill=%.1f tok/s, decode=%.1f tok/s, e2e=%.2fs, accept=%.2f, mega_eligible_hit=%.0f%%, finish=%s\n",
                 rid.c_str(), (long long)r.prompt, (long long)r.cached, (long long)r.computed,
                 (long long)r.out_tokens, ttft, prefill, decode, e2e, accept, mega_hit, finish);
  }
}

void Stats::write_prom(int64_t running, int64_t waiting, double kv_usage) {
  if (cfg_.prom_path.empty()) return;
  std::string s;
  char b[512];
  auto add = [&](const char* line) { s += line; };
  auto addf = [&](const char* format, long long v) {
    std::snprintf(b, sizeof(b), format, v);
    s += b;
  };
  auto addd = [&](const char* format, double v) {
    std::snprintf(b, sizeof(b), format, v);
    s += b;
  };
  add("# TYPE ds41h_stats_enabled gauge\n");
  add("ds41h_stats_enabled 1\n");
  add("# TYPE ds41h_steps_total counter\n");
  addf("ds41h_steps_total %lld\n", (long long)cum_steps_);
  add("# TYPE ds41h_generation_tokens_total counter\n");
  addf("ds41h_generation_tokens_total %lld\n", (long long)cum_gen_tokens_);
  add("# TYPE ds41h_decode_steps_total counter\n");
  addf("ds41h_decode_steps_total %lld\n", (long long)cum_decode_steps_);
  add("# TYPE ds41h_native_decode_steps_total counter\n");
  addf("ds41h_native_decode_steps_total %lld\n", (long long)cum_native_decode_steps_);
  add("# TYPE ds41h_embedded_decode_steps_total counter\n");
  addf("ds41h_embedded_decode_steps_total %lld\n", (long long)(cum_decode_steps_ - cum_native_decode_steps_));
  add("# TYPE ds41h_mega_decode_steps_total counter\n");
  addf("ds41h_mega_decode_steps_total %lld\n", (long long)cum_mega_decode_steps_);
  add("# TYPE ds41h_prefill_steps_total counter\n");
  addf("ds41h_prefill_steps_total %lld\n", (long long)cum_prefill_steps_);
  add("# TYPE ds41h_mixed_steps_total counter\n");
  addf("ds41h_mixed_steps_total %lld\n", (long long)cum_mixed_steps_);
  add("# TYPE ds41h_prefill_tokens_total counter\n");
  addf("ds41h_prefill_tokens_total %lld\n", (long long)cum_prefill_rows_);
  add("# TYPE ds41h_prefill_cached_tokens_total counter\n");
  addf("ds41h_prefill_cached_tokens_total %lld\n", (long long)cum_prefill_cached_tokens_);
  add("# TYPE ds41h_new_requests_total counter\n");
  addf("ds41h_new_requests_total %lld\n", (long long)cum_new_reqs_);
  add("# TYPE ds41h_decode_step_seconds gauge\n");
  addd("ds41h_decode_step_seconds %.6f\n",
      cum_decode_steps_ > 0 ? cum_decode_ms_sum_ / (double)cum_decode_steps_ / 1e3 : 0.0);
  add("# TYPE ds41h_requests_running gauge\n");
  addf("ds41h_requests_running %lld\n", (long long)running);
  add("# TYPE ds41h_requests_waiting gauge\n");
  addf("ds41h_requests_waiting %lld\n", (long long)waiting);
  add("# TYPE ds41h_kv_cache_usage_ratio gauge\n");
  addd("ds41h_kv_cache_usage_ratio %.6f\n", kv_usage);
  if (!cum_finish_.empty()) add("# TYPE ds41h_requests_finished_total counter\n");
  for (const auto& kv : cum_finish_) {
    std::snprintf(b, sizeof(b), "ds41h_requests_finished_total{finish=\"%s\"} %lld\n", kv.first.c_str(),
                  (long long)kv.second);
    s += b;
  }
  if (!cum_refusals_.empty()) add("# TYPE ds41h_native_refusals_total counter\n");
  for (const auto& kv : cum_refusals_) {
    std::snprintf(b, sizeof(b), "ds41h_native_refusals_total{reason=\"%s\"} %lld\n", kv.first.c_str(),
                  (long long)kv.second);
    s += b;
  }
  add("# TYPE ds41h_megakernel_gate_total counter\n");
  for (int i = 0; i < 7; ++i) {
    if (i == (int)StepGate::kNone) continue;
    std::snprintf(b, sizeof(b), "ds41h_megakernel_gate_total{gate=\"%s\"} %lld\n", gate_name((StepGate)i),
                  (long long)cum_gate_[i]);
    s += b;
  }
  const std::string tmp = cfg_.prom_path + ".tmp";
  if (FILE* f = std::fopen(tmp.c_str(), "w")) {
    std::fwrite(s.data(), 1, s.size(), f);
    std::fclose(f);
    std::rename(tmp.c_str(), cfg_.prom_path.c_str());
  }
}

void Stats::reset() {
  reqs_.clear();
  clear_interval();
  cum_steps_ = cum_new_reqs_ = cum_decode_steps_ = cum_prefill_steps_ = cum_mixed_steps_ = 0;
  cum_prefill_rows_ = cum_gen_tokens_ = cum_native_decode_steps_ = cum_mega_decode_steps_ = 0;
  std::fill(std::begin(cum_gate_), std::end(cum_gate_), 0);
  cum_prefill_cached_tokens_ = cum_prefill_computed_tokens_ = 0;
  cum_decode_ms_sum_ = 0.0;
  cum_finish_.clear();
  cum_refusals_.clear();
  last_refusals_.clear();
  interval_start_ = -1.0;
  final_done_ = false;
}

}  // namespace core
}  // namespace fpr
