#pragma once
// Pure host-side DFlash2 / DMTP tap configuration and discrete bucket-aware cutoff policy.
// Compiled into vxspec (host library) so both the CUDA runtime (`src/spec/dflash2_cuda.cu`)
// and host-only CI / ASan unit tests exercise the exact same policy math.
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#include "platform/platform.h"

namespace vx::spec::dflash2 {

inline constexpr int kNumTapLayers = 5;

// Shared topology eligibility check for standalone DFlash2 / DMTP attachment
// (all tap layers must reside on one rank: single-card or single-clique TP+EP).
inline bool topology_allows_attach(bool has_multi_stages, size_t n_planned_stages, bool planned_tp_ep) {
  return !has_multi_stages || planned_tp_ep || (n_planned_stages <= 1);
}

// Host-side checkpoint geometry (CUDA-free, shared by planner, serving, and dflash2_engine.cuh).
struct CheckpointShape {
  int layers = 5;
  int hidden_size = 2560;
  int intermediate_size = 7680;
  int q_heads = 32;
  int kv_heads = 8;
  int head_dim = 128;
  int block_size = 8;
  bool has_block_size = false;
  bool loaded_from_file = false;
};

// Exact per-slot fp16 KV cache footprint of a DFlash2 / DMTP draft engine.
// Shared directly between split_plan.cpp and dflash2_engine.cuh so planner and allocator never drift.
inline uint64_t kv_bytes_per_slot(int layers, int kv_heads, int head_dim, int max_ctx) {
  const uint64_t l = static_cast<uint64_t>(std::max(1, layers));
  const uint64_t kv_dim = static_cast<uint64_t>(std::max(1, kv_heads)) *
                          static_cast<uint64_t>(std::max(1, head_dim));
  const uint64_t ctx = static_cast<uint64_t>(std::max(1, max_ctx));
  return l * 2ull * ctx * kv_dim * 2ull;  // layers * (K + V) * max_ctx * kv_dim * sizeof(fp16)
}

inline uint64_t estimate_engine_vram_bytes(const CheckpointShape& shape, int max_req_slots,
                                           int max_ctx, bool q4_on) {
  const uint64_t weights_b = q4_on ? 580'000'000ull
                                   : (shape.hidden_size >= 2560 ? 1'150'000'000ull : 920'000'000ull);
  const uint64_t kv_slots = static_cast<uint64_t>(std::clamp(max_req_slots > 0 ? max_req_slots : 1, 1, 16));
  const int eff_ctx = std::max(4096, max_ctx);
  const uint64_t kv_b = kv_slots * kv_bytes_per_slot(shape.layers, shape.kv_heads, shape.head_dim, eff_ctx);
  const uint64_t ws_b = (kv_slots > 1) ? 380'000'000ull : 240'000'000ull;
  return weights_b + kv_b + ws_b;
}

inline bool parse_checkpoint_shape_json(std::string_view text, CheckpointShape& out) {
  const size_t n = text.size();
  size_t i = 0;
  auto skip_ws = [&]() {
    while (i < n && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) ++i;
  };
  auto read_string = [&](std::string& dst) -> bool {
    dst.clear();
    if (i >= n || text[i] != '"') return false;
    ++i;
    while (i < n) {
      const char ch = text[i++];
      if (ch == '"') return true;
      if (ch == '\\') {
        if (i >= n) return false;
        const char esc = text[i++];
        if (esc == 'u') {
          if (i + 4 > n) return false;
          i += 4;
          dst.push_back('?');
        } else {
          dst.push_back(esc);
        }
      } else {
        dst.push_back(ch);
      }
    }
    return false;
  };
  auto parse_pos_int = [](std::string_view tok, int lo, int hi, int& val) -> bool {
    if (tok.empty()) return false;
    uint64_t acc = 0;
    for (char ch : tok) {
      if (ch < '0' || ch > '9') return false;
      acc = acc * 10ull + static_cast<uint64_t>(ch - '0');
      if (acc > static_cast<uint64_t>(hi)) return false;
    }
    if (acc < static_cast<uint64_t>(lo)) return false;
    val = static_cast<int>(acc);
    return true;
  };

  skip_ws();
  if (i >= n || text[i] != '{') return false;

  int best_prio[7] = {99, 99, 99, 99, 99, 99, 99};
  auto record_field = [&](std::string_view key, std::string_view tok, int prio) {
    int idx = -1, lo = 1, hi = 1;
    if (key == "num_hidden_layers") { idx = 0; lo = 1; hi = 64; }
    else if (key == "hidden_size") { idx = 1; lo = 16; hi = 65536; }
    else if (key == "intermediate_size") { idx = 2; lo = 16; hi = 262144; }
    else if (key == "num_attention_heads") { idx = 3; lo = 1; hi = 512; }
    else if (key == "num_key_value_heads") { idx = 4; lo = 1; hi = 512; }
    else if (key == "head_dim") { idx = 5; lo = 16; hi = 1024; }
    else if (key == "block_size") { idx = 6; lo = 2; hi = 16; }
    else return;
    if (prio >= best_prio[idx]) return;
    int v = 0;
    if (!parse_pos_int(tok, lo, hi, v)) return;
    best_prio[idx] = prio;
    switch (idx) {
      case 0: out.layers = v; break;
      case 1: out.hidden_size = v; break;
      case 2: out.intermediate_size = v; break;
      case 3: out.q_heads = v; break;
      case 4: out.kv_heads = v; break;
      case 5: out.head_dim = v; break;
      case 6: out.block_size = v; out.has_block_size = true; break;
      default: break;
    }
  };

  struct Frame {
    bool is_obj = true;
    bool expect_key = true;
    bool after_colon = false;
  };
  std::vector<Frame> stk;
  int obj_depth = 0;
  int arr_depth = 0;
  int cfg_obj_depth = -1;
  std::string cur_key;
  std::string tmp_str;

  auto finish_value = [&]() {
    if (!stk.empty() && stk.back().is_obj) {
      stk.back().after_colon = false;
      stk.back().expect_key = true;
    }
    cur_key.clear();
  };

  while (i < n) {
    skip_ws();
    if (i >= n) break;
    const char ch = text[i];
    if (ch == '{') {
      const bool enter_cfg = (obj_depth == 1 && arr_depth == 0 && !stk.empty() &&
                              stk.back().is_obj && stk.back().after_colon &&
                              (cur_key == "dflash_config" || cur_key == "draft_config"));
      if (!stk.empty() && stk.back().is_obj && stk.back().after_colon) {
        stk.back().after_colon = false;
        stk.back().expect_key = true;
      }
      cur_key.clear();
      ++i;
      ++obj_depth;
      if (enter_cfg) cfg_obj_depth = obj_depth;
      stk.push_back(Frame{true, true, false});
    } else if (ch == '}') {
      ++i;
      if (stk.empty() || !stk.back().is_obj) return false;
      if (obj_depth == cfg_obj_depth) cfg_obj_depth = -1;
      --obj_depth;
      stk.pop_back();
      if (stk.empty()) break;
    } else if (ch == '[') {
      if (!stk.empty() && stk.back().is_obj && stk.back().after_colon) {
        stk.back().after_colon = false;
        stk.back().expect_key = true;
      }
      cur_key.clear();
      ++i;
      ++arr_depth;
      stk.push_back(Frame{false, false, false});
    } else if (ch == ']') {
      ++i;
      if (stk.empty() || stk.back().is_obj) return false;
      --arr_depth;
      stk.pop_back();
    } else if (ch == ',') {
      ++i;
      if (!stk.empty() && stk.back().is_obj) {
        stk.back().expect_key = true;
        stk.back().after_colon = false;
      }
      cur_key.clear();
    } else if (ch == ':') {
      ++i;
      if (!stk.empty() && stk.back().is_obj) {
        stk.back().expect_key = false;
        stk.back().after_colon = true;
      }
    } else if (ch == '"') {
      if (!stk.empty() && stk.back().is_obj && stk.back().expect_key) {
        if (!read_string(cur_key)) return false;
        stk.back().expect_key = false;
      } else {
        if (!read_string(tmp_str)) return false;
        finish_value();
      }
    } else {
      const size_t start = i;
      while (i < n && text[i] != ',' && text[i] != '}' && text[i] != ']' &&
             text[i] != ' ' && text[i] != '\t' && text[i] != '\r' && text[i] != '\n') {
        ++i;
      }
      const std::string_view tok = text.substr(start, i - start);
      if (arr_depth == 0 && !stk.empty() && stk.back().is_obj && stk.back().after_colon) {
        const int prio = (obj_depth == 1) ? 0 : ((obj_depth == 2 && cfg_obj_depth == 2) ? 1 : 2);
        record_field(cur_key, tok, prio);
      }
      finish_value();
    }
  }
  out.loaded_from_file = true;
  return true;
}

inline CheckpointShape read_checkpoint_shape(const std::string& model_dir, int fallback_hidden = 0) {
  CheckpointShape out;
  if (fallback_hidden > 0) out.hidden_size = fallback_hidden;
  if (model_dir.empty()) return out;
  std::error_code ec;
  std::filesystem::path p = vx::platform::utf8_path(model_dir);
  if (std::filesystem::is_regular_file(p, ec)) {
    p = p.parent_path() / "config.json";
  } else {
    const auto sl = model_dir.size();
    constexpr std::string_view kSuf = ".safetensors";
    if (sl >= kSuf.size() && model_dir.compare(sl - kSuf.size(), kSuf.size(), kSuf) == 0) {
      p = p.parent_path() / "config.json";
    } else {
      p = p / "config.json";
    }
  }
  std::ifstream f(p);
  if (!f) return out;
  std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  if (text.empty()) return out;
  CheckpointShape parsed;
  if (fallback_hidden > 0) parsed.hidden_size = fallback_hidden;
  if (parse_checkpoint_shape_json(text, parsed)) return parsed;
  return out;
}

struct TapConfig {
  std::array<int, kNumTapLayers> layers = {5, 15, 25, 35, 45};
  bool attn_mix = false;

  int slot_for_layer(int layer) const {
    for (int i = 0; i < kNumTapLayers; ++i)
      if (layers[static_cast<size_t>(i)] == layer) return i;
    return -1;
  }
  bool is_tap_layer(int layer) const { return slot_for_layer(layer) >= 0; }
  bool is_last_tap_layer(int layer) const { return layers[kNumTapLayers - 1] == layer; }
};

struct TapConfigInputs {
  int hidden_size = 0;
  int target_body_layers = 0;
  std::string env_tap_mode;
  std::string env_tap_layers;
  bool have_model_cfg = false;
  bool cfg_has_tap_attn_mix = false;
  bool cfg_tap_attn_mix = false;
  std::array<int, kNumTapLayers> cfg_tap_layers = {5, 15, 25, 35, 45};
};

// Resolves tap mode (attn_mix vs hc4_mean) and the 5 tap layer indices from env overrides,
// checkpoint config.json metadata, and model-architecture defaults; throws std::runtime_error
// on malformed env values, out-of-range layer indices, or non-strictly-ascending layers.
TapConfig resolve_tap_config_from_inputs(const TapConfigInputs& in);

struct DmtpBucketCostParams {
  bool dmtp_full = false;
  int cutoff_mode = 2;  // 2 = discrete bucket expected-tok/ms optimizer, else cumulative cutoff
  bool dmtp_bucket_cost = true;
  bool legacy_cost = false;
  bool b12_on = true;
  float r2_ms = 12.1f;
  float r3_ms = 0.0f;   // 0 = fall back to r4_ms (legacy callers without R=3 bucket)
  float r4_ms = 14.3f;
  float r8_ms = 17.6f;
  float r12_ms = 0.0f;  // 0 = fall back to r16_ms (legacy callers without R=12 bucket)
  float r16_ms = 23.8f;
  float t0_ms = 9.0f;
  float trow_ms = 0.85f;
  float gamma = 1.0f;
  float cutoff = 0.05f;
  double draft_wait_ms = 1.0;
};

// Online EWMA tracker for target verify bucket latencies {R<=2, R=3, R=4, R<=8, R<=12, R>12}.
// Respects explicit env overrides (env_locked[i]) and rejects startup/GC spike outliers.
struct DmtpBucketEwma {
  static constexpr int kNumBuckets = 6;  // 0: R<=2, 1: R=3, 2: R=4, 3: R<=8, 4: R<=12, 5: R>12
  float r_ms[kNumBuckets] = {6.40f, 6.75f, 7.10f, 9.30f, 11.40f, 13.50f};
  uint32_t count[kNumBuckets] = {0, 0, 0, 0, 0, 0};
  bool env_locked[kNumBuckets] = {false, false, false, false, false, false};
  float alpha = 0.08f;

  static int bucket_index(int r_rows) {
    if (r_rows <= 2) return 0;
    if (r_rows == 3) return 1;
    if (r_rows == 4) return 2;
    if (r_rows <= 8) return 3;
    if (r_rows <= 12) return 4;
    return 5;
  }

  void init(float r2, float r3, float r4, float r8, float r16,
            bool lock2 = false, bool lock3 = false, bool lock4 = false,
            bool lock8 = false, bool lock16 = false,
            float r12 = 0.0f, bool lock12 = false);
  void observe(int r_bucket, double verify_ms);
  void fill_params(DmtpBucketCostParams& p) const;
  double estimate_rows_ms(int rows) const;
};

// Computes the optimal number of DMTP continuation tokens (0..lim) to append after MTP T1.
// `raw_toks` and `raw_probs` must each have at least `lim` elements.
int choose_dmtp_ext_len(const DmtpBucketCostParams& p,
                        float t1_prob,
                        const int32_t* raw_toks,
                        const float* raw_probs,
                        int lim,
                        int32_t eos_token);

// A zero-extra-latency sibling branch placed in an unused slot of the already-chosen verify bucket.
// `chain_ext_idx` in [0, n_ext): attaches `token` as a rank-2 sibling of `ext[chain_ext_idx]`
// (i.e. child of chain node `1 + chain_ext_idx`, where node 0=root, node 1=T1, node 2=ext[0], ...).
struct DmtpFreeSlotBranch {
  int chain_ext_idx = 0;
  int32_t token = -1;
  float path_q = 0.0f;
  float ev = 0.0f;
};

// Selects up to `min(free_slots, max_branches)` highest-EV rank-2 sibling branches that fit
// inside the chosen verify bucket `verify_bucket_rows` without crossing to a larger bucket.
std::vector<DmtpFreeSlotBranch> choose_dmtp_free_slot_branches(
    float t1_prob,
    const int32_t* ext_toks,
    const float* ext_probs,
    const int32_t* alt_toks,
    const float* alt_probs,
    int n_ext,
    int verify_bucket_rows,
    int max_branches,
    float gamma,
    float min_branch_ev,
    int32_t eos_token);

struct DmtpBatchItemPolicy {
  float t1_prob = 0.0f;
  const int32_t* raw_toks = nullptr;
  const float* raw_probs = nullptr;
  int lim = 0;
  int32_t eos_token = -1;
  float gamma = 1.0f;
};

// Jointly optimizes per-request continuation lengths across N concurrent requests sharing ONE
// target verify bucket R in {2..max_total_rows} (exact globally optimal greedy knapsack per bucket).
std::vector<int> choose_dmtp_batch_ext_lens(
    const std::vector<DmtpBatchItemPolicy>& items,
    const DmtpBucketEwma& batch_ewma,
    int max_total_rows,
    double draft_exec_ms,
    bool dmtp_full,
    int cutoff_mode,
    float cutoff);

}  // namespace vx::spec::dflash2
