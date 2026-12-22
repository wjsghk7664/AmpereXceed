#pragma once
// Wave 2 (Pillar 5C) — Skinny MoE small-M (M = 1..16) fused Gate+Up+SwiGLU -> FitqAct128
// & SM-scaled Split-K / down-projection grid policy + CPU reference parity helper.
// Pure C++20 header with zero CUDA runtime dependency (compiles cleanly under -DVX_CUDA=OFF).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "quant/fitq.h"

namespace vx::kern::hc3 {

struct SkinnyMoeFitqPlan {
  bool use_fused_gu_swiglu = false;  // Fuse silu(g)*u + FitqAct128 inside small-M FITQ GU kernel
  int gu_sk = 1;                     // Split-K factor for FITQ GU kernel (1, 2, or 4)
  int dn_gy = 1;                     // SM-scaled Y grid dimension for FITQ down kernel
};

// Compute SM-scaled Split-K factor for small-M FITQ Gate+Up kernels and Y-grid for FITQ Down kernels.
// Scales cleanly across variable SM counts (68 RTX 3080 / 80-82 RTX 3090 / 108 A100 / 128+ Ada/Hopper/Blackwell)
// and across 1x / 2x / 3x / 4x EP topologies (extending Split-K across rows = 3..8 on 4x EP).
inline SkinnyMoeFitqPlan plan_skinny_moe_fitq(int sm_count,
                                              int rows,
                                              int cells,
                                              int n_embd,
                                              int n_ff,
                                              int ep_world,
                                              bool fitq_gu_ok,
                                              bool fitq_dn_ok,
                                              bool default_or_lossless,
                                              bool strict_det,
                                              bool env_fused_on) noexcept {
  SkinnyMoeFitqPlan out{};
  const int sms = (sm_count > 0) ? sm_count : 80;
  const int world = std::max(1, ep_world);

  // Down-projection SM-scaled grid Y: each CTA covers 32 output rows -> x_ctas = ceil(n_embd / 32).
  // Scale dn_gy with sm_count so total active CTAs fill full SM waves across 68 / 80 / 108 / 128+ SMs.
  const int x_ctas = std::max(1, (n_embd + 31) / 32);
  const int target_dn_ctas = std::max(sms, (rows <= 2 ? sms * 2 : sms * 3));
  const int raw_gy = (target_dn_ctas + x_ctas - 1) / x_ctas;
  const int max_gy = std::max(1, std::min(cells, (rows <= 2) ? 6 : 8));
  out.dn_gy = fitq_dn_ok ? std::clamp(raw_gy, 1, max_gy) : 1;

  // Fused Gate+Up+SwiGLU -> FitqAct128 eligibility (small-M M = 1..16).
  // Requires n_ff % 128 == 0 and n_embd % 128 == 0 so each CTA owns one exact 128-channel FitqAct128 block.
  const bool geom_ok = (rows >= 1 && rows <= 16) && (n_ff > 0 && (n_ff % 128) == 0) &&
                       (n_embd > 0 && (n_embd % 128) == 0);
  if (!fitq_gu_ok || !geom_ok || !env_fused_on || !default_or_lossless || strict_det) {
    out.use_fused_gu_swiglu = false;
    out.gu_sk = 1;
    return out;
  }

  out.use_fused_gu_swiglu = true;

  // Each fused CTA owns 1 b_ff (128 channels) x 1 expert (approx active_experts = ceil(cells / max(1, rows/2))).
  // On 4x EP, per-rank active experts shrink ~4x, so rows = 3..8 are still CTA-starved without Split-K!
  const int nb_ff = n_ff / 128;
  const int est_active_exp = std::max(1, (cells + std::max(1, rows / 2) - 1) / std::max(1, rows / 2));
  const int base_ctas = nb_ff * est_active_exp;
  const int nb_k = n_embd / 128;
  const int wave_target = (world >= 2 && rows <= 8) ? (sms * 3) : (sms * 2);

  if (nb_k >= 8 && base_ctas * 4 <= wave_target && (rows <= 2 || (world >= 2 && rows <= 8))) {
    out.gu_sk = 4;
  } else if (nb_k >= 4 && base_ctas * 2 <= wave_target && (rows <= 4 || (world >= 2 && rows <= 12))) {
    out.gu_sk = 2;
  } else {
    out.gu_sk = 1;
  }
  return out;
}

// Host-side mirror of FitqAct128 (144 bytes == 4 * sizeof(block_q8_1)) for CPU reference parity testing.
struct alignas(16) HostFitqAct128 {
  float scale = 0.0f;
  float sum_a = 0.0f;
  uint32_t pad[2] = {0u, 0u};
  int32_t qs[32] = {};
};
static_assert(sizeof(HostFitqAct128) == 144, "HostFitqAct128 must match 144-byte FitqAct128 layout");

// Pure CPU reference matching:
//   h[i] = silu(gate[i]) * up[i]  for i in 0..127
//   rot128_fwd(h) = fwht128(h * s_128)
//   quantize int8 [-127, 127] into FitqAct128 (identical to fitq_k::quant_act128_in_reg).
inline HostFitqAct128 skinny_moe_swiglu_fitq_act128_ref(const float gate[128], const float up[128]) {
  float v[128];
  for (int i = 0; i < 128; ++i) {
    const float g = gate[i];
    const float silu = g / (1.0f + std::exp(-g));
    v[i] = silu * up[i];
  }
  vx::quant::fitq::rot128_fwd(v);

  float mx = 0.0f;
  for (int i = 0; i < 128; ++i) {
    const float a = std::fabs(v[i]);
    if (a > mx) mx = a;
  }
  const float scale = (mx > 0.0f && std::isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && std::isfinite(mx)) ? (127.0f / mx) : 0.0f;

  HostFitqAct128 dst{};
  dst.scale = scale;
  dst.pad[0] = 0u;
  dst.pad[1] = 0u;

  int32_t total_sum = 0;
  for (int lane = 0; lane < 32; ++lane) {
    int q[4];
    for (int k = 0; k < 4; ++k) {
      const float scaled = v[lane * 4 + k] * inv_s;
      const int qi = static_cast<int>(std::nearbyint(scaled));
      q[k] = std::clamp(qi, -127, 127);
    }
    const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[0]))) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[1]))) << 8) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[2]))) << 16) |
                       (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q[3]))) << 24);
    dst.qs[lane] = static_cast<int32_t>(u);
    total_sum += q[0] + q[1] + q[2] + q[3];
  }
  dst.sum_a = static_cast<float>(total_sum);
  return dst;
}

}  // namespace vx::kern::hc3
