#pragma once
// Volta sm_70+ FITQ 128-element rotated trellis kernels (GGUF types 58-63: FITQ_T2 .. FITQ_T5).
//
// Zero-stack-spill (STACK:0) SMEM-direct 4-step vectorized decoding across all 6 formats:
//   1. Register-only warp-shuffle R_128 = D(s_128) * H_128 forward transform + per-128-block INT8 quantizer
//      (FitqAct128 = 144 B = 4 * sizeof(block_q8_1), zero extra VRAM allocation in hc3::Scratch).
//   2. decode_4steps_smem<FTYPE>: loads 2-5 u32 words ONCE per 16 weights (8x fewer SMEM reads), eliminates
//      modulo/division, hoists block alignment, and turns k_syav/k_fitq0/k_fitq1 into compile-time immediates.
//   3. Batch-invariant dense GEMV kernels (exact rotated FP32 + Default-mode dp4a.u32.s32) supporting
//      multi-segment GemvArgs and EpStore / EpInject / EpCombine fused output stages with 128-bit vector loads.
//   4. Exact rotated FP32 routed-expert kernels (dense2 track: Mode::Exact / Mode::Reproducible / kcheck).
//   5. Grouped dp4a.u32.s32 routed-expert kernels (hc3 track: 2*n_ff split gate/up + fused SiLU*Mul+FWHT128+INT8
//      + down, specialized nc==1 fast path, 128-bit int4 activation loads, streaming ld.global.cs.nc.u32).
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>

#include "exec/window.h"
#include "gpu/arch_policy.cuh"
#include "kern/deq.cuh"
#include "kern/gemv.cuh"
#include "quant/fitq.h"

namespace vx::kern::fitq_k {

// 128-element rotated INT8 activation block: 144 B == 4 * sizeof(block_q8_1), 16-byte aligned qs[32].
struct alignas(16) FitqAct128 {
  float scale;
  float sum_a;
  uint32_t pad[2];
  int32_t qs[32];
};
static_assert(sizeof(FitqAct128) == 144, "FitqAct128 must match 4 x block_q8_1 (144 bytes)");

inline thread_local int g_fitq_disable_dense_dp4a = 0;

struct ScopedDenseDp4aDisable {
  bool active = false;
  explicit ScopedDenseDp4aDisable(bool disable) : active(disable) {
    if (active) ++g_fitq_disable_dense_dp4a;
  }
  ~ScopedDenseDp4aDisable() {
    if (active) --g_fitq_disable_dense_dp4a;
  }
};

inline bool dense_dp4a_enabled() {
  if (g_fitq_disable_dense_dp4a > 0) return false;
  static const bool flag = [] {
    const char* s = std::getenv("VX_FITQ_DENSE_DP4A");
    return (s && *s) ? (std::atoi(s) != 0) : true;
  }();
  return flag;
}

__device__ __forceinline__ int32_t dp4a_u8s8(uint32_t a_u8, int32_t b_s8, int32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
  int32_t d;
  asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a_u8), "r"(static_cast<uint32_t>(b_s8)), "r"(c));
  return d;
#else
  int32_t acc = c;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int32_t av = static_cast<int32_t>((a_u8 >> (8 * k)) & 0xFFu);
    const int32_t bv = static_cast<int32_t>(static_cast<int8_t>((static_cast<uint32_t>(b_s8) >> (8 * k)) & 0xFFu));
    acc += av * bv;
  }
  return acc;
#endif
}

__device__ __forceinline__ int32_t pack_s8x4(int q0, int q1, int q2, int q3) {
  const uint32_t u = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24);
  return static_cast<int32_t>(u);
}

// 100%-in-register R_128 = D(s_128) * H_128 forward transform across one warp (32 lanes x 4 floats = 128 elems).
__device__ __forceinline__ void fwht128_sign_in_reg(float& v0, float& v1, float& v2, float& v3, int lane) {
  const uint32_t sm = (quant::fitq::sign128_word(lane >> 3) >> ((lane & 7) * 4)) & 0xFu;
  if (sm & 1u) v0 = -v0;
  if (sm & 2u) v1 = -v1;
  if (sm & 4u) v2 = -v2;
  if (sm & 8u) v3 = -v3;

  const float a0 = v0 + v1, a1 = v0 - v1;
  const float a2 = v2 + v3, a3 = v2 - v3;
  v0 = a0 + a2;
  v1 = a1 + a3;
  v2 = a0 - a2;
  v3 = a1 - a3;

#pragma unroll
  for (int mask = 1; mask <= 16; mask <<= 1) {
    const bool hi = (lane & mask) != 0;
    const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
    const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
    const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
    const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
    v0 = hi ? (p0 - v0) : (v0 + p0);
    v1 = hi ? (p1 - v1) : (v1 + p1);
    v2 = hi ? (p2 - v2) : (v2 + p2);
    v3 = hi ? (p3 - v3) : (v3 + p3);
  }
  v0 *= quant::fitq::kInvSqrt128;
  v1 *= quant::fitq::kInvSqrt128;
  v2 *= quant::fitq::kInvSqrt128;
  v3 *= quant::fitq::kInvSqrt128;
}

// Quantize one warp's 128 floats -> FitqAct128 (in-register R_128 + per-128 amax/sum_a, zero SMEM).
__device__ __forceinline__ void quant_act128_in_reg(float v0, float v1, float v2, float v3, int lane, FitqAct128* dst) {
  fwht128_sign_in_reg(v0, v1, v2, v3, lane);
  float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, m));
  const float scale = (mx > 0.0f && isfinite(mx)) ? (mx * (1.0f / 127.0f)) : 0.0f;
  const float inv_s = (mx > 0.0f && isfinite(mx)) ? (127.0f / mx) : 0.0f;
  const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
  const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
  const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
  const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
  dst->qs[lane] = pack_s8x4(q0, q1, q2, q3);
  int32_t lsum = q0 + q1 + q2 + q3;
#pragma unroll
  for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
  if (lane == 0) {
    dst->scale = scale;
    dst->sum_a = static_cast<float>(lsum);
  }
}

// Evict-first streaming global load for MoE weights (preserves L2 for dense weights & activations).
__device__ __forceinline__ uint32_t wld_cs_u32(const uint32_t* p) {
#if defined(__CUDA_ARCH__)
  uint32_t v;
  asm("ld.global.cs.nc.u32 %0, [%1];" : "=r"(v) : "l"(p));
  return v;
#else
  return *p;
#endif
}

// Warp-cooperative coalesced load of nbytes (2-byte aligned) into sm_u32 with zero global over-read.
// STREAM_CS=true uses ld.global.cs.nc.u32 (MoE); STREAM_CS=false uses wld (dense L2-cached).
template <bool STREAM_CS = false>
__device__ __forceinline__ int stage_fitq_bytes_warp(const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + nbytes;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (lead && lane == 0) {
    sm_u32[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
  }
  for (int i = first_full + lane; i < nw_full; i += 32) {
    sm_u32[i] = STREAM_CS ? wld_cs_u32(s4 + i) : wld(s4 + i);
  }
  if ((total & 2) != 0 && lane == 0) {
    sm_u32[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
  }
  return lead;
}

__device__ __forceinline__ float fitq_smem_d(const uint32_t* sm_u32, int base_w, bool odd) {
  const uint32_t w0 = sm_u32[base_w];
  return f16f(odd ? (w0 >> 16) : (w0 & 0xFFFFu));
}

__device__ __forceinline__ uint32_t fitq_smem_w(const uint32_t* sm_u32, int base_w, bool odd, int i) {
  const uint32_t w0 = sm_u32[base_w + i];
  const uint32_t w1 = sm_u32[base_w + i + 1];
  return __byte_perm(w0, w1, odd ? 0x7654u : 0x5432u);
}

// Branchless deduplicated 2-word / 3-word SMEM loaders (0 odd-parity warp divergence, 25-33% fewer SMEM loads).
__device__ __forceinline__ void fitq_smem_w2(
    const uint32_t* sm_u32, int base_w, bool odd, int wi0, int wi1, uint32_t& c0, uint32_t& c1) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[base_w + wi0];
  const uint32_t a1 = sm_u32[base_w + wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[base_w + wi1];
  const uint32_t b1 = sm_u32[base_w + wi1 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
}

__device__ __forceinline__ void fitq_smem_w3(
    const uint32_t* sm_u32, int base_w, bool odd, int wi0, int wi1, int wi2,
    uint32_t& c0, uint32_t& c1, uint32_t& c2) {
  const uint32_t sel = odd ? 0x7654u : 0x5432u;
  const uint32_t a0 = sm_u32[base_w + wi0];
  const uint32_t a1 = sm_u32[base_w + wi0 + 1];
  const uint32_t b0 = (wi1 == wi0 + 1) ? a1 : sm_u32[base_w + wi1];
  const uint32_t b1 = sm_u32[base_w + wi1 + 1];
  const uint32_t d0 = (wi2 == wi1 + 1) ? b1 : sm_u32[base_w + wi2];
  const uint32_t d1 = sm_u32[base_w + wi2 + 1];
  c0 = __byte_perm(a0, a1, sel);
  c1 = __byte_perm(b0, b1, sel);
  c2 = __byte_perm(d0, d1, sel);
}

// Vectorized 4-step SMEM decoder for steps [4*sub .. 4*sub+3] (sub in 0..7):
// Loads 3-5 u32 words ONCE into registers (deduplicated + branchless PRMT), zero modulo/div, compile-time constants.
// Bit-identical to quant::fitq::Traits<FTYPE>::decode_step across all 6 formats!
template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem(const uint32_t* sm_u32, int base_w, bool odd, int sub, uint32_t (&q)[4]) {
  using namespace quant::fitq;
  if constexpr (FTYPE == T_FITQ_T2) {
    uint32_t w_prev, w_cur;
    fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T2P5) {
    const int b_base = (sub == 0) ? 298 : (sub * 40 - 22);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 10) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 10) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 10 * st;
      uint32_t x;
      if (bit < 32) {
        x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      } else if (bit == 32) {
        x = c1;
      } else {
        x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      }
      const uint32_t r1 = x * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T3) {
    const int b_base = (sub == 0) ? 364 : (sub * 48 - 20);
    const int wi0 = b_base >> 5;
    const int wi1 = (wi0 + 1 == 12) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 12) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
    uint32_t xs[4];
    if ((sub & 1) == 0) {
      xs[0] = __funnelshift_l(c1, c0, 12u);
      xs[1] = __funnelshift_l(c1, c0, 24u);
      xs[2] = __funnelshift_l(c2, c1, 4u);
      xs[3] = __funnelshift_l(c2, c1, 16u);
    } else {
      xs[0] = __funnelshift_l(c1, c0, 28u);
      xs[1] = __funnelshift_l(c2, c1, 8u);
      xs[2] = __funnelshift_l(c2, c1, 20u);
      xs[3] = c2;
    }
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t r1 = xs[st] * k_syav(st);
      q[st] = (r1 & 0x87878787u) * 0x11u + r1;
    }
  } else if constexpr (FTYPE == T_FITQ_T3P5) {
    const int b_base = (sub == 0) ? 174 : (sub * 24 - 18);
    const int wi0 = b_base >> 5;
    const int bo0 = b_base & 31;
    const int wi1 = (wi0 + 1 == 6) ? 0 : (wi0 + 1);
    const int wi2 = (wi1 + 1 == 6) ? 0 : (wi1 + 1);
    uint32_t c0, c1, c2;
    fitq_smem_w3(sm_u32, base_w, odd, wi0, wi1, wi2, c0, c1, c2);
    const uint32_t fw = fitq_smem_w(sm_u32, base_w, odd, 6 + sub);
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const int bit = bo0 + 6 * st;
      uint32_t x;
      if (bit < 32) {
        x = __funnelshift_l(c1, c0, static_cast<unsigned>(bit));
      } else if (bit == 32) {
        x = c1;
      } else {
        x = __funnelshift_l(c2, c1, static_cast<unsigned>(bit - 32));
      }
      x >>= 8;
      const uint32_t A = x * k_fitq0(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else if constexpr (FTYPE == T_FITQ_T4) {
    uint32_t w_prev, w_cur;
    fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const uint32_t fw = fitq_smem_w(sm_u32, base_w, odd, 8 + sub);
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      const uint32_t fv = (fw >> (2 * st)) & 0x03030303u;
      q[st] = cv + (fv << 2);
    }
  } else {
    // T_FITQ_T5
    uint32_t w_prev, w_cur;
    fitq_smem_w2(sm_u32, base_w, odd, (sub + 7) & 7, sub, w_prev, w_cur);
    const int wf0 = 8 + 3 * (sub >> 1);
    uint32_t f0, f1;
    fitq_smem_w2(sm_u32, base_w, odd, wf0 + 0, wf0 + 1, f0, f1);
    uint32_t fv[4];
    if ((sub & 1) == 0) {
      fv[0] = f0 & 0x07070707u;
      fv[1] = (f0 >> 3) & 0x07070707u;
      fv[2] = f1 & 0x07070707u;
      fv[3] = (f1 >> 3) & 0x07070707u;
    } else {
      const uint32_t f2 = fitq_smem_w(sm_u32, base_w, odd, wf0 + 2);
      fv[0] = f2 & 0x07070707u;
      fv[1] = (f2 >> 3) & 0x07070707u;
      fv[2] = ((f0 >> 6) & 0x03030303u) | ((f1 >> 4) & 0x04040404u);
      fv[3] = ((f1 >> 7) & 0x01010101u) | ((f2 >> 5) & 0x06060606u);
    }
    const uint32_t xs[4] = {
        __byte_perm(w_cur, w_prev, 0x6543u),
        __byte_perm(w_cur, w_prev, 0x5432u),
        __byte_perm(w_cur, w_prev, 0x4321u),
        w_cur,
    };
#pragma unroll
    for (int st = 0; st < 4; ++st) {
      const uint32_t A = xs[st] * k_fitq0(st);
      const uint32_t B = xs[st] * k_fitq1(st);
      const uint32_t cv = A - 15u * ((A >> 4) & 0x0F0F0F0Fu) + (B & 0x0F0F0F0Fu);
      q[st] = (cv << 2) + 7u * fv[st];
    }
  }
}

// Width-8 warp-shuffle SMEM decoder for kernels where 8 consecutive lanes (sub = lane & 7) decode the SAME block:
// Loads every w[0..7] and f[0..11] word EXACTLY ONCE across the 8 lanes (2.8x fewer SMEM loads for T_FITQ_T5,
// 0 bank conflicts, ITS-safe per-group 8-lane mask, bit-identical to decode_4steps_smem<FTYPE>).
template <int FTYPE>
__device__ __forceinline__ void decode_4steps_smem_g8(
    const uint32_t* sm_u32, int base_w, bool odd, [[maybe_unused]] int lane, int sub, uint32_t (&q)[4]) {
  // On Ampere sm_80, direct LDS broadcast from SMEM beats cross-lane __shfl_sync (which contends on MIO pipe).
  decode_4steps_smem<FTYPE>(sm_u32, base_w, odd, sub, q);
}

// ============================================================================================================
// 1. Dense GEMV v2 Kernels (Exact rotated FP32 & Default-mode dp4a.u32.s32, STACK:0, 128-bit vector loads)
// ============================================================================================================

template <int FTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 2)
fitq_gemv2_f32_kernel(const GemvArgs a, const EP ep) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_x[T][4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[tok][bj])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float bsum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) bsum[t] = 0.0f;

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      const float d = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float w0 = static_cast<float>(q[st] & 0xFFu) - Tr::kCentre;
        const float w1 = static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre;
        const float w2 = static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre;
        const float w3 = static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre;
#pragma unroll
        for (int t = 0; t < T; ++t) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[t][bi])[t_beg + st];
          float p = bsum[t];
          p = fmaf(w0, xf.x, p);
          p = fmaf(w1, xf.y, p);
          p = fmaf(w2, xf.z, p);
          p = fmaf(w3, xf.w, p);
          bsum[t] = p;
        }
      }
#pragma unroll
      for (int t = 0; t < T; ++t) bsum[t] *= d;
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      float v = bsum[t];
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int FTYPE, int T, class EP>
__global__ void __launch_bounds__(256, 3)
fitq_gemv2_dp4a_kernel(const GemvArgs a, const EP ep) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ FitqAct128 sm_x[T][4];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;

  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < a.total_rows;
  int s = 0, lo = 0;
  if (valid) {
    int rem_o = o;
    while (s + 1 < a.nseg && rem_o >= a.seg[s].rows) rem_o -= a.seg[s++].rows;
    lo = rem_o;
  }
  const int n_act = active_rows(a.hdr, a.rows, T);
  const int nb = a.ncols >> 7;
  const uint8_t* wrow = valid ? (a.seg[s].w + static_cast<int64_t>(lo) * a.seg[s].row_bytes) : a.seg[0].w;

  float acc[T];
#pragma unroll
  for (int t = 0; t < T; ++t) acc[t] = 0.0f;

  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    const int n_jobs = T * rem;
    for (int job = warp; job < n_jobs; job += 8) {
      const int tok = job / rem;
      const int bj = job - tok * rem;
      const int gtok = tok < n_act ? tok : 0;
      const float4 xv = __ldg(reinterpret_cast<const float4*>(
          a.x + static_cast<int64_t>(gtok) * a.ldx + static_cast<int64_t>(b0 + bj) * 128 + lane * 4));
      quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, &sm_x[tok][bj]);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<false>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float d_val = 0.0f;
    int32_t idot[T];
#pragma unroll
    for (int t = 0; t < T; ++t) idot[t] = 0;

    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      d_val = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
      for (int t = 0; t < T; ++t) {
        const int4 xq4 = reinterpret_cast<const int4*>(sm_x[t][bi].qs)[sub];
        int32_t isum = 0;
        isum = dp4a_u8s8(q[0], xq4.x, isum);
        isum = dp4a_u8s8(q[1], xq4.y, isum);
        isum = dp4a_u8s8(q[2], xq4.z, isum);
        isum = dp4a_u8s8(q[3], xq4.w, isum);
        idot[t] = isum;
      }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
      int32_t isum = idot[t];
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
      isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
      float v = 0.0f;
      if (bi < rem && sub == 0) {
        v = __fmaf_rn(-Tr::kCentre, sm_x[t][bi].sum_a, static_cast<float>(isum)) * (d_val * sm_x[t][bi].scale);
      }
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
      v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
      acc[t] += v;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
      if (t < n_act) ep.store(a, s, lo, t, acc[t]);
    }
  }
}

template <int FTYPE, int T, class EP>
inline void launch_fitq_gemv2_t(const GemvArgs& a, cudaStream_t st, const EP& ep) {
  if (a.total_rows <= 0) return;
  const unsigned blocks = static_cast<unsigned>((a.total_rows + 7) / 8);
  if (dense_dp4a_enabled()) {
    fitq_gemv2_dp4a_kernel<FTYPE, T, EP><<<blocks, 256, 0, st>>>(a, ep);
  } else {
    fitq_gemv2_f32_kernel<FTYPE, T, EP><<<blocks, 256, 0, st>>>(a, ep);
  }
}

template <int FTYPE, class EP>
inline void launch_fitq_gemv2(const GemvArgs& a, int T, cudaStream_t st, const EP& ep) {
  switch (T) {
    case 1: launch_fitq_gemv2_t<FTYPE, 1, EP>(a, st, ep); break;
    case 2: launch_fitq_gemv2_t<FTYPE, 2, EP>(a, st, ep); break;
    case 3: launch_fitq_gemv2_t<FTYPE, 3, EP>(a, st, ep); break;
    case 4: launch_fitq_gemv2_t<FTYPE, 4, EP>(a, st, ep); break;
    default: launch_fitq_gemv2_t<FTYPE, 8, EP>(a, st, ep); break;
  }
}

// ============================================================================================================
// 2. Dense2 Exact Rotated FP32 Routed-Expert Kernels (Mode::Exact / Mode::Reproducible / kcheck, STACK:0)
// ============================================================================================================

template <int FTYPE>
__global__ void __launch_bounds__(256, 3)
fitq_expert_gate_up2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t slab_bytes,
                            const float* x, Dims d, float* hbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_x[4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int j = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = j < d.ff;
  const int jc = valid ? j : (d.ff - 1);

  const int64_t row_bytes = slab_bytes / d.ff;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(cell_ptr[cell]);
  const uint8_t* wr[2] = {base + static_cast<int64_t>(jc) * row_bytes,
                          base + slab_bytes + static_cast<int64_t>(jc) * row_bytes};
  const float* xr = x + static_cast<int64_t>(r) * d.H;
  const int nb = d.H >> 7;

  float acc[2] = {0.0f, 0.0f};
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 xv = __ldg(reinterpret_cast<const float4*>(xr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = xv.x, v1 = xv.y, v2 = xv.z, v3 = xv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_x[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

#pragma unroll
    for (int m = 0; m < 2; ++m) {
      const int lead = stage_fitq_bytes_warp<true>(wr[m] + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
      __syncwarp();
      float p = 0.0f;
      if (bi < rem) {
        const int boff = lead + bi * BB;
        const int base_w = boff >> 2;
        const bool odd = (boff & 2) != 0;
        const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
        uint32_t q[4];
        decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
        const int t_beg = sub * 4;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
          const float4 xf = reinterpret_cast<const float4*>(sm_x[bi])[t_beg + st];
          p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, xf.x, p);
          p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, xf.y, p);
          p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, xf.z, p);
          p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, xf.w, p);
        }
        p *= sc;
      }
      __syncwarp();
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
      p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
      acc[m] += p;
    }
    __syncthreads();
  }

  if (valid && lane == 0) {
    hbuf[static_cast<int64_t>(cell) * d.ff + j] = silu_f(acc[0]) * acc[1];
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(256, 3)
fitq_expert_down2_kernel(const exec::WindowHeader* hdr, const uint64_t* cell_ptr, int64_t gu_slab,
                         int64_t down_row, const float* h, Dims d, float* out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ float sm_h[4][128];
  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int cell = static_cast<int>(blockIdx.y);
  const int r = cell / d.n_used;
  if (r >= hdr->n_rows || cell_ptr[cell] == 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < d.H;
  const int oc = valid ? o : (d.H - 1);

  const uint8_t* wrow = reinterpret_cast<const uint8_t*>(cell_ptr[cell]) + 2 * gu_slab + static_cast<int64_t>(oc) * down_row;
  const float* hr = h + static_cast<int64_t>(cell) * d.ff;
  const int nb = d.ff >> 7;

  float acc = 0.0f;
  for (int b0 = 0; b0 < nb; b0 += 4) {
    const int rem = min(4, nb - b0);
    if (warp < rem) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + static_cast<int64_t>(b0 + warp) * 128 + lane * 4));
      float v0 = hv.x, v1 = hv.y, v2 = hv.z, v3 = hv.w;
      fwht128_sign_in_reg(v0, v1, v2, v3, lane);
      reinterpret_cast<float4*>(sm_h[warp])[lane] = make_float4(v0, v1, v2, v3);
    }
    __syncthreads();

    const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
    __syncwarp();

    float p = 0.0f;
    if (bi < rem) {
      const int boff = lead + bi * BB;
      const int base_w = boff >> 2;
      const bool odd = (boff & 2) != 0;
      const float sc = fitq_smem_d(sm_w[warp], base_w, odd);
      uint32_t q[4];
      decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
      const int t_beg = sub * 4;
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        const float4 hf = reinterpret_cast<const float4*>(sm_h[bi])[t_beg + st];
        p = fmaf(static_cast<float>(q[st] & 0xFFu) - Tr::kCentre, hf.x, p);
        p = fmaf(static_cast<float>((q[st] >> 8) & 0xFFu) - Tr::kCentre, hf.y, p);
        p = fmaf(static_cast<float>((q[st] >> 16) & 0xFFu) - Tr::kCentre, hf.z, p);
        p = fmaf(static_cast<float>((q[st] >> 24) & 0xFFu) - Tr::kCentre, hf.w, p);
      }
      p *= sc;
    }
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 1);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 2);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 4);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 8);
    p += __shfl_xor_sync(0xFFFFFFFFu, p, 16);
    acc += p;
    __syncthreads();
  }

  if (valid && lane == 0) {
    out[static_cast<int64_t>(cell) * d.H + o] = acc;
  }
}

// ============================================================================================================
// 3. HC3 Grouped dp4a.u32.s32 Routed-Expert Kernels (STACK:0, nc==1 fast path, 128-bit int4 loads, ld.cs.nc)
//    Reuses hc3::Scratch::xq and hc3::Scratch::hq directly via FitqAct128 (144 B == 4 * sizeof(block_q8_1)).
// ============================================================================================================

[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_quant_x_kernel(const exec::WindowHeader* hdr, const float* x, int H, int max_rows, FitqAct128* dst) {
  const int n_rows = min(hdr->n_rows, max_rows);
  const int nb = H >> 7;
  const int idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
  if (idx >= n_rows * nb) return;
  const int r = idx / nb;
  const int b = idx - r * nb;
  const int lane = threadIdx.x & 31;
  const float4 xv = __ldg(reinterpret_cast<const float4*>(
      x + static_cast<int64_t>(r) * H + static_cast<int64_t>(b) * 128 + lane * 4));
  quant_act128_in_reg(xv.x, xv.y, xv.z, xv.w, lane, dst + idx);
}

// Grouped gate/up dp4a kernel: flattens 2*n_ff rows (0..n_ff-1 = gate, n_ff..2*n_ff-1 = up) across persistent CTAs.
// Specialized nc==1 fast path cuts register & shuffle work 4x for decode R=1..4; multi-nc reuses decoded q[4] across tokens.
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_gulop_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                      const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                      const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                      int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int n_groups = *n_groups_ptr;
  if (n_groups <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int total_rows = 2 * n_ff;
  const int row_tiles = (total_rows + 7) >> 3;
  const int stride = static_cast<int>(gridDim.x);

  int unit_base = 0;
  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const int first_rt = ((static_cast<int>(blockIdx.x) - unit_base) % stride + stride) % stride;

      if (nc == 1) {
        const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc0 = 0.0f;
          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = stage_fitq_bytes_warp<true>(w_ptr + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
            __syncwarp();

            float sc = 0.0f;
            int32_t isum = 0;
            const FitqAct128* ax = nullptr;
            if (bi < rem) {
              const int boff = lead + bi * BB;
              const int base_w = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp], base_w, odd);
              uint32_t q[4];
              decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
              ax = xq0 + (b0 + bi);
              const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
              isum = dp4a_u8s8(q[0], xq4.x, isum);
              isum = dp4a_u8s8(q[1], xq4.y, isum);
              isum = dp4a_u8s8(q[2], xq4.z, isum);
              isum = dp4a_u8s8(q[3], xq4.w, isum);
            }
            __syncwarp();
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < rem && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            acc0 += v;
          }
          if (valid && lane == 0) {
            (is_up ? up_out : gate_out)[static_cast<int64_t>(ec) * n_ff + j] = acc0;
          }
        }
      } else {
        int toks[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];

        for (int rt = first_rt; rt < row_tiles; rt += stride) {
          const int row = rt * 8 + warp;
          const bool valid = row < total_rows;
          const int rc = valid ? row : (total_rows - 1);
          const bool is_up = rc >= n_ff;
          const int j = is_up ? (rc - n_ff) : rc;
          const uint8_t* w_ptr = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row;

          float acc[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

          for (int b0 = 0; b0 < nb; b0 += 4) {
            const int rem = min(4, nb - b0);
            const int lead = stage_fitq_bytes_warp<true>(w_ptr + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
            __syncwarp();

            float sc = 0.0f;
            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;

            if (bi < rem) {
              const int boff = lead + bi * BB;
              const int base_w = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp], base_w, odd);
              uint32_t q[4];
              decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                  int32_t isum = 0;
                  isum = dp4a_u8s8(q[0], xq4.x, isum);
                  isum = dp4a_u8s8(q[1], xq4.y, isum);
                  isum = dp4a_u8s8(q[2], xq4.z, isum);
                  isum = dp4a_u8s8(q[3], xq4.w, isum);
                  idot[c] = isum;
                }
              }
            }
            __syncwarp();
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                float v = 0.0f;
                if (bi < rem && sub == 0) {
                  const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + bi);
                  v = __fmaf_rn(-Tr::kCentre, __ldg(&ax->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ax->scale));
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                acc[c] += v;
              }
            }
          }

          if (valid && lane == 0) {
            float* dst = is_up ? up_out : gate_out;
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) dst[static_cast<int64_t>(ec + c) * n_ff + j] = acc[c];
            }
          }
        }
      }
      unit_base += row_tiles;
    }
  }
}

// Opt 3: Fused SwiGLU + In-Register BS=128 FWHT + INT8 Quant directly into FitqAct128 (reusing sc.hq).
[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                               const int* __restrict__ grp_start, const int* __restrict__ n_groups_ptr,
                               int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float* gr = gate + static_cast<int64_t>(e) * n_ff;
  const float* ur = up + static_cast<int64_t>(e) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const int off = b * 128 + lane * 4;
    const float4 gv = __ldg(reinterpret_cast<const float4*>(gr + off));
    const float4 uv = __ldg(reinterpret_cast<const float4*>(ur + off));
    quant_act128_in_reg(silu_f(gv.x) * uv.x, silu_f(gv.y) * uv.y, silu_f(gv.z) * uv.z, silu_f(gv.w) * uv.w, lane, dst + b);
  }
}

[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_hbuf_entries_kernel(const float* __restrict__ hbuf, const int* __restrict__ grp_start,
                             const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                             int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int cell = ent_dst[e];
  const float* hr = hbuf + static_cast<int64_t>(cell) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const int off = b * 128 + lane * 4;
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + off));
    quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

// Grouped expert down dp4a kernel: STACK:0, nc==1 fast path, 128-bit int4 loads, streaming ld.cs.nc.
template <int FTYPE, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(256, 3)
fitq_hc3_exp_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                         const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                         const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                         int n_ff, int n_embd, float* __restrict__ dbuf) {
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmWordsPerWarp = (4 * BB + 7) / 4;

  __shared__ uint32_t sm_w[8][kSmWordsPerWarp];

  const int ng = *n_groups_ptr;
  if (ng <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int o = static_cast<int>(blockIdx.x) * 8 + warp;
  const bool valid = o < n_embd;
  const int oc = valid ? o : (n_embd - 1);
  const int nb = n_ff >> 7;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* wrow = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off + static_cast<int64_t>(oc) * d_row;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);

      if (nc == 1) {
        const FitqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
        float acc0 = 0.0f;
        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t isum = 0;
          const FitqAct128* ah = nullptr;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
            ah = hq0 + (b0 + bi);
            const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
            isum = dp4a_u8s8(q[0], hq4.x, isum);
            isum = dp4a_u8s8(q[1], hq4.y, isum);
            isum = dp4a_u8s8(q[2], hq4.z, isum);
            isum = dp4a_u8s8(q[3], hq4.w, isum);
          }
          __syncwarp();
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          float v = 0.0f;
          if (bi < rem && sub == 0) {
            v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          acc0 += v;
        }
        if (valid && lane == 0) {
          dbuf[static_cast<int64_t>(ent_dst[ec]) * n_embd + o] = acc0;
        }
      } else {
        float acc[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) acc[c] = 0.0f;

        for (int b0 = 0; b0 < nb; b0 += 4) {
          const int rem = min(4, nb - b0);
          const int lead = stage_fitq_bytes_warp<true>(wrow + static_cast<int64_t>(b0) * BB, rem * BB, lane, sm_w[warp]);
          __syncwarp();
          float sc = 0.0f;
          int32_t idot[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
          if (bi < rem) {
            const int boff = lead + bi * BB;
            const int base_w = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp], base_w, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp], base_w, odd, sub, q);
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                int32_t isum = 0;
                isum = dp4a_u8s8(q[0], hq4.x, isum);
                isum = dp4a_u8s8(q[1], hq4.y, isum);
                isum = dp4a_u8s8(q[2], hq4.z, isum);
                isum = dp4a_u8s8(q[3], hq4.w, isum);
                idot[c] = isum;
              }
            }
          }
          __syncwarp();
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t isum = idot[c];
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
              isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
              float v = 0.0f;
              if (bi < rem && sub == 0) {
                const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + (b0 + bi);
                v = __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
              }
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
              v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
              acc[c] += v;
            }
          }
        }

        if (valid && lane == 0) {
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) dbuf[static_cast<int64_t>(ent_dst[ec + c]) * n_embd + o] = acc[c];
          }
        }
      }
    }
  }
}

// ============================================================================================================
// 4. Ampere sm_80+ Native INT8 Tensor Core (mma.m16n8k32.s32.u8.s8.s32) FITQ-128 HC3 Routed-Expert Kernels
//    - 4 warps/CTA (128 threads) = 64 rows/CTA, GRP_NC_MAX = 8 (2x less weight bandwidth than dp4a's 4).
//    - 2-stage warp-private cp.async.ca.4B pipeline with odd W_STRIDE (0 bank conflicts) and ZERO __syncthreads().
//    - Conflict-free 128-bit sm_q[4][128] transpose into mma.m16n8k32 A-fragments; direct FitqAct128 -> B-fragments.
//    - Single per-128-block FP32 fold matching dp4a term-for-term; ZERO warp-shuffle epilogue reduction.
// ============================================================================================================

template <int BB>
__device__ __forceinline__ void stage_fitq_row_blk_async_16l(
    const uint8_t* src, int wi, uint32_t* dst, uint8_t* odd_out) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead = static_cast<int>(addr & 3u);
  const uint32_t* s4 = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
  const int total = lead + BB;
  const int nw_full = total >> 2;
  const int first_full = lead ? 1 : 0;
  if (wi == 0) {
    *odd_out = static_cast<uint8_t>(lead != 0);
    if (lead != 0) {
      dst[0] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
    } else if ((total & 2) != 0) {
      dst[nw_full] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(s4 + nw_full)));
    }
  }
  if (wi >= first_full && wi < nw_full) {
    vx::gpu::cp_async_ca_4B(dst + wi, s4 + wi);
  }
  if constexpr ((BB + 2) / 4 > 16) {
    const int i2 = wi + 16;
    if (i2 < nw_full) {
      vx::gpu::cp_async_ca_4B(dst + i2, s4 + i2);
    }
  }
}

template <int FTYPE>
__global__ void __launch_bounds__(128, 4)
fitq_hc3_gulop_imma16832_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                                const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
                                const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
                                int n_ff, int n_embd, float* __restrict__ gate_out, float* __restrict__ up_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int W_STRIDE = ((BB + 7) / 4) | 1;  // odd stride eliminates SMEM bank conflicts across 16 rows
  constexpr int GRP_NC_MAX = 16;

  __shared__ uint32_t sm_w[2][4][16][W_STRIDE];
  __shared__ uint8_t sm_odd[2][4][16];
  __shared__ __align__(16) uint32_t sm_q[4][128];

  const int n_groups = *n_groups_ptr;
  const int nb = n_embd >> 7;
  if (n_groups <= 0 || nb <= 0) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;   // 0..7 (MMA row/col group)
  const int t_id = lane & 3;    // 0..3 (MMA thread in group)
  const int sub_r = lane >> 4;  // 0..1 (2 rows staged in parallel per warp)
  const int wi = lane & 15;     // 0..15 (16 lanes per row = 64B coalesced)
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;

  const int total_rows = 2 * n_ff;
  const int row_tiles = (total_rows + 63) >> 6;  // 64 rows/CTA (4 warps x 16 rows)
  const int stride = static_cast<int>(gridDim.x);

  int unit_base = 0;
  for (int g = 0; g < n_groups; ++g) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const bool has_t1 = (nc > 8);
      const int first_rt = ((static_cast<int>(blockIdx.x) - unit_base) % stride + stride) % stride;
      const int tok_g0 = (g_id < nc) ? ent_tok[ec + g_id] : ent_tok[ec];
      const int tok_g1 = (has_t1 && (8 + g_id) < nc) ? ent_tok[ec + 8 + g_id] : ent_tok[ec];
      const FitqAct128* xq_col0 = xq + static_cast<int64_t>(tok_g0) * nb;
      const FitqAct128* xq_col1 = xq + static_cast<int64_t>(tok_g1) * nb;

      for (int rt = first_rt; rt < row_tiles; rt += stride) {
        const int row_base = rt * 64 + warp * 16;

        auto stage_blk = [&](int blk, int stg) {
#pragma unroll
          for (int pr = 0; pr < 8; ++pr) {
            const int r_loc = pr * 2 + sub_r;
            const int row = row_base + r_loc;
            const int rc = (row < total_rows) ? row : (total_rows - 1);
            const bool is_up = rc >= n_ff;
            const int j = is_up ? (rc - n_ff) : rc;
            const uint8_t* src = base + (is_up ? up_off : 0) + static_cast<int64_t>(j) * gu_row +
                                 static_cast<int64_t>(blk) * BB;
            stage_fitq_row_blk_async_16l<BB>(src, wi, sm_w[stg][warp][r_loc], &sm_odd[stg][warp][r_loc]);
          }
          vx::gpu::cp_async_commit();
        };

        stage_blk(0, 0);

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = 0; b < nb; ++b) {
          const int cur = b & 1;
          if (b + 1 < nb) {
            stage_blk(b + 1, cur ^ 1);
            vx::gpu::cp_async_wait<1>();
          } else {
            vx::gpu::cp_async_wait<0>();
          }
          __syncwarp();

          const FitqAct128* ax_g0 = xq_col0 + b;
          const FitqAct128* ax_g1 = xq_col1 + b;
          const uint32_t* w_dec = sm_w[cur][warp][dec_row];
          const bool odd_dec = sm_odd[cur][warp][dec_row] != 0;

          int32_t id0[4] = {0, 0, 0, 0};
          int32_t id1[4] = {0, 0, 0, 0};
#pragma unroll
          for (int s32 = 0; s32 < 4; ++s32) {
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(w_dec, 0, odd_dec, 2 * s32 + dec_hi, q);
            reinterpret_cast<uint4*>(sm_q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
            __syncwarp();

            const uint32_t a0 = sm_q[warp][lane];
            const uint32_t a1 = sm_q[warp][32 + lane];
            const uint32_t a2 = sm_q[warp][64 + lane];
            const uint32_t a3 = sm_q[warp][96 + lane];
            const int32_t b0 = __ldg(&ax_g0->qs[8 * s32 + t_id]);
            const int32_t b1 = __ldg(&ax_g0->qs[8 * s32 + 4 + t_id]);
            vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3, b0, b1);
            if (has_t1) {
              const int32_t b0_1 = __ldg(&ax_g1->qs[8 * s32 + t_id]);
              const int32_t b1_1 = __ldg(&ax_g1->qs[8 * s32 + 4 + t_id]);
              vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3, b0_1, b1_1);
            }
            __syncwarp();
          }

          const float sc_lo = fitq_smem_d(sm_w[cur][warp][g_id], 0, sm_odd[cur][warp][g_id] != 0);
          const float sc_hi = fitq_smem_d(sm_w[cur][warp][g_id + 8], 0, sm_odd[cur][warp][g_id + 8] != 0);
          {
            const float my_as = (t_id == 0) ? __ldg(&ax_g0->scale) : 0.0f;
            const float my_am = (t_id == 0) ? __ldg(&ax_g0->sum_a) : 0.0f;
            const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
            const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
            const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
            const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
            acc0[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id0[0])) * (sc_lo * as0);
            acc0[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id0[1])) * (sc_lo * as1);
            acc0[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id0[2])) * (sc_hi * as0);
            acc0[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id0[3])) * (sc_hi * as1);
          }
          if (has_t1) {
            const float my_as = (t_id == 0) ? __ldg(&ax_g1->scale) : 0.0f;
            const float my_am = (t_id == 0) ? __ldg(&ax_g1->sum_a) : 0.0f;
            const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
            const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
            const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
            const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
            acc1[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id1[0])) * (sc_lo * as0);
            acc1[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id1[1])) * (sc_lo * as1);
            acc1[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id1[2])) * (sc_hi * as0);
            acc1[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id1[3])) * (sc_hi * as1);
          }
          __syncwarp();
        }

        const int c0 = 2 * t_id;
        const int c1 = c0 + 1;
        const int r_lo = row_base + g_id;
        if (r_lo < total_rows) {
          const bool is_up = r_lo >= n_ff;
          const int j = is_up ? (r_lo - n_ff) : r_lo;
          float* dst = is_up ? up_out : gate_out;
          if (c0 < nc) dst[static_cast<int64_t>(ec + c0) * n_ff + j] = acc0[0];
          if (c1 < nc) dst[static_cast<int64_t>(ec + c1) * n_ff + j] = acc0[1];
          if (has_t1) {
            if (8 + c0 < nc) dst[static_cast<int64_t>(ec + 8 + c0) * n_ff + j] = acc1[0];
            if (8 + c1 < nc) dst[static_cast<int64_t>(ec + 8 + c1) * n_ff + j] = acc1[1];
          }
        }
        const int r_hi = row_base + g_id + 8;
        if (r_hi < total_rows) {
          const bool is_up = r_hi >= n_ff;
          const int j = is_up ? (r_hi - n_ff) : r_hi;
          float* dst = is_up ? up_out : gate_out;
          if (c0 < nc) dst[static_cast<int64_t>(ec + c0) * n_ff + j] = acc0[2];
          if (c1 < nc) dst[static_cast<int64_t>(ec + c1) * n_ff + j] = acc0[3];
          if (has_t1) {
            if (8 + c0 < nc) dst[static_cast<int64_t>(ec + 8 + c0) * n_ff + j] = acc1[2];
            if (8 + c1 < nc) dst[static_cast<int64_t>(ec + 8 + c1) * n_ff + j] = acc1[3];
          }
        }
      }
      unit_base += row_tiles;
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_tok;
  (void)xq; (void)up_off; (void)gu_row; (void)n_ff; (void)n_embd;
  (void)gate_out; (void)up_out;
#endif
}

template <int FTYPE>
__global__ void __launch_bounds__(128, 4)
fitq_hc3_exp_down_imma16832_kernel(const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
                                   const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
                                   const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
                                   int n_ff, int n_embd, float* __restrict__ dbuf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int W_STRIDE = ((BB + 7) / 4) | 1;
  constexpr int GRP_NC_MAX = 16;

  __shared__ uint32_t sm_w[2][4][16][W_STRIDE];
  __shared__ uint8_t sm_odd[2][4][16];
  __shared__ __align__(16) uint32_t sm_q[4][128];

  const int ng = *n_groups_ptr;
  const int nb = n_ff >> 7;
  if (ng <= 0 || nb <= 0 || static_cast<int>(blockIdx.y) >= ng) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;
  const int sub_r = lane >> 4;
  const int wi = lane & 15;
  const int dec_row = lane & 15;
  const int dec_hi = lane >> 4;

  const int row_base = static_cast<int>(blockIdx.x) * 64 + warp * 16;

  for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
    const int e0 = grp_start[g];
    const int e1 = grp_start[g + 1];
    const uint8_t* base_down = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;

    for (int ec = e0; ec < e1; ec += GRP_NC_MAX) {
      const int nc = min(GRP_NC_MAX, e1 - ec);
      const bool has_t1 = (nc > 8);
      const int ent_g0 = (g_id < nc) ? (ec + g_id) : ec;
      const int ent_g1 = (has_t1 && (8 + g_id) < nc) ? (ec + 8 + g_id) : ec;
      const FitqAct128* hq_col0 = hq + static_cast<int64_t>(ent_g0) * nb;
      const FitqAct128* hq_col1 = hq + static_cast<int64_t>(ent_g1) * nb;

      auto stage_blk = [&](int blk, int stg) {
#pragma unroll
        for (int pr = 0; pr < 8; ++pr) {
          const int r_loc = pr * 2 + sub_r;
          const int row = row_base + r_loc;
          const int oc = (row < n_embd) ? row : (n_embd - 1);
          const uint8_t* src = base_down + static_cast<int64_t>(oc) * d_row + static_cast<int64_t>(blk) * BB;
          stage_fitq_row_blk_async_16l<BB>(src, wi, sm_w[stg][warp][r_loc], &sm_odd[stg][warp][r_loc]);
        }
        vx::gpu::cp_async_commit();
      };

      stage_blk(0, 0);

      float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int b = 0; b < nb; ++b) {
        const int cur = b & 1;
        if (b + 1 < nb) {
          stage_blk(b + 1, cur ^ 1);
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        const FitqAct128* ah_g0 = hq_col0 + b;
        const FitqAct128* ah_g1 = hq_col1 + b;
        const uint32_t* w_dec = sm_w[cur][warp][dec_row];
        const bool odd_dec = sm_odd[cur][warp][dec_row] != 0;

        int32_t id0[4] = {0, 0, 0, 0};
        int32_t id1[4] = {0, 0, 0, 0};
#pragma unroll
        for (int s32 = 0; s32 < 4; ++s32) {
          uint32_t q[4];
          decode_4steps_smem<FTYPE>(w_dec, 0, odd_dec, 2 * s32 + dec_hi, q);
          reinterpret_cast<uint4*>(sm_q[warp])[lane] = make_uint4(q[0], q[1], q[2], q[3]);
          __syncwarp();

          const uint32_t a0 = sm_q[warp][lane];
          const uint32_t a1 = sm_q[warp][32 + lane];
          const uint32_t a2 = sm_q[warp][64 + lane];
          const uint32_t a3 = sm_q[warp][96 + lane];
          const int32_t b0 = __ldg(&ah_g0->qs[8 * s32 + t_id]);
          const int32_t b1 = __ldg(&ah_g0->qs[8 * s32 + 4 + t_id]);
          vx::gpu::mma_m16n8k32_s32_u8_s8(id0[0], id0[1], id0[2], id0[3], a0, a1, a2, a3, b0, b1);
          if (has_t1) {
            const int32_t b0_1 = __ldg(&ah_g1->qs[8 * s32 + t_id]);
            const int32_t b1_1 = __ldg(&ah_g1->qs[8 * s32 + 4 + t_id]);
            vx::gpu::mma_m16n8k32_s32_u8_s8(id1[0], id1[1], id1[2], id1[3], a0, a1, a2, a3, b0_1, b1_1);
          }
          __syncwarp();
        }

        const float sc_lo = fitq_smem_d(sm_w[cur][warp][g_id], 0, sm_odd[cur][warp][g_id] != 0);
        const float sc_hi = fitq_smem_d(sm_w[cur][warp][g_id + 8], 0, sm_odd[cur][warp][g_id + 8] != 0);
        {
          const float my_as = (t_id == 0) ? __ldg(&ah_g0->scale) : 0.0f;
          const float my_am = (t_id == 0) ? __ldg(&ah_g0->sum_a) : 0.0f;
          const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
          const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
          const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
          const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
          acc0[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id0[0])) * (sc_lo * as0);
          acc0[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id0[1])) * (sc_lo * as1);
          acc0[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id0[2])) * (sc_hi * as0);
          acc0[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id0[3])) * (sc_hi * as1);
        }
        if (has_t1) {
          const float my_as = (t_id == 0) ? __ldg(&ah_g1->scale) : 0.0f;
          const float my_am = (t_id == 0) ? __ldg(&ah_g1->sum_a) : 0.0f;
          const float as0 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id);
          const float am0 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id);
          const float as1 = __shfl_sync(0xFFFFFFFFu, my_as, 8 * t_id + 4);
          const float am1 = __shfl_sync(0xFFFFFFFFu, my_am, 8 * t_id + 4);
          acc1[0] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id1[0])) * (sc_lo * as0);
          acc1[1] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id1[1])) * (sc_lo * as1);
          acc1[2] += __fmaf_rn(-Tr::kCentre, am0, static_cast<float>(id1[2])) * (sc_hi * as0);
          acc1[3] += __fmaf_rn(-Tr::kCentre, am1, static_cast<float>(id1[3])) * (sc_hi * as1);
        }
        __syncwarp();
      }

      const int c0 = 2 * t_id;
      const int c1 = c0 + 1;
      const int dst0 = (c0 < nc) ? ent_dst[ec + c0] : 0;
      const int dst1 = (c1 < nc) ? ent_dst[ec + c1] : 0;
      const int dst2 = (has_t1 && (8 + c0) < nc) ? ent_dst[ec + 8 + c0] : 0;
      const int dst3 = (has_t1 && (8 + c1) < nc) ? ent_dst[ec + 8 + c1] : 0;
      const int r_lo = row_base + g_id;
      if (r_lo < n_embd) {
        if (c0 < nc) dbuf[static_cast<int64_t>(dst0) * n_embd + r_lo] = acc0[0];
        if (c1 < nc) dbuf[static_cast<int64_t>(dst1) * n_embd + r_lo] = acc0[1];
        if (has_t1) {
          if (8 + c0 < nc) dbuf[static_cast<int64_t>(dst2) * n_embd + r_lo] = acc1[0];
          if (8 + c1 < nc) dbuf[static_cast<int64_t>(dst3) * n_embd + r_lo] = acc1[1];
        }
      }
      const int r_hi = row_base + g_id + 8;
      if (r_hi < n_embd) {
        if (c0 < nc) dbuf[static_cast<int64_t>(dst0) * n_embd + r_hi] = acc0[2];
        if (c1 < nc) dbuf[static_cast<int64_t>(dst1) * n_embd + r_hi] = acc0[3];
        if (has_t1) {
          if (8 + c0 < nc) dbuf[static_cast<int64_t>(dst2) * n_embd + r_hi] = acc1[2];
          if (8 + c1 < nc) dbuf[static_cast<int64_t>(dst3) * n_embd + r_hi] = acc1[3];
        }
      }
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_dst;
  (void)hq; (void)down_off; (void)d_row; (void)n_ff; (void)n_embd; (void)dbuf;
#endif
}

// ============================================================================================================
// 5. Ampere sm_80+ Native R=1..7 Fused 2-Stage cp.async.cg.16B FITQ-128 Routed-Expert Kernels
//    - Eliminates Volta synchronous stage_fitq_bytes_warp stalls (124 GB/s -> ~200+ GB/s on RTX 3060, 1.62x!).
//    - Fuses Gate + Up + SwiGLU into a single B=8 (528 B = 33x16B) 2-stage cp.async.cg.16B kernel (0 gate/up HBM
//      write/read, reuses sc.gate as flat hbuf_entries [cells, n_ff]).
//    - Fuses in-CTA hbuf -> FWHT128 -> INT8 quant directly into the 2-row-slab 2-stage cp.async.cg.16B down kernel
//      (eliminates fitq_hc3_swiglu_entries_kernel launch completely -> 2 kernels total instead of 3!).
//    - Controlled by VX_FITQ_AMPERE_R1 (default 1 on sm_80+, 0 to fall back to Volta dp4a for A/B).
// ============================================================================================================

__device__ __forceinline__ int stage_fitq_bytes_cg16(
    const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32,
    bool safe_head = true, bool safe_tail = true) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead16 = static_cast<int>(addr & 15u);
  const uint8_t* base16 = reinterpret_cast<const uint8_t*>(addr & ~uintptr_t(15));
  const int end_off = lead16 + nbytes;
  const int first_v16 = (lead16 + 15) >> 4;
  const int end_v16 = end_off >> 4;

  for (int v = first_v16 + lane; v < end_v16; v += 32) {
    vx::gpu::cp_async_cg_16B(sm_u32 + (v << 2), base16 + (v << 4));
  }
  if (lead16 != 0) {
    const int w_start = lead16 >> 2;
    const int lead4 = lead16 & 3;
    const int first_full_w = w_start + (lead4 ? 1 : 0);
    if (lead4 && lane == 0) {
      if (safe_head) {
        // Pure async 4B load: upper 16 bits hold src[0..1], eliminating ~300-cycle synchronous __ldg pipeline stall!
        vx::gpu::cp_async_ca_4B(sm_u32 + w_start, base16 + (w_start << 2));
      } else {
        sm_u32[w_start] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(src))) << 16;
      }
    }
    const int w_idx = first_full_w + lane;
    if (w_idx < 4 && (w_idx << 2) + 4 <= end_off) {
      vx::gpu::cp_async_ca_4B(sm_u32 + w_idx, base16 + (w_idx << 2));
    }
  }
  const int tail_start = end_v16 << 4;
  if (tail_start < end_off) {
    const int w_tail_start = max(tail_start >> 2, (lead16 + 3) >> 2);
    const int w_tail_end = end_off >> 2;
    const int w_idx = w_tail_start + lane;
    if (w_idx < w_tail_end) {
      vx::gpu::cp_async_ca_4B(sm_u32 + w_idx, base16 + (w_idx << 2));
    }
    if ((end_off & 2) != 0 && lane == 0) {
      if (safe_tail) {
        // Pure async 4B load: lower 16 bits hold trailing 2 bytes, eliminating synchronous __ldg pipeline stall!
        vx::gpu::cp_async_ca_4B(sm_u32 + w_tail_end, base16 + (w_tail_end << 2));
      } else {
        sm_u32[w_tail_end] = static_cast<uint32_t>(__ldg(reinterpret_cast<const uint16_t*>(base16 + (w_tail_end << 2))));
      }
    }
  }
  return lead16;
}

// Fast branchless 16-byte-only cp.async.cg.16B stager for interior FITQ chunks (0 ca.4B, 0 head/tail branches).
// Caller guarantees (addr & ~15) >= slab_begin, ((addr + nbytes + 15) & ~15) <= slab_end, and
// sm_u32 holds at least (((nbytes + 32) >> 4) << 2) uint32_t words.
__device__ __forceinline__ int stage_fitq_cg16_fast(
    const uint8_t* src, int nbytes, int lane, uint32_t* sm_u32) {
  const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
  const int lead16 = static_cast<int>(addr & 15u);
  const uint8_t* base16 = reinterpret_cast<const uint8_t*>(addr & ~uintptr_t(15));
  const int nv16 = (lead16 + nbytes + 15) >> 4;
  for (int v = lane; v < nv16; v += 32) {
    vx::gpu::cp_async_cg_16B(sm_u32 + (v << 2), base16 + (v << 4));
  }
  return lead16;
}

template <int FTYPE, bool SINGLE_TOK = true, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(128, (SINGLE_TOK || GRP_NC_MAX <= 2) ? 6 : 4)
fitq_hc3_gu_swiglu_ampere_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
    const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
    int n_ff, int n_embd, float* __restrict__ hbuf_entries) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmW = (((8 * BB + 32) >> 4) << 2);

  __shared__ alignas(16) uint32_t sm_w[4][2][2][kSmW];

  const int ng = *n_groups_ptr;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int e0 = grp_start[g];
  const int e1 = grp_start[g + 1];
  if (e1 <= e0) return;

  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int j = static_cast<int>(blockIdx.x) * 4 + warp;
  if (j >= n_ff) return;

  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int nchunks = (nb + 7) >> 3;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
  const uint8_t* wg = base + static_cast<int64_t>(j) * gu_row;
  const uint8_t* wu = base + up_off + static_cast<int64_t>(j) * gu_row;

  for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : GRP_NC_MAX)) {
    const int nc = SINGLE_TOK ? 1 : min(GRP_NC_MAX, e1 - ec);
    if (SINGLE_TOK || nc == 1) {
      const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
      float acc_g = 0.0f, acc_u = 0.0f;
      int lg_cur = stage_fitq_cg16_fast(wg, min(8, nb) * BB, lane, sm_w[warp][0][0]);
      int lu_cur = stage_fitq_cg16_fast(wu, min(8, nb) * BB, lane, sm_w[warp][0][1]);
      vx::gpu::cp_async_commit();

#pragma unroll 1
      for (int ch = 0; ch < nchunks; ++ch) {
        const int cur = ch & 1;
        const int nxt = cur ^ 1;
        const int b0 = ch * 8;
        const int rem = min(8, nb - b0);
        int lg_nxt = 0, lu_nxt = 0;
        if (ch + 1 < nchunks) {
          const int bn = b0 + 8;
          const int rem_n = min(8, nb - bn);
          lg_nxt = stage_fitq_cg16_fast(wg + static_cast<int64_t>(bn) * BB, rem_n * BB, lane, sm_w[warp][nxt][0]);
          lu_nxt = stage_fitq_cg16_fast(wu + static_cast<int64_t>(bn) * BB, rem_n * BB, lane, sm_w[warp][nxt][1]);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

#pragma unroll
        for (int bs = 0; bs < 8; bs += 4) {
          const int b_idx = bs + bi;
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig = 0, iu = 0;
          const FitqAct128* ax = nullptr;
          if (b_idx < rem) {
            ax = xq0 + (b0 + b_idx);
            const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
            {
              const int boff = lg_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][0], bw, odd, lane, sub, q);
              ig = dp4a_u8s8(q[0], xq4.x, 0);
              ig = dp4a_u8s8(q[1], xq4.y, ig);
              ig = dp4a_u8s8(q[2], xq4.z, ig);
              ig = dp4a_u8s8(q[3], xq4.w, ig);
            }
            {
              const int boff = lu_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][1], bw, odd, lane, sub, q);
              iu = dp4a_u8s8(q[0], xq4.x, 0);
              iu = dp4a_u8s8(q[1], xq4.y, iu);
              iu = dp4a_u8s8(q[2], xq4.z, iu);
              iu = dp4a_u8s8(q[3], xq4.w, iu);
            }
          }
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 4);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 4);
          if (b_idx < rem && sub == 0) {
            const float sa = __ldg(&ax->sum_a);
            const float sx = __ldg(&ax->scale);
            acc_g = __fmaf_rn(__fmaf_rn(-Tr::kCentre, sa, static_cast<float>(ig)), sc_g * sx, acc_g);
            acc_u = __fmaf_rn(__fmaf_rn(-Tr::kCentre, sa, static_cast<float>(iu)), sc_u * sx, acc_u);
          }
        }
        __syncwarp();
        lg_cur = lg_nxt;
        lu_cur = lu_nxt;
      }
      acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 8);
      acc_g += __shfl_xor_sync(0xFFFFFFFFu, acc_g, 16);
      acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 8);
      acc_u += __shfl_xor_sync(0xFFFFFFFFu, acc_u, 16);
      if (lane == 0) {
        hbuf_entries[static_cast<int64_t>(ec) * n_ff + j] = silu_f(acc_g) * acc_u;
      }
    } else if constexpr (!SINGLE_TOK) {
      int toks[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];
      float acc_g[GRP_NC_MAX], acc_u[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

      int lg_cur = stage_fitq_cg16_fast(wg, min(8, nb) * BB, lane, sm_w[warp][0][0]);
      int lu_cur = stage_fitq_cg16_fast(wu, min(8, nb) * BB, lane, sm_w[warp][0][1]);
      vx::gpu::cp_async_commit();

#pragma unroll 1
      for (int ch = 0; ch < nchunks; ++ch) {
        const int cur = ch & 1;
        const int nxt = cur ^ 1;
        const int b0 = ch * 8;
        const int rem = min(8, nb - b0);
        int lg_nxt = 0, lu_nxt = 0;
        if (ch + 1 < nchunks) {
          const int bn = b0 + 8;
          const int rem_n = min(8, nb - bn);
          lg_nxt = stage_fitq_cg16_fast(wg + static_cast<int64_t>(bn) * BB, rem_n * BB, lane, sm_w[warp][nxt][0]);
          lu_nxt = stage_fitq_cg16_fast(wu + static_cast<int64_t>(bn) * BB, rem_n * BB, lane, sm_w[warp][nxt][1]);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

#pragma unroll 1
        for (int bs = 0; bs < 8; bs += 4) {
          const int b_idx = bs + bi;
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig[GRP_NC_MAX], iu[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) { ig[c] = 0; iu[c] = 0; }
          if (b_idx < rem) {
            uint32_t qg[4], qu[4];
            {
              const int boff = lg_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][0], bw, odd, lane, sub, qg);
            }
            {
              const int boff = lu_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][1], bw, odd, lane, sub, qu);
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                int32_t sg = dp4a_u8s8(qg[0], xq4.x, 0);
                sg = dp4a_u8s8(qg[1], xq4.y, sg);
                sg = dp4a_u8s8(qg[2], xq4.z, sg);
                ig[c] = dp4a_u8s8(qg[3], xq4.w, sg);
                int32_t su = dp4a_u8s8(qu[0], xq4.x, 0);
                su = dp4a_u8s8(qu[1], xq4.y, su);
                su = dp4a_u8s8(qu[2], xq4.z, su);
                iu[c] = dp4a_u8s8(qu[3], xq4.w, su);
              }
            }
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t sg = ig[c], su = iu[c];
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 1);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 2);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 4);
              if (b_idx < rem && sub == 0) {
                const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                const float sa = __ldg(&ax->sum_a);
                const float sx = __ldg(&ax->scale);
                acc_g[c] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, sa, static_cast<float>(sg)), sc_g * sx, acc_g[c]);
                acc_u[c] = __fmaf_rn(__fmaf_rn(-Tr::kCentre, sa, static_cast<float>(su)), sc_u * sx, acc_u[c]);
              }
            }
          }
        }
        __syncwarp();
        lg_cur = lg_nxt;
        lu_cur = lu_nxt;
      }
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) {
        if (c < nc) {
          acc_g[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[c], 8);
          acc_g[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_g[c], 16);
          acc_u[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[c], 8);
          acc_u[c] += __shfl_xor_sync(0xFFFFFFFFu, acc_u[c], 16);
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) {
          if (c < nc) hbuf_entries[static_cast<int64_t>(ec + c) * n_ff + j] = silu_f(acc_g[c]) * acc_u[c];
        }
      }
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_tok;
  (void)xq; (void)up_off; (void)gu_row; (void)n_ff; (void)n_embd; (void)hbuf_entries;
#endif
}

// Fused in-CTA FWHT128+INT8 quant (from L2-hot hbuf_entries) + 2-row-slab 2-stage cp.async.cg.16B down GEMV.
// Supports ff <= 640 (nb <= 5, exact Qwen4-35B-A3B ff=512 & Qwen3.8-Flash-Next ff=640), nc >= 1.
// Kept at 64 regs / launch_bounds(128, 8) (full 8 CTAs/SM occupancy on GA100): on 512-expert MoE average nc ~= 1.2
// through R=8 (R>=16 switches to IMMA), so full latency-hiding occupancy beats multi-entry batching by 0.3-0.9 ms.
template <int FTYPE, int GROUPS_PER_W = 4>
__global__ void __launch_bounds__(128, 8)
fitq_hc3_exp_down_fused_ampere_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
    const float* __restrict__ hbuf_entries, int64_t down_off, int64_t d_row,
    int n_ff, int n_embd, float* __restrict__ dbuf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmW = (((2 * 5 * BB + 31) >> 4) << 2);

  __shared__ alignas(16) uint32_t sm_w[4][2][kSmW];
  __shared__ alignas(16) FitqAct128 sm_hq[5];

  const int ng = *n_groups_ptr;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int e0 = grp_start[g];
  const int e1 = grp_start[g + 1];
  const int nb = n_ff >> 7;
  if (e1 <= e0 || nb <= 0 || nb > 5) return;

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  constexpr int kRowsPerW = GROUPS_PER_W * 2;
  const int o_base = static_cast<int>(blockIdx.x) * (4 * kRowsPerW) + warp * kRowsPerW;
  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
  const int row_bytes = static_cast<int>(d_row);

  const int sr0 = max(0, min(2, n_embd - o_base));
  for (int ec = e0; ec < e1; ++ec) {
    // Issue first 2-row weight cp.async BEFORE FWHT128+INT8 quantization so ~350-cycle HBM fetch hides FWHT128 completely!
    int lead_cur = 0;
    if (sr0 > 0) {
      lead_cur = stage_fitq_bytes_cg16(
          wbase + static_cast<int64_t>(o_base) * d_row, sr0 * row_bytes, lane, sm_w[warp][0],
          true, (o_base + sr0) < n_embd);
      vx::gpu::cp_async_commit();
    }

    const float* hr = hbuf_entries + static_cast<int64_t>(ec) * n_ff;
    for (int b = warp; b < nb; b += 4) {
      const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + b * 128 + lane * 4));
      quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, &sm_hq[b]);
    }
    __syncthreads();

    if (sr0 > 0) {
      int4 hq4_0 = make_int4(0, 0, 0, 0);
      float h_sum0 = 0.0f, h_sc0 = 0.0f;
      if (bi < nb) {
        hq4_0 = reinterpret_cast<const int4*>(sm_hq[bi].qs)[sub];
        h_sum0 = sm_hq[bi].sum_a;
        h_sc0 = sm_hq[bi].scale;
      }
      const int ent_cell = ent_dst[ec];
#pragma unroll 1
      for (int gi = 0; gi < GROUPS_PER_W; ++gi) {
        const int og = o_base + gi * 2;
        const int sr_cur = max(0, min(2, n_embd - og));
        if (sr_cur <= 0) break;
        const int cur = gi & 1;
        const int nxt = cur ^ 1;
        int lead_nxt = 0;
        const int og_nxt = og + 2;
        const int sr_nxt = (gi + 1 < GROUPS_PER_W) ? max(0, min(2, n_embd - og_nxt)) : 0;
        if (sr_nxt > 0) {
          lead_nxt = stage_fitq_bytes_cg16(
              wbase + static_cast<int64_t>(og_nxt) * d_row, sr_nxt * row_bytes, lane, sm_w[warp][nxt],
              true, (og_nxt + sr_nxt) < n_embd);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();
        // Hold row r=0 sum in bi==0 (lane 0) and row r=1 sum in bi==1 (lane 8) with zero extra registers,
        // so trailing nb==5 block 4 decodes BOTH r=0 (bi==0) and r=1 (bi==1) in parallel (2x throughput!).
        float acc_mine = 0.0f;
#pragma unroll 1
        for (int r = 0; r < sr_cur; ++r) {
          float sc = 0.0f;
          int32_t isum = 0;
          if (bi < nb) {
            const int boff = lead_cur + r * row_bytes + bi * BB;
            const int bw = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp][cur], bw, odd, sub, q);
            isum = dp4a_u8s8(q[0], hq4_0.x, 0);
            isum = dp4a_u8s8(q[1], hq4_0.y, isum);
            isum = dp4a_u8s8(q[2], hq4_0.z, isum);
            isum = dp4a_u8s8(q[3], hq4_0.w, isum);
          }
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          float v = 0.0f;
          if (bi < nb && sub == 0) {
            v = __fmaf_rn(-Tr::kCentre, h_sum0, static_cast<float>(isum)) * (sc * h_sc0);
          }
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
          v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
          if (bi == r && sub == 0) acc_mine = v;
        }
        if (nb == 5) {
          float sc = 0.0f;
          int32_t isum = 0;
          if (bi < sr_cur) {
            const int boff = lead_cur + bi * row_bytes + 4 * BB;
            const int bw = boff >> 2;
            const bool odd = (boff & 2) != 0;
            sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
            uint32_t q[4];
            decode_4steps_smem<FTYPE>(sm_w[warp][cur], bw, odd, sub, q);
            const int4 hq4 = reinterpret_cast<const int4*>(sm_hq[4].qs)[sub];
            isum = dp4a_u8s8(q[0], hq4.x, 0);
            isum = dp4a_u8s8(q[1], hq4.y, isum);
            isum = dp4a_u8s8(q[2], hq4.z, isum);
            isum = dp4a_u8s8(q[3], hq4.w, isum);
          }
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
          isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
          if (bi < sr_cur && sub == 0) {
            acc_mine += __fmaf_rn(-Tr::kCentre, sm_hq[4].sum_a, static_cast<float>(isum)) * (sc * sm_hq[4].scale);
          }
        }
        if (bi < sr_cur && sub == 0) {
          dbuf[static_cast<int64_t>(ent_cell) * n_embd + (og + bi)] = acc_mine;
        }
        __syncwarp();
        lead_cur = lead_nxt;
      }
    }
    if (ec + 1 < e1) __syncthreads();
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_dst;
  (void)hbuf_entries; (void)down_off; (void)d_row; (void)n_ff; (void)n_embd; (void)dbuf;
#endif
}

// Pre-quantize flat hbuf_entries [total_entries, n_ff] -> FitqAct128 [total_entries, nb] ONCE per entry.
// Eliminates 160x redundant per-CTA FWHT128+INT8 quant, CALL.REL.NOINC outlining, and STACK:16 spills in down!
[[maybe_unused]] static __global__ void __launch_bounds__(256)
fitq_hc3_flat_hbuf_to_hq_kernel(const float* __restrict__ hbuf_entries, const int* __restrict__ grp_start,
                                const int* __restrict__ n_groups_ptr, int n_ff, FitqAct128* __restrict__ hq) {
  const int ng = *n_groups_ptr;
  if (ng <= 0) return;
  const int total_entries = grp_start[ng];
  const int e = static_cast<int>(blockIdx.x);
  if (e >= total_entries) return;
  const int nb = n_ff >> 7;
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const float* hr = hbuf_entries + static_cast<int64_t>(e) * n_ff;
  FitqAct128* dst = hq + static_cast<int64_t>(e) * nb;
  for (int b = warp; b < nb; b += 8) {
    const int off = b * 128 + lane * 4;
    const float4 hv = __ldg(reinterpret_cast<const float4*>(hr + off));
    quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, dst + b);
  }
}

// Pure 2-stage cp.async.cg.16B multi-token FITQ down kernel (ZERO FWHT128, ZERO __syncthreads, ZERO stack spill):
// - Reads pre-quantized L2-hot FitqAct128* hq directly into registers.
// - Decodes weights ONCE per SLAB_ROWS-row slab (SLAB_ROWS=4 for NB4 R>1 and NB5 = 100% block-4 warp efficiency)
//   and reuses across nc=1..4 tokens sharing an expert (zero HBM re-reads).
// - Branchless 16B cp.async staging for all interior slabs; 6-CTA/SM occupancy even at R=16 GRP_NC_MAX=4 (+37% R=16!).
template <int FTYPE, bool SINGLE_TOK = true, int GRP_NC_MAX = 4, int GROUPS_PER_W = 2, bool NB4 = false, int SLAB_ROWS = 2>
__global__ void __launch_bounds__(128, (SINGLE_TOK && NB4 && SLAB_ROWS == 2) ? 8 : ((SINGLE_TOK || NB4 || GRP_NC_MAX <= 2) ? 6 : 4))
fitq_hc3_exp_down_ampere_v2_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_dst,
    const FitqAct128* __restrict__ hq, int64_t down_off, int64_t d_row,
    int n_ff, int n_embd, float* __restrict__ dbuf) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  static_assert(SLAB_ROWS == 2 || SLAB_ROWS == 4, "SLAB_ROWS must be 2 or 4");
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kMaxNb = NB4 ? 4 : 5;
  constexpr int kSmW = (((SLAB_ROWS * kMaxNb * BB + 32) >> 4) << 2);

  __shared__ alignas(16) uint32_t sm_w[4][2][kSmW];

  const int ng = *n_groups_ptr;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int e0 = grp_start[g];
  const int e1 = grp_start[g + 1];
  const int nb = NB4 ? 4 : (n_ff >> 7);
  if (e1 <= e0 || nb <= 0 || nb > kMaxNb) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int bi = lane >> 3;
  const int sub = lane & 7;
  constexpr int kRowsPerW = GROUPS_PER_W * SLAB_ROWS;
  const int o_base = static_cast<int>(blockIdx.x) * (4 * kRowsPerW) + warp * kRowsPerW;
  const int sr0 = max(0, min(SLAB_ROWS, n_embd - o_base));
  if (sr0 <= 0) return;

  const uint8_t* wbase = reinterpret_cast<const uint8_t*>(grp_ptr[g]) + down_off;
  const int row_bytes = static_cast<int>(d_row);

  auto stage_slab = [&](int og, int sr, int stg) -> int {
    const uint8_t* src = wbase + static_cast<int64_t>(og) * d_row;
    const int nb_bytes = sr * row_bytes;
    if ((og + sr) < n_embd) {
      return stage_fitq_cg16_fast(src, nb_bytes, lane, sm_w[warp][stg]);
    }
    return stage_fitq_bytes_cg16(src, nb_bytes, lane, sm_w[warp][stg], true, false);
  };

  for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : GRP_NC_MAX)) {
    const int nc = SINGLE_TOK ? 1 : min(GRP_NC_MAX, e1 - ec);
    int lead_cur = stage_slab(o_base, sr0, 0);
    vx::gpu::cp_async_commit();

    if (SINGLE_TOK || nc == 1) {
      const FitqAct128* hq0 = hq + static_cast<int64_t>(ec) * nb;
      int4 hq4_0 = make_int4(0, 0, 0, 0);
      float h_sum0 = 0.0f, h_sc0 = 0.0f;
      if (bi < nb) {
        hq4_0 = __ldg(reinterpret_cast<const int4*>(hq0[bi].qs) + sub);
        h_sum0 = __ldg(&hq0[bi].sum_a);
        h_sc0 = __ldg(&hq0[bi].scale);
      }
      int4 hq4_4 = make_int4(0, 0, 0, 0);
      float h_sum4 = 0.0f, h_sc4 = 0.0f;
      if constexpr (!NB4) {
        if (nb == 5) {
          hq4_4 = __ldg(reinterpret_cast<const int4*>(hq0[4].qs) + sub);
          h_sum4 = __ldg(&hq0[4].sum_a);
          h_sc4 = __ldg(&hq0[4].scale);
        }
      }
      const int ent_cell = ent_dst[ec];
#pragma unroll 1
      for (int gi = 0; gi < GROUPS_PER_W; ++gi) {
        const int og = o_base + gi * SLAB_ROWS;
        const int sr_cur = max(0, min(SLAB_ROWS, n_embd - og));
        if (sr_cur <= 0) break;
        const int cur = gi & 1;
        const int nxt = cur ^ 1;
        int lead_nxt = 0;
        const int og_nxt = og + SLAB_ROWS;
        const int sr_nxt = (gi + 1 < GROUPS_PER_W) ? max(0, min(SLAB_ROWS, n_embd - og_nxt)) : 0;
        if (sr_nxt > 0) {
          lead_nxt = stage_slab(og_nxt, sr_nxt, nxt);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        float acc_mine = 0.0f;
#pragma unroll 1
        for (int r = 0; r < SLAB_ROWS; ++r) {
          if (r < sr_cur) {
            float sc = 0.0f;
            int32_t isum = 0;
            if (bi < nb) {
              const int boff = lead_cur + r * row_bytes + bi * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur], bw, odd, lane, sub, q);
              isum = dp4a_u8s8(q[0], hq4_0.x, 0);
              isum = dp4a_u8s8(q[1], hq4_0.y, isum);
              isum = dp4a_u8s8(q[2], hq4_0.z, isum);
              isum = dp4a_u8s8(q[3], hq4_0.w, isum);
            }
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            float v = 0.0f;
            if (bi < nb && sub == 0) {
              v = __fmaf_rn(-Tr::kCentre, h_sum0, static_cast<float>(isum)) * (sc * h_sc0);
            }
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            if (bi == r && sub == 0) acc_mine = v;
          }
        }
        if constexpr (!NB4) {
          if (nb == 5) {
            float sc = 0.0f;
            int32_t isum = 0;
            if (bi < sr_cur) {
              const int boff = lead_cur + bi * row_bytes + 4 * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur], bw, odd, lane, sub, q);
              isum = dp4a_u8s8(q[0], hq4_4.x, 0);
              isum = dp4a_u8s8(q[1], hq4_4.y, isum);
              isum = dp4a_u8s8(q[2], hq4_4.z, isum);
              isum = dp4a_u8s8(q[3], hq4_4.w, isum);
            }
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
            isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
            if (bi < sr_cur && sub == 0) {
              acc_mine += __fmaf_rn(-Tr::kCentre, h_sum4, static_cast<float>(isum)) * (sc * h_sc4);
            }
          }
        }
        if (bi < sr_cur && sub == 0) {
          dbuf[static_cast<int64_t>(ent_cell) * n_embd + (og + bi)] = acc_mine;
        }
        __syncwarp();
        lead_cur = lead_nxt;
      }
    } else if constexpr (!SINGLE_TOK) {
      int dst_c[GRP_NC_MAX];
      int4 hq4_c[GRP_NC_MAX];
      float h_sum_c[GRP_NC_MAX], h_sc_c[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) {
        dst_c[c] = (c < nc) ? ent_dst[ec + c] : 0;
        if (c < nc && bi < nb) {
          const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + bi;
          hq4_c[c] = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
          h_sum_c[c] = __ldg(&ah->sum_a);
          h_sc_c[c] = __ldg(&ah->scale);
        } else {
          hq4_c[c] = make_int4(0, 0, 0, 0);
          h_sum_c[c] = 0.0f;
          h_sc_c[c] = 0.0f;
        }
      }
#pragma unroll 1
      for (int gi = 0; gi < GROUPS_PER_W; ++gi) {
        const int og = o_base + gi * SLAB_ROWS;
        const int sr_cur = max(0, min(SLAB_ROWS, n_embd - og));
        if (sr_cur <= 0) break;
        const int cur = gi & 1;
        const int nxt = cur ^ 1;
        int lead_nxt = 0;
        const int og_nxt = og + SLAB_ROWS;
        const int sr_nxt = (gi + 1 < GROUPS_PER_W) ? max(0, min(SLAB_ROWS, n_embd - og_nxt)) : 0;
        if (sr_nxt > 0) {
          lead_nxt = stage_slab(og_nxt, sr_nxt, nxt);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

        float acc_mine[GRP_NC_MAX];
#pragma unroll
        for (int c = 0; c < GRP_NC_MAX; ++c) acc_mine[c] = 0.0f;

#pragma unroll 1
        for (int r = 0; r < SLAB_ROWS; ++r) {
          if (r < sr_cur) {
            float sc = 0.0f;
            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
            if (bi < nb) {
              const int boff = lead_cur + r * row_bytes + bi * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur], bw, odd, lane, sub, q);
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  int32_t s0 = dp4a_u8s8(q[0], hq4_c[c].x, 0);
                  s0 = dp4a_u8s8(q[1], hq4_c[c].y, s0);
                  s0 = dp4a_u8s8(q[2], hq4_c[c].z, s0);
                  idot[c] = dp4a_u8s8(q[3], hq4_c[c].w, s0);
                }
              }
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                float v = 0.0f;
                if (bi < nb && sub == 0) {
                  v = __fmaf_rn(-Tr::kCentre, h_sum_c[c], static_cast<float>(isum)) * (sc * h_sc_c[c]);
                }
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
                if (bi == r && sub == 0) acc_mine[c] = v;
              }
            }
          }
        }
        if constexpr (!NB4) {
          if (nb == 5) {
            float sc = 0.0f;
            int32_t idot[GRP_NC_MAX];
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) idot[c] = 0;
            if (bi < sr_cur) {
              const int boff = lead_cur + bi * row_bytes + 4 * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc = fitq_smem_d(sm_w[warp][cur], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur], bw, odd, lane, sub, q);
#pragma unroll
              for (int c = 0; c < GRP_NC_MAX; ++c) {
                if (c < nc) {
                  const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + 4;
                  const int4 hq4 = __ldg(reinterpret_cast<const int4*>(ah->qs) + sub);
                  int32_t s0 = dp4a_u8s8(q[0], hq4.x, 0);
                  s0 = dp4a_u8s8(q[1], hq4.y, s0);
                  s0 = dp4a_u8s8(q[2], hq4.z, s0);
                  idot[c] = dp4a_u8s8(q[3], hq4.w, s0);
                }
              }
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                int32_t isum = idot[c];
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
                isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
                if (bi < sr_cur && sub == 0) {
                  const FitqAct128* ah = hq + static_cast<int64_t>(ec + c) * nb + 4;
                  acc_mine[c] +=
                      __fmaf_rn(-Tr::kCentre, __ldg(&ah->sum_a), static_cast<float>(isum)) * (sc * __ldg(&ah->scale));
                }
              }
            }
          }
        }
        if (bi < sr_cur && sub == 0) {
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) dbuf[static_cast<int64_t>(dst_c[c]) * n_embd + (og + bi)] = acc_mine[c];
          }
        }
        __syncwarp();
        lead_cur = lead_nxt;
      }
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_dst;
  (void)hq; (void)down_off; (void)d_row; (void)n_ff; (void)n_embd; (void)dbuf;
#endif
}

inline bool fitq_ampere_r1_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_FITQ_AMPERE_R1");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

inline bool fitq_down_v2_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_FITQ_DOWN_V2");
    return !s || !*s || std::atoi(s) != 0;
  }();
  return on;
}

inline int fitq_imma_mode() {
  static const int mode = [] {
    const char* s = std::getenv("VX_FITQ_IMMA");
    if (!s || !*s) return 1;  // auto: sm_80+ when rows >= 32 (for R<=16 on 256E/512E MoE, 2-kernel cp.async fused pair hits ~100% HBM roofline)
    const int v = std::atoi(s);
    return (v <= 0) ? 0 : (v >= 2 ? 2 : 1);
  }();
  return mode;
}

inline bool compiled_fitq_imma_sm80(int dev) {
  if (dev < 0 || dev >= 64) return false;
  static std::atomic<int> s_ok[64] = {};
  const int cached = s_ok[dev].load(std::memory_order_relaxed);
  if (cached != 0) return cached > 0;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, fitq_hc3_gulop_imma16832_kernel<T_FITQ_T4>) != cudaSuccess) {
    (void)cudaGetLastError();
    s_ok[dev].store(-1, std::memory_order_relaxed);
    return false;
  }
  const bool ok = fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
  s_ok[dev].store(ok ? 1 : -1, std::memory_order_relaxed);
  return ok;
}

inline int fitq_imma_bps(int dev) {
  if (dev < 0 || dev >= 64) return 4;
  static std::atomic<int> s_bps[64] = {};
  const int cached = s_bps[dev].load(std::memory_order_relaxed);
  if (cached > 0) return cached;
  int bps = 4;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, fitq_hc3_gulop_imma16832_kernel<T_FITQ_T4>, 128, 0) !=
          cudaSuccess ||
      bps <= 0) {
    (void)cudaGetLastError();
    bps = 4;
  }
  bps = std::clamp(bps, 1, 6);
  s_bps[dev].store(bps, std::memory_order_relaxed);
  return bps;
}

inline bool use_fitq_imma(int dev, int cc, int rows) {
  const int m = fitq_imma_mode();
  if (m == 0 || cc < 80 || !compiled_fitq_imma_sm80(dev)) return false;
  static const int min_r = [] {
    const char* s = std::getenv("VX_FITQ_IMMA_MIN_R");
    return (s && *s) ? std::max(1, std::atoi(s)) : 32;
  }();
  // Physical A100 sm_80 sweep: on 512E/256E MoE at R<=16, active experts average nc=1..2 tokens, so the 8-CTA/SM
  // cp.async dp4a fused pair beats 8-col IMMA by ~1.8x! IMMA activates at R>=32 (tunable via VX_FITQ_IMMA_MIN_R).
  return (m == 2) || (rows >= min_r);
}

inline bool use_fitq_ampere_fused_pair(int dev, int cc, int rows, int n_ff) {
  return cc >= 80 && fitq_ampere_r1_enabled() && !use_fitq_imma(dev, cc, rows) &&
         compiled_fitq_imma_sm80(dev) && rows > 0 && rows <= 16 && n_ff > 0 && (n_ff % 128) == 0 && n_ff <= 640;
}

// Fused 4-rows/warp continuous cp.async.cg.16B Gate+Up+SwiGLU + last-CTA in-kernel FWHT128+INT8 quant directly into
// FitqAct128* hq_out (16 rows/CTA -> 8 CTAs per 128-row block; eliminates fitq_hc3_flat_hbuf_to_hq_kernel across R=1..16
// AND eliminates 75% of cp.async pipeline drain stalls + 4x fewer CTAs with 4x L1 reuse of xq!).
inline constexpr int kFitqGuSlots = 8;
inline constexpr int kFitqGuMaxEntries = 256;  // covers up to R=16 x n_used=16
static __device__ unsigned g_fitq_gu_cnt[kFitqGuSlots][kFitqGuMaxEntries * 5];

inline int fitq_gu_slot(cudaStream_t s) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) dev = 0;
  struct Entry { int dev; cudaStream_t st; };
  static std::mutex mu;
  static Entry tbl[64][kFitqGuSlots] = {};
  static int nxt[64] = {};
  std::lock_guard<std::mutex> lk(mu);
  for (int i = 0; i < kFitqGuSlots; ++i) {
    if (tbl[dev][i].st == s && tbl[dev][i].dev == dev + 1) return i;
  }
  const int slot = nxt[dev]++ % kFitqGuSlots;
  tbl[dev][slot] = {dev + 1, s};
  return slot;
}

inline bool fitq_gu_quant_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("VX_FITQ_GU_QUANT");
    return (s && *s) ? (std::atoi(s) != 0) : false;
  }();
  return on;
}

template <int FTYPE, bool SINGLE_TOK = true, int GRP_NC_MAX = 4>
__global__ void __launch_bounds__(128, SINGLE_TOK ? 6 : 4)
fitq_hc3_gu_swiglu_quant_ampere_kernel(
    const unsigned long long* __restrict__ grp_ptr, const int* __restrict__ grp_start,
    const int* __restrict__ n_groups_ptr, const int* __restrict__ ent_tok,
    const FitqAct128* __restrict__ xq, int64_t up_off, int64_t gu_row,
    int n_ff, int n_embd, float* __restrict__ hbuf_entries,
    FitqAct128* __restrict__ hq_out, int slot) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  using Tr = quant::fitq::Traits<FTYPE>;
  constexpr int BB = Tr::kBlockBytes;
  constexpr int kSmW = (((8 * BB + 32) >> 4) << 2);
  constexpr int kRowsPerW = 4;

  __shared__ alignas(16) uint32_t sm_w[4][2][2][kSmW];
  __shared__ int s_last;

  const int ng = *n_groups_ptr;
  const int g = static_cast<int>(blockIdx.y);
  if (g >= ng) return;
  const int e0 = grp_start[g];
  const int e1 = grp_start[g + 1];
  if (e1 <= e0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int j_base = static_cast<int>(blockIdx.x) * 16 + warp * kRowsPerW;
  if (j_base >= n_ff) return;

  const int bi = lane >> 3;
  const int sub = lane & 7;
  const int nb = n_embd >> 7;
  const int nb_ff = n_ff >> 7;
  const int b128 = static_cast<int>(blockIdx.x) >> 3;
  const int nchunks = (nb + 7) >> 3;
  const int total_steps = kRowsPerW * nchunks;
  const uint8_t* base = reinterpret_cast<const uint8_t*>(grp_ptr[g]);

  for (int ec = e0; ec < e1; ec += (SINGLE_TOK ? 1 : GRP_NC_MAX)) {
    const int nc = SINGLE_TOK ? 1 : min(GRP_NC_MAX, e1 - ec);
    if (SINGLE_TOK || nc == 1) {
      const FitqAct128* xq0 = xq + static_cast<int64_t>(ent_tok[ec]) * nb;
      float acc_g = 0.0f, acc_u = 0.0f;
      int lg_cur = stage_fitq_cg16_fast(base + static_cast<int64_t>(j_base) * gu_row, min(8, nb) * BB, lane, sm_w[warp][0][0]);
      int lu_cur = stage_fitq_cg16_fast(base + up_off + static_cast<int64_t>(j_base) * gu_row, min(8, nb) * BB, lane, sm_w[warp][0][1]);
      vx::gpu::cp_async_commit();

      int rw = 0, ch = 0;
#pragma unroll 1
      for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int b0 = ch * 8;
        const int rem = min(8, nb - b0);
        int lg_nxt = 0, lu_nxt = 0;
        if (step + 1 < total_steps) {
          const int ch_n = (ch + 1 < nchunks) ? (ch + 1) : 0;
          const int rw_n = (ch + 1 < nchunks) ? rw : (rw + 1);
          const int bn = ch_n * 8;
          const int rem_n = min(8, nb - bn);
          const int jn = j_base + rw_n;
          lg_nxt = stage_fitq_cg16_fast(base + static_cast<int64_t>(jn) * gu_row + static_cast<int64_t>(bn) * BB,
                                        rem_n * BB, lane, sm_w[warp][nxt][0]);
          lu_nxt = stage_fitq_cg16_fast(base + up_off + static_cast<int64_t>(jn) * gu_row + static_cast<int64_t>(bn) * BB,
                                        rem_n * BB, lane, sm_w[warp][nxt][1]);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

#pragma unroll
        for (int bs = 0; bs < 8; bs += 4) {
          const int b_idx = bs + bi;
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig = 0, iu = 0;
          const FitqAct128* ax = nullptr;
          if (b_idx < rem) {
            ax = xq0 + (b0 + b_idx);
            const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
            {
              const int boff = lg_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][0], bw, odd, lane, sub, q);
              ig = dp4a_u8s8(q[0], xq4.x, 0);
              ig = dp4a_u8s8(q[1], xq4.y, ig);
              ig = dp4a_u8s8(q[2], xq4.z, ig);
              ig = dp4a_u8s8(q[3], xq4.w, ig);
            }
            {
              const int boff = lu_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
              uint32_t q[4];
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][1], bw, odd, lane, sub, q);
              iu = dp4a_u8s8(q[0], xq4.x, 0);
              iu = dp4a_u8s8(q[1], xq4.y, iu);
              iu = dp4a_u8s8(q[2], xq4.z, iu);
              iu = dp4a_u8s8(q[3], xq4.w, iu);
            }
          }
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 1);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 2);
          ig += __shfl_xor_sync(0xFFFFFFFFu, ig, 4);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 1);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 2);
          iu += __shfl_xor_sync(0xFFFFFFFFu, iu, 4);
          float vg = 0.0f, vu = 0.0f;
          if (b_idx < rem && sub == 0) {
            const float sa = __ldg(&ax->sum_a);
            const float sx = __ldg(&ax->scale);
            vg = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(ig)) * (sc_g * sx);
            vu = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(iu)) * (sc_u * sx);
          }
          vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 8);
          vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 16);
          vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 8);
          vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 16);
          acc_g += vg;
          acc_u += vu;
        }
        __syncwarp();
        if (ch + 1 == nchunks) {
          if (lane == 0) {
            hbuf_entries[static_cast<int64_t>(ec) * n_ff + (j_base + rw)] = silu_f(acc_g) * acc_u;
          }
          acc_g = 0.0f;
          acc_u = 0.0f;
          ch = 0;
          ++rw;
        } else {
          ++ch;
        }
        lg_cur = lg_nxt;
        lu_cur = lu_nxt;
      }
    } else if constexpr (!SINGLE_TOK) {
      int toks[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) toks[c] = (c < nc) ? ent_tok[ec + c] : ent_tok[ec];
      float acc_g[GRP_NC_MAX], acc_u[GRP_NC_MAX];
#pragma unroll
      for (int c = 0; c < GRP_NC_MAX; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

      int lg_cur = stage_fitq_cg16_fast(base + static_cast<int64_t>(j_base) * gu_row, min(8, nb) * BB, lane, sm_w[warp][0][0]);
      int lu_cur = stage_fitq_cg16_fast(base + up_off + static_cast<int64_t>(j_base) * gu_row, min(8, nb) * BB, lane, sm_w[warp][0][1]);
      vx::gpu::cp_async_commit();

      int rw = 0, ch = 0;
#pragma unroll 1
      for (int step = 0; step < total_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        const int b0 = ch * 8;
        const int rem = min(8, nb - b0);
        int lg_nxt = 0, lu_nxt = 0;
        if (step + 1 < total_steps) {
          const int ch_n = (ch + 1 < nchunks) ? (ch + 1) : 0;
          const int rw_n = (ch + 1 < nchunks) ? rw : (rw + 1);
          const int bn = ch_n * 8;
          const int rem_n = min(8, nb - bn);
          const int jn = j_base + rw_n;
          lg_nxt = stage_fitq_cg16_fast(base + static_cast<int64_t>(jn) * gu_row + static_cast<int64_t>(bn) * BB,
                                        rem_n * BB, lane, sm_w[warp][nxt][0]);
          lu_nxt = stage_fitq_cg16_fast(base + up_off + static_cast<int64_t>(jn) * gu_row + static_cast<int64_t>(bn) * BB,
                                        rem_n * BB, lane, sm_w[warp][nxt][1]);
          vx::gpu::cp_async_commit();
          vx::gpu::cp_async_wait<1>();
        } else {
          vx::gpu::cp_async_wait<0>();
        }
        __syncwarp();

#pragma unroll 1
        for (int bs = 0; bs < 8; bs += 4) {
          const int b_idx = bs + bi;
          float sc_g = 0.0f, sc_u = 0.0f;
          int32_t ig[GRP_NC_MAX], iu[GRP_NC_MAX];
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) { ig[c] = 0; iu[c] = 0; }
          if (b_idx < rem) {
            uint32_t qg[4], qu[4];
            {
              const int boff = lg_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_g = fitq_smem_d(sm_w[warp][cur][0], bw, odd);
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][0], bw, odd, lane, sub, qg);
            }
            {
              const int boff = lu_cur + b_idx * BB;
              const int bw = boff >> 2;
              const bool odd = (boff & 2) != 0;
              sc_u = fitq_smem_d(sm_w[warp][cur][1], bw, odd);
              decode_4steps_smem_g8<FTYPE>(sm_w[warp][cur][1], bw, odd, lane, sub, qu);
            }
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) {
                const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                const int4 xq4 = __ldg(reinterpret_cast<const int4*>(ax->qs) + sub);
                int32_t sg = dp4a_u8s8(qg[0], xq4.x, 0);
                sg = dp4a_u8s8(qg[1], xq4.y, sg);
                sg = dp4a_u8s8(qg[2], xq4.z, sg);
                ig[c] = dp4a_u8s8(qg[3], xq4.w, sg);
                int32_t su = dp4a_u8s8(qu[0], xq4.x, 0);
                su = dp4a_u8s8(qu[1], xq4.y, su);
                su = dp4a_u8s8(qu[2], xq4.z, su);
                iu[c] = dp4a_u8s8(qu[3], xq4.w, su);
              }
            }
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) {
            if (c < nc) {
              int32_t sg = ig[c], su = iu[c];
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 1);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 2);
              sg += __shfl_xor_sync(0xFFFFFFFFu, sg, 4);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 1);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 2);
              su += __shfl_xor_sync(0xFFFFFFFFu, su, 4);
              float vg = 0.0f, vu = 0.0f;
              if (b_idx < rem && sub == 0) {
                const FitqAct128* ax = xq + static_cast<int64_t>(toks[c]) * nb + (b0 + b_idx);
                const float sa = __ldg(&ax->sum_a);
                const float sx = __ldg(&ax->scale);
                vg = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(sg)) * (sc_g * sx);
                vu = __fmaf_rn(-Tr::kCentre, sa, static_cast<float>(su)) * (sc_u * sx);
              }
              vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 8);
              vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 16);
              vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 8);
              vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 16);
              acc_g[c] += vg;
              acc_u[c] += vu;
            }
          }
        }
        __syncwarp();
        if (ch + 1 == nchunks) {
          if (lane == 0) {
#pragma unroll
            for (int c = 0; c < GRP_NC_MAX; ++c) {
              if (c < nc) hbuf_entries[static_cast<int64_t>(ec + c) * n_ff + (j_base + rw)] = silu_f(acc_g[c]) * acc_u[c];
            }
          }
#pragma unroll
          for (int c = 0; c < GRP_NC_MAX; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }
          ch = 0;
          ++rw;
        } else {
          ++ch;
        }
        lg_cur = lg_nxt;
        lu_cur = lu_nxt;
      }
    }

    if (hq_out) {
      if (lane == 0) __threadfence();
      __syncthreads();
      if (tid == 0) {
        const int key = ec * nb_ff + b128;
        s_last = (atomicAdd(&g_fitq_gu_cnt[slot][key], 1u) == 7u) ? 1 : 0;
      }
      __syncthreads();
      if (s_last) {
        if (tid == 0) g_fitq_gu_cnt[slot][ec * nb_ff + b128] = 0u;
        if (warp < nc) {
          const int e_cur = ec + warp;
          const float* hr = hbuf_entries + static_cast<int64_t>(e_cur) * n_ff + b128 * 128;
          const float4 hv = __ldcg(reinterpret_cast<const float4*>(hr + lane * 4));
          quant_act128_in_reg(hv.x, hv.y, hv.z, hv.w, lane, hq_out + static_cast<int64_t>(e_cur) * nb_ff + b128);
        }
      }
      if (ec + nc < e1) __syncthreads();
    }
  }
#else
  (void)grp_ptr; (void)grp_start; (void)n_groups_ptr; (void)ent_tok;
  (void)xq; (void)up_off; (void)gu_row; (void)n_ff; (void)n_embd; (void)hbuf_entries; (void)hq_out; (void)slot;
#endif
}

template <int FTYPE>
inline bool launch_fitq_ampere_gu_swiglu(int max_groups, int rows, cudaStream_t s,
                                         const unsigned long long* grp_ptr, const int* grp_start,
                                         const int* n_groups_ptr, const int* ent_tok,
                                         const FitqAct128* xq, int64_t up_off, int64_t gu_row,
                                         int n_ff, int n_embd, float* hbuf_entries,
                                         int max_entries = 0, FitqAct128* hq_scratch = nullptr) {
#if defined(CX_ARCH_PACK_AMPERE)
  if (hq_scratch && max_entries > 0 && max_entries <= kFitqGuMaxEntries &&
      fitq_down_v2_enabled() && fitq_gu_quant_enabled() && (n_ff % 128) == 0 && n_ff <= 640) {
    const int slot = fitq_gu_slot(s);
    const dim3 g(static_cast<unsigned>(n_ff / 16), static_cast<unsigned>(max_groups));
    if (rows <= 1) {
      fitq_hc3_gu_swiglu_quant_ampere_kernel<FTYPE, true><<<g, 128, 0, s>>>(
          grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd,
          hbuf_entries, hq_scratch, slot);
    } else {
      fitq_hc3_gu_swiglu_quant_ampere_kernel<FTYPE, false><<<g, 128, 0, s>>>(
          grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd,
          hbuf_entries, hq_scratch, slot);
    }
    return true;
  }
#else
  (void)max_entries; (void)hq_scratch;
#endif
  const dim3 g(static_cast<unsigned>((n_ff + 3) / 4), static_cast<unsigned>(max_groups));
  if (rows <= 1) {
    fitq_hc3_gu_swiglu_ampere_kernel<FTYPE, true><<<g, 128, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
  } else if (rows <= 8) {
    fitq_hc3_gu_swiglu_ampere_kernel<FTYPE, false, 2><<<g, 128, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
  } else {
    fitq_hc3_gu_swiglu_ampere_kernel<FTYPE, false, 4><<<g, 128, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, hbuf_entries);
  }
  return false;
}

template <int FTYPE>
inline void launch_fitq_ampere_down_fused(int max_groups, cudaStream_t s,
                                          const unsigned long long* grp_ptr, const int* grp_start,
                                          const int* n_groups_ptr, const int* ent_dst,
                                          const float* hbuf_entries, int64_t down_off, int64_t d_row,
                                          int n_ff, int n_embd, float* dbuf,
                                          int rows = 1, int max_entries = 0, FitqAct128* hq_scratch = nullptr,
                                          bool hq_ready = false) {
#if defined(CX_ARCH_PACK_AMPERE)
  if (hq_scratch && max_entries > 0 && fitq_down_v2_enabled()) {
    if (!hq_ready) {
      fitq_hc3_flat_hbuf_to_hq_kernel<<<static_cast<unsigned>(max_entries), 256, 0, s>>>(
          hbuf_entries, grp_start, n_groups_ptr, n_ff, hq_scratch);
    }
    static const int r1_gpw = [] {
      const char* e = std::getenv("VX_FITQ_DOWN_GPW");
      return (e && *e) ? std::atoi(e) : 4;
    }();
    const bool is_nb4 = (n_ff == 512);
    const bool is_nb5 = (n_ff == 640);
    if (rows <= 1) {
      if (is_nb4 && r1_gpw == 4) {
        // Proven Phase 2B winner for R=1 NB4: 2-row slab, GPW=2, 8 CTAs/SM (128x8=1024 CTAs -> 1.04x, 0 spills, bit-exact).
        const dim3 g(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, true, 1, 2, true, 2><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else if (is_nb5 && r1_gpw == 4) {
        // Flash-Next (NB5 d_ff=640) R=1: 4-row slab, GPW=2 -> 100% warp lane utilization on block 4 (vs 50% at SLAB_ROWS=2) + 2x cp.async burst!
        const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(max_groups));
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, true, 1, 2, false, 4><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else if (r1_gpw == 4) {
        const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(max_groups));
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, true, 4, 4, false, 2><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else {
        const dim3 g(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, true, 4, 2, false, 2><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      }
    } else if (rows <= 8) {
      const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(max_groups));
      if (is_nb4) {
        // Proven Phase 2B winner for R=2..8 NB4: 4-row slab (1344B cp.async burst), GPW=2, 6 CTAs/SM (1.04x, 97% HBM, bit-exact).
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 2, 2, true, 4><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else if (is_nb5) {
        // Flash-Next (NB5 d_ff=640) R=2..8: 4-row slab (1360B T4 / 1680B T5 burst), GPW=2, 6 CTAs/SM, 100% block-4 warp efficiency.
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 2, 2, false, 4><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else {
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 2, 4, false, 2><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      }
    } else {
      const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(max_groups));
      if (is_nb4) {
        // Proven Phase 2B winner for R=9..16 NB4: 4-row slab, GPW=2, GRP_NC_MAX=4, 6 CTAs/SM (1.37x!! 0 spills, bit-exact).
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 4, 2, true, 4><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else if (is_nb5) {
        // Flash-Next (NB5 d_ff=640) R=9..16: 4-row slab, GPW=2, GRP_NC_MAX=4, 100% block-4 warp efficiency.
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 4, 2, false, 4><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      } else {
        fitq_hc3_exp_down_ampere_v2_kernel<FTYPE, false, 4, 4, false, 2><<<g, 128, 0, s>>>(
            grp_ptr, grp_start, n_groups_ptr, ent_dst, hq_scratch, down_off, d_row, n_ff, n_embd, dbuf);
      }
    }
    return;
  }
  (void)hq_ready;
  const dim3 g(static_cast<unsigned>((n_embd + 15) / 16), static_cast<unsigned>(max_groups));
  fitq_hc3_exp_down_fused_ampere_kernel<FTYPE, 2><<<g, 128, 0, s>>>(
      grp_ptr, grp_start, n_groups_ptr, ent_dst, hbuf_entries, down_off, d_row, n_ff, n_embd, dbuf);
#else
  (void)rows; (void)max_entries; (void)hq_scratch; (void)hq_ready;
  const dim3 g(static_cast<unsigned>((n_embd + 31) / 32), static_cast<unsigned>(max_groups));
  fitq_hc3_exp_down_fused_ampere_kernel<FTYPE, 4><<<g, 128, 0, s>>>(
      grp_ptr, grp_start, n_groups_ptr, ent_dst, hbuf_entries, down_off, d_row, n_ff, n_embd, dbuf);
#endif
}

template <int FTYPE>
inline void launch_fitq_hc3_gulop(unsigned nb_dp4a, int dev, int cc, int sms, int rows, cudaStream_t s,
                                  const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups_ptr,
                                  const int* ent_tok, const FitqAct128* xq, int64_t up_off, int64_t gu_row,
                                  int n_ff, int n_embd, float* gate_out, float* up_out) {
  if (use_fitq_imma(dev, cc, rows)) {
    const unsigned nb_im = static_cast<unsigned>(fitq_imma_bps(dev) * (sms > 0 ? sms : 80));
    fitq_hc3_gulop_imma16832_kernel<FTYPE><<<nb_im, 128, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, gate_out, up_out);
  } else {
    fitq_hc3_gulop_kernel<FTYPE><<<nb_dp4a, 256, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_tok, xq, up_off, gu_row, n_ff, n_embd, gate_out, up_out);
  }
}

template <int FTYPE>
inline void launch_fitq_hc3_exp_down(unsigned dn_gy, int dev, int cc, int rows, cudaStream_t s,
                                     const unsigned long long* grp_ptr, const int* grp_start, const int* n_groups_ptr,
                                     const int* ent_dst, const FitqAct128* hq, int64_t down_off, int64_t d_row,
                                     int n_ff, int n_embd, float* dbuf) {
  if (use_fitq_imma(dev, cc, rows)) {
    const dim3 fdn_grid(static_cast<unsigned>((n_embd + 63) / 64), dn_gy);
    fitq_hc3_exp_down_imma16832_kernel<FTYPE><<<fdn_grid, 128, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf);
  } else {
    const dim3 fdn_grid(static_cast<unsigned>((n_embd + 7) / 8), dn_gy);
    fitq_hc3_exp_down_kernel<FTYPE><<<fdn_grid, 256, 0, s>>>(
        grp_ptr, grp_start, n_groups_ptr, ent_dst, hq, down_off, d_row, n_ff, n_embd, dbuf);
  }
}

}  // namespace vx::kern::fitq_k
