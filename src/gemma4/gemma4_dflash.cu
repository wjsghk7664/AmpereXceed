// Official `z-lab/gemma-4-26B-A4B-it-DFlash` (`B=16`) Native GPU Block-Diffusion Drafter.
#include "gemma4/gemma4_dflash.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "core/error.h"
#include "gguf/gguf.h"
#include "quant/dequant.h"

namespace vx::gemma4 {

namespace {

#define G4DF_CK(call)                                                                    \
  do {                                                                                   \
    const cudaError_t err__ = (call);                                                    \
    if (err__ != cudaSuccess) {                                                          \
      vx::fail("gemma4 DFlash CUDA error at {}:{}: {} ({})", __FILE__, __LINE__,         \
               cudaGetErrorString(err__), static_cast<int>(err__));                      \
    }                                                                                    \
  } while (0)

constexpr int kDfIngestChunk = 64;
constexpr int kDfMaxBlock = 32;

struct DevWeight {
  uint8_t* ptr = nullptr;
  uint32_t type = 0;
  size_t row_bytes = 0;
  int nrows = 0;
  int ncols = 0;
};

float* upload_f32_1d(const gguf::ModelFiles& mf, std::string_view name, int expected) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("gemma4 DFlash: missing tensor '{}'", name);
  if (static_cast<int>(ti->n_elems) != expected) {
    vx::fail("gemma4 DFlash: tensor '{}' elems {} != {}", name, ti->n_elems, expected);
  }
  std::vector<float> host(static_cast<size_t>(expected));
  quant::dequant_row(ti->type, mf.tensor_data(*ti), host.data(), expected);
  float* d = nullptr;
  G4DF_CK(cudaMalloc(&d, static_cast<size_t>(expected) * sizeof(float)));
  G4DF_CK(cudaMemcpy(d, host.data(), static_cast<size_t>(expected) * sizeof(float), cudaMemcpyHostToDevice));
  return d;
}

DevWeight upload_2d(const gguf::ModelFiles& mf, std::string_view name, int rows, int cols) {
  const auto* ti = mf.tensor(name);
  if (!ti) vx::fail("gemma4 DFlash: missing weight tensor '{}'", name);
  if (ti->shape.size() != 2 || static_cast<int>(ti->shape[0]) != cols || static_cast<int>(ti->shape[1]) != rows) {
    vx::fail("gemma4 DFlash: tensor '{}' shape mismatch (expected [{}, {}])", name, cols, rows);
  }
  DevWeight w{};
  w.type = ti->type;
  w.nrows = rows;
  w.ncols = cols;
  w.row_bytes = ti->nbytes / static_cast<size_t>(rows);
  G4DF_CK(cudaMalloc(&w.ptr, ti->nbytes + 64));
  G4DF_CK(cudaMemset(w.ptr + ti->nbytes, 0, 64));
  G4DF_CK(cudaMemcpy(w.ptr, mf.tensor_data(*ti), ti->nbytes, cudaMemcpyHostToDevice));
  return w;
}

DFlashSpec parse_spec(const gguf::ModelFiles& mf) {
  DFlashSpec s{};
  auto i_or = [&](std::string_view k, int def) {
    const auto* v = mf.kv(k);
    return v ? static_cast<int>(v->as_int()) : def;
  };
  auto f_or = [&](std::string_view k, float def) {
    const auto* v = mf.kv(k);
    return v ? static_cast<float>(v->as_float()) : def;
  };
  if (const auto* nm = mf.kv("general.name")) s.name = nm->as_string();
  s.n_layer = i_or("dflash.block_count", 5);
  s.n_embd = i_or("dflash.embedding_length", 2816);
  s.n_ff = i_or("dflash.feed_forward_length", 5632);
  s.n_head = i_or("dflash.attention.head_count", 32);
  s.n_head_kv = i_or("dflash.attention.head_count_kv", 8);
  s.head_dim = i_or("dflash.attention.key_length", 128);
  s.block_size = std::clamp(i_or("dflash.block_size", 16), 2, kDfMaxBlock);
  s.mask_token_id = static_cast<int32_t>(i_or("dflash.mask_token_id", 4));
  s.rms_eps = f_or("dflash.attention.layer_norm_rms_epsilon", 1e-6f);
  s.rope_base = f_or("dflash.rope.freq_base", 1000000.0f);
  s.sliding_window = i_or("dflash.attention.sliding_window", 2048);
  s.final_logit_softcap = f_or("dflash.final_logit_softcapping", 30.0f);
  s.input_embedding_scale = f_or("dflash.input_embedding_scale", 0.0f);

  const auto* tids = mf.kv("dflash.target_layer_ids");
  if (!tids || tids->ints.empty()) vx::fail("gemma4 DFlash: missing dflash.target_layer_ids");
  for (int64_t id : tids->ints) s.target_layer_ids.push_back(static_cast<int32_t>(id));

  s.layer_is_sliding.assign(static_cast<size_t>(s.n_layer), false);
  if (const auto* lt = mf.kv("dflash.layer_types"); lt && !lt->strings.empty()) {
    for (int l = 0; l < s.n_layer && static_cast<size_t>(l) < lt->strings.size(); ++l) {
      s.layer_is_sliding[static_cast<size_t>(l)] = (lt->strings[static_cast<size_t>(l)] == "sliding_attention");
    }
  }
  return s;
}

}  // namespace

bool is_dflash_gguf(const gguf::ModelFiles& mf) {
  const auto* a = mf.kv("general.architecture");
  if (!a) return false;
  const std::string s = a->as_string();
  return s == "dflash" || s == "dflash2";
}

struct Gemma4DFlash::Impl {
  struct Layer {
    bool is_sliding = false;
    int kv_cap = 0;
    float* d_attn_norm = nullptr;
    float* d_ffn_norm = nullptr;
    float* d_q_norm = nullptr;
    float* d_k_norm = nullptr;
    DevWeight wq, wk, wv, wo, wgate, wup, wdown;
    __half* d_k_cache = nullptr;  // [max_slots, kv_cap, n_head_kv, head_dim]
    __half* d_v_cache = nullptr;
  };

  DFlashSpec spec;
  int device = 0;
  int max_slots = 1;
  int max_context = 4096;
  DFlashTargetHooks hooks;
  float eff_embd_scale = 1.0f;
  kern::CublasCtx cublas{};

  DevWeight w_fc;
  float* d_hidden_norm = nullptr;
  float* d_output_norm = nullptr;
  std::vector<Layer> layers;
  std::vector<int> committed;

  // Device scratch
  float* d_mask_embd = nullptr;
  int32_t* d_tok_buf = nullptr;
  int32_t* d_slots = nullptr;
  int32_t* d_pos = nullptr;
  float* d_tap_f32 = nullptr;
  float* d_fc_out = nullptr;
  float* d_ctx_feat = nullptr;
  float* d_x = nullptr;
  float* d_x_norm = nullptr;
  float* d_q = nullptr;
  float* d_k_raw = nullptr;
  float* d_v_raw = nullptr;
  float* d_attn_out = nullptr;
  float* d_proj_tmp = nullptr;
  float* d_gate_buf = nullptr;
  float* d_up_buf = nullptr;
  float* d_logits = nullptr;
  int32_t* d_argmax = nullptr;
  float* d_split_scratch = nullptr;
  size_t split_scratch_floats = 0;

  Impl(const gguf::ModelFiles& mf, int dev, int ms, int mctx, DFlashTargetHooks hk)
      : spec(parse_spec(mf)), device(dev), max_slots(std::max(1, ms)),
        max_context(std::max(64, mctx)), hooks(std::move(hk)) {
    try {
      init(mf);
    } catch (...) {
      cleanup();
      throw;
    }
  }

  void init(const gguf::ModelFiles& mf) {
    G4DF_CK(cudaSetDevice(device));
    kern::cublas_init(cublas, device, nullptr);
    eff_embd_scale = (spec.input_embedding_scale > 0.0f) ? spec.input_embedding_scale : hooks.target_embd_scale;

    w_fc = upload_2d(mf, "fc.weight", spec.n_embd, spec.concat_tap_dim());
    d_hidden_norm = upload_f32_1d(mf, "hidden_norm.weight", spec.n_embd);
    d_output_norm = upload_f32_1d(mf, "output_norm.weight", spec.n_embd);

    layers.resize(static_cast<size_t>(spec.n_layer));
    for (int l = 0; l < spec.n_layer; ++l) {
      auto& lg = layers[static_cast<size_t>(l)];
      const std::string p = "blk." + std::to_string(l) + ".";
      lg.is_sliding = spec.layer_is_sliding[static_cast<size_t>(l)] && spec.sliding_window > 0;
      lg.kv_cap = lg.is_sliding ? (spec.sliding_window + kDfMaxBlock + 16) : (max_context + kDfMaxBlock + 16);

      lg.d_attn_norm = upload_f32_1d(mf, p + "attn_norm.weight", spec.n_embd);
      lg.d_ffn_norm = upload_f32_1d(mf, p + "ffn_norm.weight", spec.n_embd);
      lg.d_q_norm = upload_f32_1d(mf, p + "attn_q_norm.weight", spec.head_dim);
      lg.d_k_norm = upload_f32_1d(mf, p + "attn_k_norm.weight", spec.head_dim);
      lg.wq = upload_2d(mf, p + "attn_q.weight", spec.q_dim(), spec.n_embd);
      lg.wk = upload_2d(mf, p + "attn_k.weight", spec.kv_dim(), spec.n_embd);
      lg.wv = upload_2d(mf, p + "attn_v.weight", spec.kv_dim(), spec.n_embd);
      lg.wo = upload_2d(mf, p + "attn_output.weight", spec.n_embd, spec.q_dim());
      lg.wgate = upload_2d(mf, p + "ffn_gate.weight", spec.n_ff, spec.n_embd);
      lg.wup = upload_2d(mf, p + "ffn_up.weight", spec.n_ff, spec.n_embd);
      lg.wdown = upload_2d(mf, p + "ffn_down.weight", spec.n_embd, spec.n_ff);

      const size_t kv_b = static_cast<size_t>(max_slots) * lg.kv_cap * spec.kv_dim() * sizeof(__half);
      G4DF_CK(cudaMalloc(&lg.d_k_cache, kv_b));
      G4DF_CK(cudaMalloc(&lg.d_v_cache, kv_b));
      G4DF_CK(cudaMemset(lg.d_k_cache, 0, kv_b));
      G4DF_CK(cudaMemset(lg.d_v_cache, 0, kv_b));
    }

    committed.assign(static_cast<size_t>(max_slots), 0);

    const size_t ic = static_cast<size_t>(kDfIngestChunk);
    const size_t mw = static_cast<size_t>(kDfMaxBlock);
    G4DF_CK(cudaMalloc(&d_mask_embd, static_cast<size_t>(spec.n_embd) * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_tok_buf, mw * sizeof(int32_t)));
    G4DF_CK(cudaMalloc(&d_slots, std::max(ic, mw) * sizeof(int32_t)));
    G4DF_CK(cudaMalloc(&d_pos, std::max(ic, mw) * sizeof(int32_t)));
    G4DF_CK(cudaMalloc(&d_tap_f32, ic * spec.concat_tap_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_fc_out, ic * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_ctx_feat, ic * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_x, mw * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_x_norm, mw * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_q, mw * spec.q_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_k_raw, std::max(ic, mw) * spec.kv_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_v_raw, std::max(ic, mw) * spec.kv_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_attn_out, mw * spec.q_dim() * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_proj_tmp, mw * spec.n_embd * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_gate_buf, mw * spec.n_ff * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_up_buf, mw * spec.n_ff * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_logits, mw * static_cast<size_t>(hooks.n_vocab) * sizeof(float)));
    G4DF_CK(cudaMalloc(&d_argmax, mw * sizeof(int32_t)));
    split_scratch_floats = mw * static_cast<size_t>(spec.n_head) * 16ull * static_cast<size_t>(spec.head_dim + 2);
    G4DF_CK(cudaMalloc(&d_split_scratch, split_scratch_floats * sizeof(float)));

    // Precompute mask token embedding on GPU using shared target embedding table.
    const int32_t mask_tok = spec.mask_token_id;
    G4DF_CK(cudaMemcpy(d_tok_buf, &mask_tok, sizeof(int32_t), cudaMemcpyHostToDevice));
    hooks.embed_fn(d_tok_buf, 1, eff_embd_scale, d_mask_embd, nullptr);
    G4DF_CK(cudaDeviceSynchronize());
  }

  void cleanup() noexcept {
    (void)cudaSetDevice(device);
    kern::cublas_destroy(cublas);
    auto cf = [](auto*& p) { if (p) { (void)cudaFree(p); p = nullptr; } };
    for (auto& lg : layers) {
      cf(lg.d_attn_norm); cf(lg.d_ffn_norm); cf(lg.d_q_norm); cf(lg.d_k_norm);
      cf(lg.wq.ptr); cf(lg.wk.ptr); cf(lg.wv.ptr); cf(lg.wo.ptr);
      cf(lg.wgate.ptr); cf(lg.wup.ptr); cf(lg.wdown.ptr);
      cf(lg.d_k_cache); cf(lg.d_v_cache);
    }
    layers.clear();
    cf(w_fc.ptr); cf(d_hidden_norm); cf(d_output_norm);
    cf(d_mask_embd); cf(d_tok_buf); cf(d_slots); cf(d_pos);
    cf(d_tap_f32); cf(d_fc_out); cf(d_ctx_feat); cf(d_x); cf(d_x_norm);
    cf(d_q); cf(d_k_raw); cf(d_v_raw); cf(d_attn_out); cf(d_proj_tmp);
    cf(d_gate_buf); cf(d_up_buf); cf(d_logits); cf(d_argmax); cf(d_split_scratch);
  }

  ~Impl() { cleanup(); }
};

Gemma4DFlash::Gemma4DFlash(const gguf::ModelFiles& mf, int device, int max_slots, int max_context,
                           DFlashTargetHooks hooks)
    : impl_(std::make_unique<Impl>(mf, device, max_slots, max_context, std::move(hooks))) {}

Gemma4DFlash::~Gemma4DFlash() = default;

const DFlashSpec& Gemma4DFlash::spec() const { return impl_->spec; }
int Gemma4DFlash::block_size() const { return impl_->spec.block_size; }

int Gemma4DFlash::committed_len(int slot) const {
  if (slot < 0 || slot >= impl_->max_slots) return 0;
  return impl_->committed[static_cast<size_t>(slot)];
}

void Gemma4DFlash::reset_slot(int slot) {
  if (slot >= 0 && slot < impl_->max_slots) impl_->committed[static_cast<size_t>(slot)] = 0;
}

void Gemma4DFlash::truncate_slot(int slot, int new_len) {
  if (slot >= 0 && slot < impl_->max_slots) {
    impl_->committed[static_cast<size_t>(slot)] = std::clamp(new_len, 0, impl_->committed[static_cast<size_t>(slot)]);
  }
}

void Gemma4DFlash::ingest_taps(int slot, const uint16_t* d_taps_bf16, int start_pos, int n_tokens, cudaStream_t s) {
  if (!d_taps_bf16 || n_tokens <= 0 || slot < 0 || slot >= impl_->max_slots) return;
  G4DF_CK(cudaSetDevice(impl_->device));
  const auto& sp = impl_->spec;
  const int concat_d = sp.concat_tap_dim();

  std::vector<int32_t> h_slots(static_cast<size_t>(kDfIngestChunk), slot);
  std::vector<int32_t> h_pos(static_cast<size_t>(kDfIngestChunk));

  for (int off = 0; off < n_tokens; off += kDfIngestChunk) {
    const int ch = std::min(kDfIngestChunk, n_tokens - off);
    for (int i = 0; i < ch; ++i) h_pos[static_cast<size_t>(i)] = start_pos + off + i;
    G4DF_CK(cudaMemcpyAsync(impl_->d_slots, h_slots.data(), static_cast<size_t>(ch) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, s));
    G4DF_CK(cudaMemcpyAsync(impl_->d_pos, h_pos.data(), static_cast<size_t>(ch) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, s));

    kern::launch_g4_unpack_bf16(
        d_taps_bf16 + static_cast<size_t>(off) * concat_d,
        static_cast<int64_t>(ch) * concat_d, impl_->d_tap_f32, s);
    kern::launch_g4_linear(&impl_->cublas, impl_->w_fc.type, impl_->w_fc.ptr, impl_->w_fc.row_bytes,
                           impl_->d_tap_f32, impl_->d_fc_out,
                           ch, sp.n_embd, concat_d, concat_d, sp.n_embd, false, false, false, s);
    kern::launch_g4_rmsnorm(impl_->d_fc_out, impl_->d_hidden_norm, sp.rms_eps, impl_->d_ctx_feat, ch, sp.n_embd, s);

    for (int l = 0; l < sp.n_layer; ++l) {
      auto& lg = impl_->layers[static_cast<size_t>(l)];
      if (!lg.is_sliding && start_pos + off + ch > lg.kv_cap) {
        vx::fail("gemma4 DFlash: context overflow at pos {} (cap={})", start_pos + off + ch, lg.kv_cap);
      }
      kern::launch_g4_linear(&impl_->cublas, lg.wk.type, lg.wk.ptr, lg.wk.row_bytes,
                             impl_->d_ctx_feat, impl_->d_k_raw,
                             ch, sp.kv_dim(), sp.n_embd, sp.n_embd, sp.kv_dim(), false, false, false, s);
      kern::launch_g4_linear(&impl_->cublas, lg.wv.type, lg.wv.ptr, lg.wv.row_bytes,
                             impl_->d_ctx_feat, impl_->d_v_raw,
                             ch, sp.kv_dim(), sp.n_embd, sp.n_embd, sp.kv_dim(), false, false, false, s);
      // Context K/V write (n_head_q = 0 -> skips Q, writes normalized + RoPE'd K and raw V).
      kern::launch_g4_qkv_prep_and_kv_write(
          nullptr, impl_->d_k_raw, impl_->d_v_raw,
          nullptr, lg.d_k_norm, nullptr,
          impl_->d_slots, impl_->d_pos,
          ch, /*n_head_q=*/0, sp.n_head_kv, sp.head_dim, sp.head_dim / 2,
          sp.rope_base, /*prop_rope_denom=*/false, sp.rms_eps,
          /*v_norm_noweight=*/false, lg.is_sliding, lg.kv_cap,
          KvMode::F16, lg.d_k_cache, lg.d_v_cache, nullptr, nullptr, s);
    }
  }
  impl_->committed[static_cast<size_t>(slot)] = start_pos + n_tokens;
}

void Gemma4DFlash::propose_block(int slot, int32_t root_token, int n_draft,
                                 std::vector<int32_t>& draft_out,
                                 bool want_logits, std::vector<float>* logits_out,
                                 cudaStream_t s) {
  draft_out.clear();
  if (n_draft <= 0 || slot < 0 || slot >= impl_->max_slots) return;
  G4DF_CK(cudaSetDevice(impl_->device));
  const auto& sp = impl_->spec;
  const int eff_draft = std::min(n_draft, sp.block_size - 1);
  const int q_len = eff_draft + 1;
  const int start = impl_->committed[static_cast<size_t>(slot)];

  std::vector<int32_t> h_slots(static_cast<size_t>(q_len), slot);
  std::vector<int32_t> h_pos(static_cast<size_t>(q_len));
  for (int m = 0; m < q_len; ++m) h_pos[static_cast<size_t>(m)] = start + m;
  G4DF_CK(cudaMemcpyAsync(impl_->d_slots, h_slots.data(), static_cast<size_t>(q_len) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, s));
  G4DF_CK(cudaMemcpyAsync(impl_->d_pos, h_pos.data(), static_cast<size_t>(q_len) * sizeof(int32_t),
                          cudaMemcpyHostToDevice, s));

  // Row 0 = root_token embedding, Rows 1..q_len-1 = mask_token embedding.
  G4DF_CK(cudaMemcpyAsync(impl_->d_tok_buf, &root_token, sizeof(int32_t), cudaMemcpyHostToDevice, s));
  impl_->hooks.embed_fn(impl_->d_tok_buf, 1, impl_->eff_embd_scale, impl_->d_x, s);
  kern::launch_g4_fill_rows(impl_->d_mask_embd, eff_draft, sp.n_embd, impl_->d_x + sp.n_embd, s);

  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(sp.head_dim));

  for (int l = 0; l < sp.n_layer; ++l) {
    auto& lg = impl_->layers[static_cast<size_t>(l)];
    if (!lg.is_sliding && start + q_len > lg.kv_cap) {
      vx::fail("gemma4 DFlash: propose_block context overflow at pos {} (cap={})", start + q_len, lg.kv_cap);
    }

    // Attention sublayer (bidirectional across the draft block, attending over context + draft block).
    kern::launch_g4_rmsnorm(impl_->d_x, lg.d_attn_norm, sp.rms_eps, impl_->d_x_norm, q_len, sp.n_embd, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wq.type, lg.wq.ptr, lg.wq.row_bytes,
                           impl_->d_x_norm, impl_->d_q,
                           q_len, sp.q_dim(), sp.n_embd, sp.n_embd, sp.q_dim(), false, false, false, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wk.type, lg.wk.ptr, lg.wk.row_bytes,
                           impl_->d_x_norm, impl_->d_k_raw,
                           q_len, sp.kv_dim(), sp.n_embd, sp.n_embd, sp.kv_dim(), false, false, false, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wv.type, lg.wv.ptr, lg.wv.row_bytes,
                           impl_->d_x_norm, impl_->d_v_raw,
                           q_len, sp.kv_dim(), sp.n_embd, sp.n_embd, sp.kv_dim(), false, false, false, s);
    kern::launch_g4_qkv_prep_and_kv_write(
        impl_->d_q, impl_->d_k_raw, impl_->d_v_raw,
        lg.d_q_norm, lg.d_k_norm, nullptr,
        impl_->d_slots, impl_->d_pos,
        q_len, sp.n_head, sp.n_head_kv, sp.head_dim, sp.head_dim / 2,
        sp.rope_base, /*prop_rope_denom=*/false, sp.rms_eps,
        /*v_norm_noweight=*/false, lg.is_sliding, lg.kv_cap,
        KvMode::F16, lg.d_k_cache, lg.d_v_cache, nullptr, nullptr, s);
    kern::launch_g4_attention(
        impl_->d_q, lg.d_k_cache, lg.d_v_cache, nullptr, nullptr,
        impl_->d_slots, impl_->d_pos,
        q_len, sp.n_head, sp.n_head_kv, sp.head_dim,
        attn_scale, lg.is_sliding, lg.is_sliding ? sp.sliding_window : 0, lg.kv_cap,
        start + q_len, KvMode::F16,
        impl_->d_split_scratch, impl_->split_scratch_floats,
        impl_->d_attn_out, s,
        /*bidirectional_block=*/true, start, q_len);
    kern::launch_g4_linear(&impl_->cublas, lg.wo.type, lg.wo.ptr, lg.wo.row_bytes,
                           impl_->d_attn_out, impl_->d_proj_tmp,
                           q_len, sp.n_embd, sp.q_dim(), sp.q_dim(), sp.n_embd, false, false, false, s);
    kern::launch_g4_add2(impl_->d_x, impl_->d_proj_tmp, impl_->d_x,
                         static_cast<int64_t>(q_len) * sp.n_embd, s);

    // SwiGLU MLP sublayer
    kern::launch_g4_rmsnorm(impl_->d_x, lg.d_ffn_norm, sp.rms_eps, impl_->d_x_norm, q_len, sp.n_embd, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wgate.type, lg.wgate.ptr, lg.wgate.row_bytes,
                           impl_->d_x_norm, impl_->d_gate_buf,
                           q_len, sp.n_ff, sp.n_embd, sp.n_embd, sp.n_ff, false, false, false, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wup.type, lg.wup.ptr, lg.wup.row_bytes,
                           impl_->d_x_norm, impl_->d_up_buf,
                           q_len, sp.n_ff, sp.n_embd, sp.n_embd, sp.n_ff, false, false, false, s);
    kern::launch_g4_swiglu(impl_->d_gate_buf, impl_->d_up_buf, impl_->d_gate_buf,
                           static_cast<int64_t>(q_len) * sp.n_ff, s);
    kern::launch_g4_linear(&impl_->cublas, lg.wdown.type, lg.wdown.ptr, lg.wdown.row_bytes,
                           impl_->d_gate_buf, impl_->d_proj_tmp,
                           q_len, sp.n_embd, sp.n_ff, sp.n_ff, sp.n_embd, false, false, false, s);
    kern::launch_g4_add2(impl_->d_x, impl_->d_proj_tmp, impl_->d_x,
                         static_cast<int64_t>(q_len) * sp.n_embd, s);
  }

  // Final norm on draft rows [1 .. eff_draft] -> shared target LM head + optional softcap.
  kern::launch_g4_rmsnorm(impl_->d_x + sp.n_embd, impl_->d_output_norm, sp.rms_eps,
                          impl_->d_x_norm, eff_draft, sp.n_embd, s);
  impl_->hooks.lm_head_fn(impl_->d_x_norm, eff_draft, impl_->d_logits, s);
  if (sp.final_logit_softcap > 0.0f) {
    kern::launch_g4_softcap_inplace(
        impl_->d_logits, static_cast<int64_t>(eff_draft) * impl_->hooks.n_vocab, sp.final_logit_softcap, s);
  }
  kern::launch_g4_argmax_simple(impl_->d_logits, eff_draft, impl_->hooks.n_vocab, impl_->d_argmax, s);

  draft_out.resize(static_cast<size_t>(eff_draft));
  G4DF_CK(cudaMemcpyAsync(draft_out.data(), impl_->d_argmax,
                          static_cast<size_t>(eff_draft) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
  if (want_logits && logits_out) {
    logits_out->resize(static_cast<size_t>(eff_draft) * impl_->hooks.n_vocab);
    G4DF_CK(cudaMemcpyAsync(logits_out->data(), impl_->d_logits,
                            logits_out->size() * sizeof(float), cudaMemcpyDeviceToHost, s));
  }
  G4DF_CK(cudaStreamSynchronize(s));
}

}  // namespace vx::gemma4
