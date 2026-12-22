#pragma once
// Qwen4 / Qwen3-VL Vision Encoder (mmproj GGUF loader + 27-layer ViT + 2x2 spatial patch merger).
// Supports standalone mmproj-*.gguf (F16 / BF16 / F32 / quantized) or embedded v.* tensors,
// runs on CUDA via block-streaming cuBLAS/CUDA kernels (<85 MB peak VRAM) with automatic
// multi-threaded CPU FP32 fallback for host-only builds and ultra-tight VRAM environments.
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf/gguf.h"
#include "vision/image.h"
#include "vision/vision_cuda.h"
#include "vision/vision_types.h"

namespace vx::vision {

struct VisionConfig {
  VisionArch vision_arch = VisionArch::Qwen4VL;
  std::string projector_type;
  int n_layer = 27;
  int hidden_size = 1152;
  int n_head = 16;
  int d_head = 72;
  int intermediate_size = 4304;
  int projection_dim = 2048;
  int patch_size = 16;
  int spatial_merge_size = 2;          // Qwen4: 2 (2x2 merger); Gemma4: pooling_kernel_size (3 = 3x3 avg-pool)
  int num_position_embeddings = 2304;  // Qwen4: S*S grid; Gemma4: 2 * position_embedding_size
  int position_embedding_size = 10240; // Gemma4: lookup table size per axis [2, position_embedding_size, H]
  int default_output_length = 280;     // Gemma4: default max soft tokens (70/140/280/560/1120)
  int default_image_size = 768;
  float rope_theta = 100.0f;           // Gemma4 2D axial RoPE theta (100.0f)
  bool standardize = false;            // Gemma4 optional `(h - std_bias) * std_scale` after spatial pool
  int32_t image_token_id = 258880;     // Gemma4 soft token / Mistral5 [IMG] (10)
  int32_t image_start_token_id = 255999;
  int32_t image_break_token_id = -1;   // Mistral5 [IMG_BREAK] (12)
  int32_t image_end_token_id = 258882; // Gemma4 <image|> / Mistral5 [IMG_END] (13)
  float image_mean[3] = {0.5f, 0.5f, 0.5f};
  float image_std[3] = {0.5f, 0.5f, 0.5f};
  float ln_eps = 1e-6f;
  bool use_gelu = true;
  bool has_temporal_patch = true;
  bool has_post_ln = false;
  bool add_pre_mm_projector_layer_norm = false;  // Mistral 5 pre_mm_projector_norm (RMSNorm)
  bool projector_gelu_tanh = true;               // Mistral 5 vision_language_adapter GELU tanh approx
  VisionWeightQuant weight_quant = VisionWeightQuant::FP16;
  int64_t min_pixels = 65536;
  int64_t default_max_pixels = 1003520;  // ~1024x980 (~1000 vision tokens); configurable via VX_VISION_MAX_PIXELS
  std::vector<bool> deepstack_layers;
  uint64_t total_weight_bytes = 0;
  int n_tensors = 0;
};

// Parses vision linear weight storage quant ("fp16", "int8", "int8row", "q4", "q4_0").
VisionWeightQuant parse_vision_quant(std::string_view s, VisionWeightQuant dflt = VisionWeightQuant::Int8Row);
const char* vision_weight_quant_name(VisionWeightQuant q);

// Returns true if `mf` contains supported vision encoder tensors (Qwen4VL, Gemma4 SigLIP, or Mistral5/Pixtral FITQ/GGUF).
bool has_vision_tensors(const gguf::ModelFiles& mf);

// Parses ViT architecture metadata and validates tensor shapes from an mmproj or embedded VLM (GGUF or FITQ 1.0).
VisionConfig parse_vision_config(const gguf::ModelFiles& mf);

// Resolves mmproj path: explicit `--mmproj` > `VX_MMPROJ` > auto-discovered `mmproj*.gguf` beside `model_path`.
// Returns empty string when none is found (and no explicit path was forced). Throws if an explicit path is invalid.
std::string discover_mmproj_path(const std::string& model_path, const std::string& explicit_mmproj = "");

struct VisionCacheStats {
  size_t hits = 0;
  size_t misses = 0;
  size_t entries = 0;
  size_t capacity = 0;
};

// Formats a concise human-readable description of a loaded mmproj GGUF or embedded FITQ vision encoder.
std::string format_vision_summary(const VisionConfig& cfg, const std::string& source_path = "");

class VisionEncoder {
 public:
  // Loads vision weights eagerly from standalone mmproj GGUF or FITQ 1.0 path (UTF-8).
  static std::shared_ptr<VisionEncoder> load_file(const std::string& mmproj_path,
                                                  int expected_llm_hidden = 0,
                                                  VisionWeightQuant quant = VisionWeightQuant::FP16);

  // Loads vision weights eagerly from an already-opened ModelFiles (standalone mmproj or embedded GGUF/FITQ).
  static std::shared_ptr<VisionEncoder> load(const gguf::ModelFiles& mf,
                                             const std::string& source_path = "",
                                             int expected_llm_hidden = 0,
                                             VisionWeightQuant quant = VisionWeightQuant::FP16);

  // Lazy-init wrapper: parses metadata only (0 B weight RAM, 0 B VRAM) and loads compact Int8Row/Q4_0 weights
  // on-demand when the first image request arrives. Call unload_weights() to release weight RAM again (e.g. on sleep()).
  static std::shared_ptr<VisionEncoder> load_lazy(const gguf::ModelFiles& mf,
                                                  const std::string& source_path,
                                                  int expected_llm_hidden = 0,
                                                  VisionWeightQuant quant = VisionWeightQuant::Int8Row);

  const VisionConfig& config() const { return cfg_; }
  void set_default_max_pixels(int64_t px);
  const std::string& source_path() const { return source_path_; }
  std::string summary() const { return format_vision_summary(cfg_, source_path_); }
  VisionCacheStats cache_stats() const;
  void clear_cache() const;
  bool weights_loaded() const;
  uint64_t loaded_weight_bytes() const;
  void unload_weights() const;

  // Encodes a decoded RGB image into a VisionSpan (`embeds` [n_tokens * projection_dim] FP32).
  // `cuda_device >= 0` uses CUDA when available (falling back cleanly to CPU on host builds or OOM);
  // `cuda_device < 0` forces CPU FP32 (useful for deterministic host tests).
  VisionSpan encode_image(const RgbImage& img,
                          const std::string& digest_hex = "",
                          int64_t max_pixels_override = -1,
                          int cuda_device = 0) const;

  // Decodes raw compressed image bytes (PNG/JPEG/etc.), hashes them with SHA-256, and encodes.
  VisionSpan encode_bytes(const uint8_t* data,
                          size_t len,
                          int64_t max_pixels_override = -1,
                          int cuda_device = 0) const;

  // Helper exposed for unit tests: exact align_corners=true bilinear 2D position embedding interpolation
  // in spatial-merge order [gh * gw, hidden_size].
  std::vector<float> interpolate_pos_embed(int gh, int gw) const;

  // Helper exposed for unit tests: exact 2D Vision RoPE tables cos/sin [gh * gw, d_head / 2].
  void build_vision_rope_2d(int gh, int gw, std::vector<float>& cos_out, std::vector<float>& sin_out) const;

  // Helper exposed for unit tests: exact Pixtral/Mistral5 2D axial RoPE tables cos/sin [gh * gw, d_head / 2].
  void build_pixtral_rope_2d(int gh, int gw, std::vector<float>& cos_out, std::vector<float>& sin_out) const;

 private:
  VisionConfig cfg_;
  bool max_pixels_explicit_ = false;
  std::string source_path_;
  int expected_llm_hidden_ = 0;
  bool lazy_mode_ = false;
  mutable std::mutex load_mu_;
  mutable bool weights_ready_ = false;

  mutable std::vector<uint16_t> patch_w_;      // [H, patch_dim] FP16 (W0 + W1 for still images)
  mutable std::vector<float> patch_b_;         // [H] FP32
  mutable std::vector<float> pre_ln_w_;        // Mistral5 vision_encoder.ln_pre.weight [H] FP32
  mutable std::vector<float> pos_embd_;        // [num_pos, H] FP32
  mutable std::vector<VisionLayerWeights> layers_;
  mutable std::vector<float> post_ln_w_;       // [H] FP32 (Qwen4VL post_ln / Mistral5 pre_mm_projector_norm)
  mutable std::vector<float> post_ln_b_;       // [H] FP32
  mutable std::vector<uint16_t> mm_merger_w_;  // Mistral5 patch_merger.merging_layer [H, H*s*s] FP16
  mutable std::vector<uint8_t> mm_merger_q_;
  mutable std::vector<float> mm_merger_s_;
  mutable std::vector<uint16_t> mm0_w_;        // Qwen4VL [merge_dim, merge_dim] / Mistral5 w_in [out_dim, H] FP16
  mutable std::vector<uint8_t> mm0_q_;
  mutable std::vector<float> mm0_s_;
  mutable std::vector<float> mm0_b_;           // [merge_dim] FP32
  mutable std::vector<uint16_t> mm2_w_;        // Qwen4VL [out_dim, merge_dim] / Gemma4 [out_dim, H] / Mistral5 w_out [out_dim, out_dim]
  mutable std::vector<uint8_t> mm2_q_;
  mutable std::vector<float> mm2_s_;
  mutable std::vector<float> mm2_b_;           // [out_dim] FP32 (optional on Gemma4 / Mistral5)
  mutable std::vector<float> std_bias_;        // Gemma4 optional [H] FP32
  mutable std::vector<float> std_scale_;       // Gemma4 optional [H] FP32

  void populate_weights(const gguf::ModelFiles& mf) const;
  void ensure_weights_loaded() const;

  void forward_cpu(const float* patches,
                   const float* pos_emb,
                   const float* rope_cos,
                   const float* rope_sin,
                   int n_patches,
                   int n_merged,
                   float* out_embeds) const;

  void forward_cpu_gemma4(const float* patches,
                          const float* pos_emb,
                          const float* rope_cos,
                          const float* rope_sin,
                          int grid_h,
                          int grid_w,
                          int n_patches,
                          int n_merged,
                          float* out_embeds) const;

  void forward_cpu_mistral5(const float* patches,
                            const float* rope_cos,
                            const float* rope_sin,
                            int grid_h,
                            int grid_w,
                            int n_patches,
                            int n_merged,
                            float* out_embeds) const;

  VisionSpan encode_image_impl(const RgbImage& img,
                               const std::string& digest_hex,
                               int64_t max_px,
                               int cuda_device,
                               bool* ran_cuda_out = nullptr) const;
  bool cache_lookup(const std::string& key, VisionSpan& out) const;
  void cache_store(const std::string& key, const VisionSpan& span) const;

  struct CacheEntry {
    std::string key;
    VisionSpan span;
  };
  size_t cache_cap_ = 16;
  mutable std::mutex cache_mu_;
  mutable std::list<CacheEntry> cache_lru_;
  mutable std::unordered_map<std::string, std::list<CacheEntry>::iterator> cache_map_;
  mutable size_t cache_hits_ = 0;
  mutable size_t cache_misses_ = 0;
};

}  // namespace vx::vision
