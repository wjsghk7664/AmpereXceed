#pragma once
// CUDA backend hook for Qwen4 / Qwen3-VL ViT vision encoding.
// Declared host-only so vxhost has zero dependency on CUDA; vxcuda registers the implementation.
#include <cstdint>
#include <string>
#include <vector>

namespace vx::vision {

struct VisionLayerWeights {
  // Compact FP16 row-major linear weights [out, in] + FP32 biases/norms.
  std::vector<uint16_t> qkv_w;   // [3*H, H]
  std::vector<float> qkv_b;      // [3*H]
  std::vector<uint16_t> out_w;   // [H, H]
  std::vector<float> out_b;      // [H]
  std::vector<float> ln1_w;      // [H]
  std::vector<float> ln1_b;      // [H]
  std::vector<float> ln2_w;      // [H]
  std::vector<float> ln2_b;      // [H]
  std::vector<uint16_t> up_w;    // [FF, H]
  std::vector<float> up_b;       // [FF]
  std::vector<uint16_t> dn_w;    // [H, FF]
  std::vector<float> dn_b;       // [H]
};

struct VisionCudaRequest {
  int device = 0;
  int n_patches = 0;
  int n_merged = 0;
  int n_layer = 0;
  int hidden = 0;      // 1152
  int n_head = 0;      // 16
  int d_head = 0;      // 72
  int inter = 0;       // 4304
  int merge_dim = 0;   // 4608 (= hidden * merge_size^2)
  int out_dim = 0;     // 2048
  int patch_dim = 0;   // 768 (= 3 * 16 * 16)
  float ln_eps = 1e-6f;
  bool use_gelu_tanh = true;

  // Inputs (host pointers):
  const float* patches = nullptr;      // [n_patches, patch_dim] FP32
  const float* pos_emb = nullptr;      // [n_patches, hidden] FP32 (already bilinear-interpolated in spatial-merge order)
  const float* rope_cos = nullptr;     // [n_patches, d_head / 2] FP32
  const float* rope_sin = nullptr;     // [n_patches, d_head / 2] FP32

  // Weights (host pointers):
  const uint16_t* patch_w = nullptr;   // [hidden, patch_dim] FP16 (W0 + W1 for still images)
  const float* patch_b = nullptr;      // [hidden] FP32
  const VisionLayerWeights* layers = nullptr;  // [n_layer]
  const float* post_ln_w = nullptr;    // [hidden] FP32 (optional)
  const float* post_ln_b = nullptr;    // [hidden] FP32 (optional)
  const uint16_t* mm0_w = nullptr;     // [merge_dim, merge_dim] FP16
  const float* mm0_b = nullptr;        // [merge_dim] FP32
  const uint16_t* mm2_w = nullptr;     // [out_dim, merge_dim] FP16
  const float* mm2_b = nullptr;        // [out_dim] FP32

  // Output (host buffer pre-allocated to [n_merged * out_dim] FP32):
  float* out_embeds = nullptr;
};

using CudaVisionForwardFn = bool (*)(const VisionCudaRequest& req, std::string* err_out);

// Registered by vxcuda (vision_cuda.cu). Returns true if CUDA executed the forward pass;
// returns false (populating err_out) if CUDA is unavailable or VRAM is exhausted so the caller
// can cleanly fall back to multi-threaded CPU FP32 without crashing.
void register_cuda_vision_forward(CudaVisionForwardFn fn);
CudaVisionForwardFn get_cuda_vision_forward();

#ifdef VX_HAVE_CUDA
// Implemented in src/vision/vision_cuda.cu (vxcuda). Calling this guarantees MSVC/LD pulls in vision_cuda.cu.obj.
void init_cuda_vision_backend();
#endif

}  // namespace vx::vision
