#pragma once
// Image decoding (PNG/JPEG/BMP/GIF/TGA/PNM via stb_image), base64/data-URI parsing,
// Qwen4/Qwen2VL smart_resize, antialiased bicubic resampling, and spatial-merge patch extraction.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vx::vision {

struct RgbImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // tightly packed H * W * 3 (R, G, B)
};

struct PatchBatch {
  int grid_h = 0;
  int grid_w = 0;
  int patch_size = 16;
  int merge_size = 2;
  // [grid_h * grid_w, 3 * patch_size * patch_size] in spatial-merge order (by, bx, dy, dx),
  // each patch laid out as [c][ky][kx] with kx innermost (matching GGUF v.patch_embd.weight).
  std::vector<float> patches;
};

// Strict base64 decoder (ignores ASCII whitespace, validates alphabet/padding, enforces byte cap).
std::vector<uint8_t> base64_decode(std::string_view input, size_t max_bytes = 64u << 20);

// Decodes either raw base64 (Ollama `images`) or a `data:image/...;base64,...` URI (OpenAI `image_url`).
// Rejects remote http(s):// and file:// URLs to prevent SSRF on HTTP serving endpoints.
std::vector<uint8_t> decode_data_uri_or_base64(std::string_view s, size_t max_bytes = 64u << 20);

// Decodes PNG/JPEG/BMP/GIF/TGA/PSD/HDR/PIC/PNM bytes into 3-channel RGB (enforcing safe dimension caps).
RgbImage decode_image_bytes(const uint8_t* data, size_t len);

// Reads an image file from disk (UTF-8 path) and returns both raw bytes (for SHA-256) and decoded RGB.
std::pair<std::vector<uint8_t>, RgbImage> load_image_file(const std::string& path, size_t max_bytes = 64u << 20);

// Exact Qwen4 / Qwen2VL smart_resize: computes (resized_h, resized_w) divisible by `factor` (patch_size * merge_size)
// respecting [min_pixels, max_pixels] and aspect ratio <= 200.
std::pair<int, int> smart_resize(int height, int width, int factor = 32,
                                 int64_t min_pixels = 65536, int64_t max_pixels = 1003520);

// Separable antialiased bicubic (Keys a = -0.75) RGB resize matching PIL/PyTorch bicubic quality.
RgbImage resize_bicubic_rgb(const RgbImage& src, int out_w, int out_h);

// Extracts normalized patches in 2x2 (or merge_size x merge_size) spatial-merge block order.
PatchBatch extract_spatial_merge_patches(const RgbImage& resized,
                                         int patch_size,
                                         int merge_size,
                                         const float mean[3],
                                         const float stdv[3]);

// Lowercase hex SHA-256 of raw image bytes (self-contained so vxhost has no dependency on vxserve).
std::string sha256_hex_bytes(const uint8_t* data, size_t len);

}  // namespace vx::vision
