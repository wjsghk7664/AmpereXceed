#pragma once
// Self-contained host-only model bundle discovery, cache management (`vx list` / `vx rm`),
// `--models-dir` Router Mode scanning, `.toml`/`.json` config loading, and Damerau-Levenshtein CLI
// typo suggestions for the AmpereXceed server (`vx`).

#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace vx::serve {

struct DiscoveredServeBundle {
  std::filesystem::path model_path;    // Primary .gguf (shard 1) or .fitq file
  std::vector<std::filesystem::path> shard_paths;  // Exact 1-per-index verified shard paths (or {model_path} for single)
  std::filesystem::path drafter_path;  // Auto-discovered sibling .vxd/.gguf MTP drafter file ONLY (optional)
  std::filesystem::path dflash_dir;    // Auto-discovered sibling HF DFlash2 directory (config.json + .safetensors, optional)
  std::filesystem::path vision_path;   // Auto-discovered sibling mmproj vision projector (optional)
  std::string model_id;                // Stable display/router ID (dir-qualified <subdir>/<stem> for subdirs, shard-1 stem for splits)
  std::string display_name;            // Short base stem (without -00001-of-NNNNN for split GGUF)
  std::string source_dir;              // Canonical directory holding primary model file
  std::string quant_tag;               // Inferred quantization tag (e.g., Q4_K_M, FITQ_T3P5)
  uint64_t total_bytes = 0;            // Combined size across shards / primary file
  int shard_count = 1;                 // >1 for split GGUF bundles
  bool is_fitq = false;
};

struct CachedServeModelInfo {
  std::string id;
  std::filesystem::path entry_path;  // Primary model path or bundle directory
  DiscoveredServeBundle bundle;
  int64_t modified_unix = 0;
};

struct ResolvedServeCatalogEntry {
  std::string id;
  bool is_cache = false;
  std::filesystem::path root_dir;
  DiscoveredServeBundle bundle;
  int64_t modified_unix = 0;
};

// Default AmpereXceed model cache directory:
//   override_dir -> $VX_CACHE_DIR -> %LOCALAPPDATA%/AmpereXceed/models (Win32)
//   -> $XDG_CACHE_HOME/amperexceed/models or $HOME/.cache/amperexceed/models (POSIX).
std::filesystem::path default_vx_cache_dir(const std::filesystem::path& override_dir = {});

// Auto-discover main model (.gguf single/split with completeness check or .fitq)
// + sibling drafter + sibling mmproj.
DiscoveredServeBundle discover_serve_bundle(const std::filesystem::path& input,
                                            bool no_drafter = false,
                                            bool no_vision = false);

// Scan a `--models-dir` directory (root + up to 2 levels deep) for all runnable bundles.
// Uses OS canonical paths, `(base_stem, shard_total)` split completeness validation, and invariant shard-1 stem IDs.
std::vector<DiscoveredServeBundle> scan_serve_models_dir(const std::filesystem::path& dir,
                                                         bool no_drafter = false,
                                                         bool no_vision = false);

// Unified multi-root catalog resolution (physical-path deduplication + external-first final ID assignment)
// shared identically across `vx list`, `vx rm`, and `vx serve` Router Mode (Codex R5 P1-1).
std::vector<ResolvedServeCatalogEntry> resolve_serve_model_catalog(
    const std::vector<std::filesystem::path>& extra_dirs,
    const std::filesystem::path& cache_dir_override = {},
    bool include_cache = true,
    bool no_drafter = false,
    bool no_vision = false);

// List cached bundles from cache dir (+ optional extra directories).
std::vector<CachedServeModelInfo> list_cached_serve_models(
    const std::vector<std::filesystem::path>& extra_dirs = {},
    const std::filesystem::path& cache_dir_override = {});

// Remove a cached model bundle strictly within canonical cache root by exact listed ID,
// unambiguous alias, or explicit `hf:org/repo` (whole-repo deletion is restricted to `hf:` prefix).
// Refuses ambiguous queries, queries colliding with external visible directories (`extra_dirs`, e.g. `./models`),
// or partial shard deletion failures.
bool remove_cached_serve_model(std::string_view query,
                               std::string& removed_id_out,
                               std::string& err_out,
                               const std::filesystem::path& cache_dir_override = {},
                               const std::vector<std::filesystem::path>& extra_dirs = {});

// Load `.toml` or `.json` configuration into flat `kebab-case -> string` pairs.
bool load_serve_config_file(const std::filesystem::path& path,
                            std::map<std::string, std::string>& out_kv,
                            std::string& err_out);

// Damerau-Levenshtein (OSA) edit distance & closest CLI flag/subcommand suggestion.
size_t levenshtein_distance(std::string_view a, std::string_view b);
std::string suggest_closest_option(std::string_view unknown,
                                   const std::vector<std::string>& known,
                                   size_t max_dist = 3);

// Human-readable byte size formatter (e.g., "14.20 GB").
std::string format_serve_bytes(uint64_t bytes);

// Returns true if any `(base_stem, shard_total)` split GGUF group in `filenames`
// contains a duplicate `shard_idx` (e.g. `m-00002-of-00002.gguf` + `.GGUF`) or out-of-range shard index.
bool has_inconsistent_split_shards(const std::vector<std::string>& filenames);

struct ServeModelIdentity {
  std::filesystem::path phys_path;
  std::filesystem::path tok_dir;
};

// Unified physical-model path identity check (`fs::equivalent()` first, then `weakly_canonical` fallback),
// shared identically across `cmd_serve()` and `check_serve_model_id_collision()` (Codex R7 P1-4).
bool same_physical_model_path(const std::filesystem::path& a, const std::filesystem::path& b);

// Shared model-ID collision checker used by `cmd_serve()` (startup & hot-swap) and unit tests (Codex R6 P1-3).
// Distinguishes loading an EXISTING exact catalog model by its own registered catalog ID from creating
// a NEW dynamic alias that collides under Ollama `:latest` tag normalization (`primary` vs `primary:latest`).
bool check_serve_model_id_collision(
    const std::string& resolved_id,
    const ServeModelIdentity& candidate,
    const std::map<std::string, std::filesystem::path>& catalog_paths,
    const std::map<std::string, ServeModelIdentity>& alias_identities,
    std::string& collision_err_out);

}  // namespace vx::serve
