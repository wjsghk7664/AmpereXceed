#include "serve/bundle_discovery.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "gguf/gguf.h"
#include "platform/platform.h"

#ifndef CX_BRAND_NAME
#define CX_BRAND_NAME "AmpereXceed"
#endif
#ifndef CX_BRAND_SLUG
#define CX_BRAND_SLUG "amperexceed"
#endif

namespace vx::serve {

namespace fs = std::filesystem;

namespace {

std::string to_lower_ascii(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    out.push_back((c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c));
  }
  return out;
}

std::string trim_ws(std::string_view s) {
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.remove_prefix(1);
  while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.remove_suffix(1);
  return std::string(s);
}

std::string normalize_key(std::string_view key) {
  std::string out;
  out.reserve(key.size());
  for (unsigned char c : key) {
    if (c == '_') out.push_back('-');
    else if (c >= 'A' && c <= 'Z') out.push_back(static_cast<char>(c - 'A' + 'a'));
    else out.push_back(static_cast<char>(c));
  }
  return out;
}

bool ends_with_ci(std::string_view s, std::string_view suf) {
  if (s.size() < suf.size()) return false;
  return to_lower_ascii(s.substr(s.size() - suf.size())) == to_lower_ascii(suf);
}

// Strip ONLY trailing empty filename components from trailing `/` or `\` while preserving
// filesystem roots (`/` or `C:\`) — NEVER collapses `..` lexically before OS symlink resolution!
fs::path strip_trailing_separators(const fs::path& p) {
  fs::path out = p;
  while (!out.has_filename() && out.has_parent_path() && out.parent_path() != out) {
    out = out.parent_path();
  }
  return out;
}

fs::path resolve_existing_dir_canonical(const fs::path& raw, std::string* err_out = nullptr) {
  std::error_code ec;
  if (raw.empty() || !fs::is_directory(raw, ec)) return {};
  const fs::path canon = fs::canonical(raw, ec);
  if (ec || canon.empty()) {
    if (err_out) {
      *err_out = "cannot resolve canonical directory '" + vx::platform::path_to_utf8(raw) + "': " + ec.message();
      return {};
    }
    return strip_trailing_separators(raw);
  }
  return strip_trailing_separators(canon);
}

std::string dir_label_for_model_id(const fs::path& dir) {
  const fs::path clean = strip_trailing_separators(dir);
  const std::string fn = vx::platform::path_to_utf8(clean.filename());
  if (fn.empty() || fn == "." || fn == "..") return {};
  return fn;
}

bool path_components_equal(const fs::path& a, const fs::path& b) {
#if defined(_WIN32)
  return a == b || to_lower_ascii(vx::platform::path_to_utf8(a)) == to_lower_ascii(vx::platform::path_to_utf8(b));
#else
  return a == b;
#endif
}

bool paths_lexically_equal(const fs::path& a, const fs::path& b) {
  const fs::path sa = strip_trailing_separators(a);
  const fs::path sb = strip_trailing_separators(b);
  if (sa.empty() || sb.empty()) return false;
  auto ia = sa.begin(), ib = sb.begin();
  for (; ia != sa.end() && ib != sb.end(); ++ia, ++ib) {
    if (!path_components_equal(*ia, *ib)) return false;
  }
  return ia == sa.end() && ib == sb.end();
}

// Strict path-component prefix check on canonical paths (so `C:\cache` never matches `C:\cache2`).
bool is_path_component_prefix(const fs::path& canon_root, const fs::path& canon_cand, bool strict) {
  const fs::path r = strip_trailing_separators(canon_root);
  const fs::path c = strip_trailing_separators(canon_cand);
  if (r.empty() || c.empty()) return false;
  auto r_it = r.begin();
  auto c_it = c.begin();
  for (; r_it != r.end(); ++r_it, ++c_it) {
    if (c_it == c.end()) return false;
    if (!path_components_equal(*r_it, *c_it)) return false;
  }
  return strict ? (c_it != c.end()) : true;
}

// Inspects `fs::symlink_status` on EVERY directory component from `dir_path` up to `canon_root`
// AND verifies canonical containment (path-component prefix). Rejects any symlink/junction along the way!
bool is_safe_dir_under_canonical_root(const fs::path& dir_path, const fs::path& canon_root) {
  const fs::path r = strip_trailing_separators(canon_root);
  const fs::path d = strip_trailing_separators(dir_path);
  if (r.empty() || d.empty()) return false;
  std::error_code ec;
  fs::path cur = d;
  while (!paths_lexically_equal(cur, r)) {
    const fs::file_status st = fs::symlink_status(cur, ec);
    if (ec || fs::is_symlink(st) || !fs::is_directory(st)) return false;
    const fs::path cc = strip_trailing_separators(fs::canonical(cur, ec));
    if (ec || !is_path_component_prefix(r, cc, /*strict=*/true)) return false;
    if (!cur.has_parent_path() || cur.parent_path() == cur) return false;
    cur = strip_trailing_separators(cur.parent_path());
  }
  const fs::path canon_d = strip_trailing_separators(fs::canonical(d, ec));
  if (ec || !is_path_component_prefix(r, canon_d, /*strict=*/false)) return false;
  return true;
}

// Strict pre-deletion guard: inspects `fs::symlink_status` along every directory component from
// `target.parent_path()` up to `canon_root`, canonicalizes `target.parent_path()` and `target`,
// and refuses symlinks/junctions or anything outside `canon_root`.
bool is_safe_delete_target_under_canonical_root(const fs::path& target,
                                                const fs::path& canon_root,
                                                bool target_is_dir) {
  const fs::path t = strip_trailing_separators(target);
  const fs::path r = strip_trailing_separators(canon_root);
  if (t.empty() || r.empty() || paths_lexically_equal(t, r)) return false;
  if (!t.has_parent_path()) return false;
  const fs::path parent = strip_trailing_separators(t.parent_path());
  if (!is_safe_dir_under_canonical_root(parent, r)) return false;

  std::error_code ec;
  const fs::path canon_parent = strip_trailing_separators(fs::canonical(parent, ec));
  if (ec || !is_path_component_prefix(r, canon_parent, /*strict=*/false)) return false;

  const fs::file_status st = fs::symlink_status(t, ec);
  if (ec || fs::is_symlink(st)) return false;
  if (target_is_dir ? !fs::is_directory(st) : !fs::is_regular_file(st)) return false;

  const fs::path canon_t = strip_trailing_separators(fs::canonical(t, ec));
  if (ec || !is_path_component_prefix(r, canon_t, /*strict=*/true)) return false;
  return true;
}

// Safely remove a directory tree strictly inside `canon_root` without ever traversing or deleting
// through any symlink or NTFS junction (pre-flight verifies the entire tree before deleting anything).
bool safe_remove_dir_tree_under_root(const fs::path& dir, const fs::path& canon_root, std::string& err_out) {
  if (!is_safe_delete_target_under_canonical_root(dir, canon_root, /*target_is_dir=*/true)) {
    err_out = "refusing to delete path outside cache directory";
    return false;
  }
  std::vector<fs::path> files_to_delete;
  std::vector<fs::path> dirs_to_delete;
  std::function<bool(const fs::path&)> verify_tree = [&](const fs::path& cur) -> bool {
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(cur, ec)) {
      if (ec) {
        err_out = "failed to inspect '" + vx::platform::path_to_utf8(cur) + "': " + ec.message();
        return false;
      }
      const fs::path ep = ent.path();
      const fs::file_status st = fs::symlink_status(ep, ec);
      if (ec) {
        err_out = "failed to stat '" + vx::platform::path_to_utf8(ep) + "': " + ec.message();
        return false;
      }
      if (fs::is_symlink(st)) {
        err_out = "refusing to delete path containing symlink or junction: '" + vx::platform::path_to_utf8(ep) + "'";
        return false;
      }
      if (fs::is_directory(st)) {
        if (!is_safe_delete_target_under_canonical_root(ep, canon_root, /*target_is_dir=*/true)) {
          err_out = "refusing to delete path outside cache directory";
          return false;
        }
        if (!verify_tree(ep)) return false;
        dirs_to_delete.push_back(ep);
      } else {
        const fs::path canon_ep = strip_trailing_separators(fs::canonical(ep, ec));
        if (ec || !is_path_component_prefix(canon_root, canon_ep, /*strict=*/true)) {
          err_out = "refusing to delete path outside cache directory";
          return false;
        }
        files_to_delete.push_back(ep);
      }
    }
    if (ec) {
      err_out = "failed to inspect '" + vx::platform::path_to_utf8(cur) + "': " + ec.message();
      return false;
    }
    return true;
  };
  if (!verify_tree(dir)) return false;
  dirs_to_delete.push_back(dir);

  std::error_code ec;
  for (const auto& f : files_to_delete) {
    if (!fs::remove(f, ec) || ec) {
      err_out = "failed to remove '" + vx::platform::path_to_utf8(f) + "': " + ec.message();
      return false;
    }
  }
  for (const auto& d : dirs_to_delete) {
    if (!fs::remove(d, ec) || ec) {
      err_out = "failed to remove '" + vx::platform::path_to_utf8(d) + "': " + ec.message();
      return false;
    }
  }
  return true;
}

// Directory label relative to canonical root using `/` separators (e.g. "b__repo" or "org/repo", "" for root).
std::string relative_dir_label(const fs::path& dir, const fs::path& canon_root) {
  const fs::path d = strip_trailing_separators(dir);
  const fs::path r = strip_trailing_separators(canon_root);
  if (d.empty() || r.empty() || paths_lexically_equal(d, r)) return {};
  auto r_it = r.begin();
  auto d_it = d.begin();
  for (; r_it != r.end(); ++r_it, ++d_it) {
    if (d_it == d.end() || !path_components_equal(*r_it, *d_it)) {
      return dir_label_for_model_id(d);
    }
  }
  std::string out;
  for (; d_it != d.end(); ++d_it) {
    const std::string comp = vx::platform::path_to_utf8(*d_it);
    if (comp.empty() || comp == "." || comp == "..") continue;
    if (!out.empty()) out.push_back('/');
    out += comp;
  }
  return out;
}

struct SplitShardInfo {
  bool is_split = false;
  std::string base_stem;
  int shard_idx = 1;
  int shard_total = 1;
};

SplitShardInfo parse_split_gguf_name(std::string_view fname) {
  SplitShardInfo info;
  static const std::regex kSplitRe(R"(^(.+)-([0-9]{4,6})-of-([0-9]{4,6})\.gguf$)", std::regex::icase);
  std::cmatch m;
  if (std::regex_match(fname.data(), fname.data() + fname.size(), m, kSplitRe)) {
    info.is_split = true;
    info.base_stem = m[1].str();
    info.shard_idx = std::atoi(m[2].str().c_str());
    info.shard_total = std::atoi(m[3].str().c_str());
  }
  return info;
}

bool is_vision_filename(std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  return ends_with_ci(lo, ".gguf") &&
         (lo.find("mmproj") != std::string::npos || lo.find("vision_proj") != std::string::npos ||
          lo.find("vision-proj") != std::string::npos);
}

bool is_drafter_filename(std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  if (ends_with_ci(lo, ".vxd")) return true;
  if (!ends_with_ci(lo, ".gguf")) return false;
  const bool is_main_preset =
      (lo.find("win16g-dflash") != std::string::npos || lo.find("win12g-dflash") != std::string::npos ||
       lo.find("win16g_dflash") != std::string::npos || lo.find("win12g_dflash") != std::string::npos);
  if (is_main_preset) return false;
  return lo.find("dflash") != std::string::npos || lo.find("drafter") != std::string::npos ||
         lo.find("-draft") != std::string::npos || lo.find("_draft") != std::string::npos ||
         lo.find("mtp") != std::string::npos;
}

bool is_lora_filename_or_header(const fs::path& p, std::string_view fname) {
  const std::string lo = to_lower_ascii(fname);
  if (!ends_with_ci(lo, ".gguf")) return false;
  try {
    const auto sh = vx::gguf::read_shard(p, 0);
    for (const auto& [kk, vv] : sh.kv) {
      if (kk == "general.type" && vv.type == vx::gguf::ValueType::STRING && to_lower_ascii(vv.s) == "adapter") {
        return true;
      }
      if (kk == "adapter.type" || kk == "adapter.lora.alpha") return true;
    }
    return false;
  } catch (const std::exception&) {
  }
  return lo.find("lora") != std::string::npos;
}

bool is_hf_dflash_dir(const fs::path& dir) {
  std::error_code ec;
  if (!fs::is_directory(dir, ec)) return false;
  const std::string dname = to_lower_ascii(vx::platform::path_to_utf8(dir.filename()));
  if (dname.find("dflash") == std::string::npos && dname.find("drafter") == std::string::npos &&
      dname.find("dmtp") == std::string::npos) {
    return false;
  }
  if (!fs::is_regular_file(dir / "config.json", ec)) return false;
  for (const auto& entry : fs::directory_iterator(dir, ec)) {
    if (entry.is_regular_file(ec) && ends_with_ci(vx::platform::path_to_utf8(entry.path().filename()), ".safetensors")) {
      return true;
    }
  }
  return false;
}

std::string infer_quant_tag(std::string_view stem) {
  static const char* kKnown[] = {
      "FITQ_T5", "FITQ_T4", "FITQ_T3P5", "FITQ_T3", "FITQ_T2P5", "FITQ_T2", "FITQ",
      "VTQ_T5", "VTQ_T4", "VTQ_T3P5", "VTQ_T3", "VTQ_T2P5", "VTQ_T2",
      "NVFP4", "MXFP4", "MXFP8", "FP8", "BF16", "F16",
      "Q8_0", "Q6_K", "Q5_K_M", "Q5_K_S", "Q4_K_M", "Q4_K_S", "Q4_0",
      "Q3_K_L", "Q3_K_M", "Q3_K_S", "Q2_K", "IQ4_XS", "IQ4_NL", "IQ3_XXS", "IQ2_XXS"};
  std::string up(stem);
  for (char& c : up) {
    if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
  }
  for (const char* tag : kKnown) {
    if (up.find(tag) != std::string::npos) return tag;
  }
  return {};
}

void attach_siblings(const fs::path& dir,
                     const fs::path& main_model,
                     bool no_drafter,
                     bool no_vision,
                     DiscoveredServeBundle& out) {
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return;
  std::vector<fs::path> entries;
  for (const auto& e : fs::directory_iterator(dir, ec)) entries.push_back(e.path());
  std::sort(entries.begin(), entries.end());

  for (const auto& p : entries) {
    if (p == main_model) continue;
    const std::string fname = vx::platform::path_to_utf8(p.filename());
    if (fs::is_regular_file(p, ec)) {
      if (!no_vision && out.vision_path.empty() && is_vision_filename(fname)) {
        out.vision_path = p;
      } else if (!no_drafter && out.drafter_path.empty() && is_drafter_filename(fname)) {
        out.drafter_path = p;
      }
    } else if (fs::is_directory(p, ec)) {
      if (!no_drafter && out.dflash_dir.empty() && is_hf_dflash_dir(p)) {
        out.dflash_dir = p;
      }
    }
  }
}

struct ScannedServeEntry {
  fs::path path;                  // Primary file (shard 1 for split GGUF)
  std::vector<fs::path> shard_paths;  // Exact 1-per-index verified shard paths (or {path} for single)
  std::string base_name;
  uint64_t total_bytes = 0;
  int shard_count = 1;
  bool is_split = false;
  bool is_fitq = false;
};

// Scans a single directory for complete, runnable model entries:
// - Split GGUF groups are keyed strictly by `(base_stem, shard_total)` and MUST have exact 1-per-index shards `1..shard_total`!
// - Duplicate `shard_idx` (e.g. `m-00002-of-00002.gguf` + `.GGUF`), out-of-range shard index, or incomplete groups are rejected.
// - When `enforce_canon_root` is non-empty, symlinks pointing outside `enforce_canon_root` are skipped.
std::vector<ScannedServeEntry> scan_runnable_entries_in_dir(const fs::path& dir,
                                                            const fs::path& enforce_canon_root = {}) {
  std::vector<ScannedServeEntry> out;
  std::error_code ec;
  if (dir.empty() || !fs::is_directory(dir, ec)) return out;

  struct SplitGroup {
    fs::path shard1_path;
    uint64_t total_bytes = 0;
    std::map<int, fs::path> shard_paths;  // shard_idx -> exact file path (strictly 1 per index)
    bool inconsistent = false;
  };
  std::map<std::pair<std::string, int>, SplitGroup> split_groups;
  std::vector<fs::path> single_files;

  for (const auto& e : fs::directory_iterator(dir, ec)) {
    const fs::file_status sst = fs::symlink_status(e.path(), ec);
    if (ec) continue;
    if (!enforce_canon_root.empty() && fs::is_symlink(sst)) {
      const fs::path canon_ep = strip_trailing_separators(fs::canonical(e.path(), ec));
      if (ec || !is_path_component_prefix(enforce_canon_root, canon_ep, /*strict=*/true)) continue;
    }
    if (!e.is_regular_file(ec)) continue;
    const std::string fname = vx::platform::path_to_utf8(e.path().filename());
    if (is_vision_filename(fname) || is_drafter_filename(fname)) continue;
    if (ends_with_ci(fname, ".fitq")) {
      single_files.push_back(e.path());
    } else if (ends_with_ci(fname, ".gguf")) {
      if (is_lora_filename_or_header(e.path(), fname)) continue;
      const SplitShardInfo sp = parse_split_gguf_name(fname);
      const uint64_t fsz = fs::file_size(e.path(), ec);
      if (sp.is_split) {
        auto& g = split_groups[{sp.base_stem, sp.shard_total}];
        if (sp.shard_idx < 1 || sp.shard_idx > sp.shard_total || sp.shard_total < 1) {
          g.inconsistent = true;
        } else {
          auto [ins_it, inserted] = g.shard_paths.emplace(sp.shard_idx, e.path());
          (void)ins_it;
          if (!inserted) {
            g.inconsistent = true;  // Duplicate shard_idx (e.g. .gguf + .GGUF) -> reject group!
          }
        }
        g.total_bytes += ec ? 0ull : fsz;
        if (sp.shard_idx == 1 && g.shard1_path.empty()) g.shard1_path = e.path();
      } else {
        single_files.push_back(e.path());
      }
    }
  }

  std::sort(single_files.begin(), single_files.end());
  for (const auto& p : single_files) {
    const std::string fname = vx::platform::path_to_utf8(p.filename());
    const uint64_t sz = fs::file_size(p, ec);
    ScannedServeEntry e;
    e.path = p;
    e.shard_paths.push_back(p);
    e.base_name = vx::platform::path_to_utf8(p.stem());
    e.total_bytes = ec ? 0ull : sz;
    e.shard_count = 1;
    e.is_split = false;
    e.is_fitq = ends_with_ci(fname, ".fitq");
    out.push_back(std::move(e));
  }

  for (const auto& [key, g] : split_groups) {
    const auto& [stem, shard_total] = key;
    if (g.inconsistent || shard_total < 1 || g.shard1_path.empty()) continue;
    if (static_cast<int>(g.shard_paths.size()) != shard_total ||
        g.shard_paths.begin()->first != 1 || g.shard_paths.rbegin()->first != shard_total) {
      continue;
    }
    ScannedServeEntry e;
    e.path = g.shard1_path;
    e.shard_paths.reserve(static_cast<size_t>(shard_total));
    for (const auto& [idx, spath] : g.shard_paths) {
      (void)idx;
      e.shard_paths.push_back(spath);
    }
    e.base_name = stem;
    e.total_bytes = g.total_bytes;
    e.shard_count = shard_total;
    e.is_split = true;
    out.push_back(std::move(e));
  }

  return out;
}

int64_t file_mtime_unix(const fs::path& p) {
  std::error_code ec;
  const auto ft = fs::last_write_time(p, ec);
  if (ec) return 0;
  const auto sctp = std::chrono::time_point_cast<std::chrono::system_clock::duration>(
      ft - fs::file_time_type::clock::now() + std::chrono::system_clock::now());
  return std::chrono::duration_cast<std::chrono::seconds>(sctp.time_since_epoch()).count();
}

}  // namespace

std::filesystem::path default_vx_cache_dir(const std::filesystem::path& override_dir) {
  if (!override_dir.empty()) return override_dir;
  if (const char* env = std::getenv("VX_CACHE_DIR"); env && *env) {
    return vx::platform::utf8_path(env);
  }
#if defined(_WIN32)
  if (const char* la = std::getenv("LOCALAPPDATA"); la && *la) {
    return vx::platform::utf8_path(la) / CX_BRAND_NAME / "models";
  }
  if (const char* up = std::getenv("USERPROFILE"); up && *up) {
    return vx::platform::utf8_path(up) / ".cache" / CX_BRAND_SLUG / "models";
  }
  return fs::path("models");
#else
  if (const char* xdg = std::getenv("XDG_CACHE_HOME"); xdg && *xdg) {
    return vx::platform::utf8_path(xdg) / CX_BRAND_SLUG / "models";
  }
  if (const char* home = std::getenv("HOME"); home && *home) {
    return vx::platform::utf8_path(home) / ".cache" / CX_BRAND_SLUG / "models";
  }
  return fs::path("models");
#endif
}

DiscoveredServeBundle discover_serve_bundle(const std::filesystem::path& input,
                                            bool no_drafter,
                                            bool no_vision) {
  DiscoveredServeBundle out;
  std::error_code ec;
  if (input.empty() || !fs::exists(input, ec)) return out;

  if (fs::is_regular_file(input, ec)) {
    const std::string fname = vx::platform::path_to_utf8(input.filename());
    if (!ends_with_ci(fname, ".gguf") && !ends_with_ci(fname, ".fitq")) return out;
    const fs::path parent = input.has_parent_path() ? input.parent_path() : fs::path(".");
    const SplitShardInfo sp = parse_split_gguf_name(fname);
    out.is_fitq = ends_with_ci(fname, ".fitq");
    out.source_dir = vx::platform::path_to_utf8(strip_trailing_separators(parent));

    if (sp.is_split) {
      // Require exact complete `(base_stem, shard_total)` split group on disk!
      const auto dir_entries = scan_runnable_entries_in_dir(parent);
      const ScannedServeEntry* found = nullptr;
      for (const auto& e : dir_entries) {
        if (e.is_split && e.base_name == sp.base_stem && e.shard_count == sp.shard_total) {
          found = &e;
          break;
        }
      }
      if (!found) return DiscoveredServeBundle{};  // Incomplete or duplicate-shard split GGUF group rejected!
      out.model_path = found->path;
      out.shard_paths = found->shard_paths;
      out.total_bytes = found->total_bytes;
      out.shard_count = found->shard_count;
      out.display_name = found->base_name;
      out.model_id = found->base_name;
    } else {
      out.model_path = input;
      out.shard_paths = {input};
      const auto sz = fs::file_size(input, ec);
      out.total_bytes = ec ? 0ull : sz;
      out.shard_count = 1;
      out.display_name = vx::platform::path_to_utf8(input.stem());
      out.model_id = out.display_name;
    }
    out.quant_tag = infer_quant_tag(out.display_name);
    if (out.is_fitq && out.quant_tag.empty()) out.quant_tag = "FITQ";
    attach_siblings(parent, out.model_path, no_drafter, no_vision, out);
    return out;
  }

  if (!fs::is_directory(input, ec)) return out;

  auto entries = scan_runnable_entries_in_dir(input);
  if (entries.empty()) return out;

  std::sort(entries.begin(), entries.end(), [](const ScannedServeEntry& a, const ScannedServeEntry& b) {
    if (a.total_bytes != b.total_bytes) return a.total_bytes > b.total_bytes;
    return a.path < b.path;
  });
  const auto& best = entries.front();
  out.model_path = best.path;
  out.shard_paths = best.shard_paths;
  out.total_bytes = best.total_bytes;
  out.shard_count = best.shard_count;
  out.is_fitq = best.is_fitq;
  out.display_name = best.base_name;
  out.model_id = best.base_name;
  out.source_dir = vx::platform::path_to_utf8(strip_trailing_separators(best.path.parent_path()));
  out.quant_tag = infer_quant_tag(out.display_name);
  if (out.is_fitq && out.quant_tag.empty()) out.quant_tag = "FITQ";
  attach_siblings(input, out.model_path, no_drafter, no_vision, out);
  return out;
}

std::vector<DiscoveredServeBundle> scan_serve_models_dir(const std::filesystem::path& dir,
                                                         bool no_drafter,
                                                         bool no_vision) {
  std::vector<DiscoveredServeBundle> out;
  std::error_code ec;
  const fs::path root = resolve_existing_dir_canonical(dir);
  if (root.empty()) return out;

  std::set<std::string> seen_paths;
  std::set<std::string> used_ids;

  auto collect_dir = [&](const fs::path& raw_d, bool is_root_dir) {
    const fs::path d = strip_trailing_separators(raw_d);
    if (!is_root_dir && !is_safe_dir_under_canonical_root(d, root)) return;
    const auto entries = scan_runnable_entries_in_dir(d, root);
    if (entries.empty()) return;

    // Stable directory-qualified & invariant IDs (P0-2 + Codex R4-R12):
    // - Root single `.gguf` / `.fitq` -> `raw_stem` (`m`), or `raw_filename` on same-dir dup-ext (`m.gguf` + `m.fitq`).
    // - Root split GGUF -> shard-1 stem (`m-00001-of-00002`), never shifting when siblings are deleted.
    // - Subdirectory models ALWAYS get stable directory-qualified `<rel_dir>/<stem>` (or `<rel_dir>/<raw_filename>` on
    //   same-dir dup-ext) even when alone, so adding `a__repo/m.gguf` alongside `b__repo/m.gguf` NEVER shifts IDs!
    std::unordered_map<std::string, int> single_stem_counts;
    for (const auto& e : entries) {
      if (!e.is_split) {
        single_stem_counts[vx::platform::path_to_utf8(e.path.stem())]++;
      }
    }
    const std::string rel_dir = is_root_dir ? std::string() : relative_dir_label(d, root);
    for (const auto& e : entries) {
      const fs::path canon = fs::weakly_canonical(e.path, ec);
      const std::string pkey = vx::platform::path_to_utf8(ec ? e.path : canon);
      if (!seen_paths.insert(pkey).second) continue;

      DiscoveredServeBundle b{};
      b.model_path = e.path;
      b.shard_paths = e.shard_paths;
      b.total_bytes = e.total_bytes;
      b.shard_count = e.shard_count;
      b.is_fitq = e.is_fitq;
      b.display_name = e.base_name;
      b.source_dir = vx::platform::path_to_utf8(d);
      b.quant_tag = infer_quant_tag(e.base_name);
      if (b.is_fitq && b.quant_tag.empty()) b.quant_tag = "FITQ";

      const std::string raw_stem = vx::platform::path_to_utf8(e.path.stem());
      const std::string raw_filename = vx::platform::path_to_utf8(e.path.filename());
      const bool dup_ext_single = (!e.is_split && single_stem_counts[raw_stem] > 1);
      const std::string leaf_id = dup_ext_single ? raw_filename : raw_stem;
      std::string intrinsic_name = (!is_root_dir && !rel_dir.empty()) ? (rel_dir + "/" + leaf_id) : leaf_id;

      std::string id = intrinsic_name;
      if (!used_ids.insert(id).second) {
        int suffix = 2;
        id = intrinsic_name + "-" + std::to_string(suffix++);
        while (!used_ids.insert(id).second) {
          id = intrinsic_name + "-" + std::to_string(suffix++);
        }
      }
      if (!e.is_split) {
        if (is_root_dir) {
          used_ids.insert(raw_filename);
        } else if (!rel_dir.empty()) {
          used_ids.insert(rel_dir + "/" + raw_filename);
        }
        if (dup_ext_single) {
          used_ids.insert(!rel_dir.empty() ? (rel_dir + "/" + raw_stem) : raw_stem);
        }
      }
      b.model_id = id;
      attach_siblings(d, b.model_path, no_drafter, no_vision, b);
      out.push_back(std::move(b));
    }
  };

  // Level 0: direct files in `root`
  collect_dir(root, /*is_root_dir=*/true);

  // Level 1 & Level 2 subdirectories (sorted deterministically; never traverse symlinks/junctions escaping `root`)
  std::vector<fs::path> level1;
  for (const auto& e : fs::directory_iterator(root, ec)) {
    const fs::path cand = root / e.path().filename();
    if (!is_safe_dir_under_canonical_root(cand, root)) continue;
    level1.push_back(cand);
  }
  std::sort(level1.begin(), level1.end());
  for (const auto& sub : level1) {
    if (is_hf_dflash_dir(sub)) continue;
    collect_dir(sub, /*is_root_dir=*/false);
    std::vector<fs::path> level2;
    for (const auto& e2 : fs::directory_iterator(sub, ec)) {
      const fs::path cand2 = sub / e2.path().filename();
      if (!is_safe_dir_under_canonical_root(cand2, root)) continue;
      level2.push_back(cand2);
    }
    std::sort(level2.begin(), level2.end());
    for (const auto& sub2 : level2) {
      if (is_hf_dflash_dir(sub2)) continue;
      collect_dir(sub2, /*is_root_dir=*/false);
    }
  }

  return out;
}

struct ResolvedServeModelEntry {
  std::string final_id;
  std::string root_label;
  bool is_cache = false;
  fs::path root_dir;
  DiscoveredServeBundle bundle;
  int64_t modified_unix = 0;
};

// Codex R5/R6 P0-1: Single unified external-model protected ID collector shared identically by BOTH
// `build_resolved_serve_model_registry()` (final ID reservation) and `remove_cached_serve_model()`
// (deletion refusal), including subdirectory-qualified `erel/stem`, `erel/display_name`,
// `erel/raw_filename`, and their `<root_label>/...` variants!
void collect_external_protected_ids(const ResolvedServeModelEntry& entry,
                                    std::set<std::string>& out_exact,
                                    std::set<std::string>& out_ci) {
  if (entry.is_cache) return;
  auto add = [&](const std::string& s) {
    if (s.empty()) return;
    out_exact.insert(s);
    out_ci.insert(to_lower_ascii(s));
  };
  const std::string erel =
      relative_dir_label(vx::platform::utf8_path(entry.bundle.source_dir), entry.root_dir);
  auto add_scoped = [&](const std::string& base) {
    if (base.empty()) return;
    add(base);
    if (!entry.root_label.empty()) add(entry.root_label + "/" + base);
    if (!erel.empty()) {
      add(erel + "/" + base);
      if (!entry.root_label.empty()) add(entry.root_label + "/" + erel + "/" + base);
    }
  };
  add(entry.final_id);
  add(entry.bundle.model_id);
  if (!entry.root_label.empty() && !entry.bundle.model_id.empty()) {
    add(entry.root_label + "/" + entry.bundle.model_id);
  }
  add_scoped(entry.bundle.display_name);
  add_scoped(vx::platform::path_to_utf8(entry.bundle.model_path.stem()));
  add_scoped(vx::platform::path_to_utf8(entry.bundle.model_path.filename()));
}

// Shared resolved model registry used identically by `list_cached_serve_models()`,
// `remove_cached_serve_model()`, and `resolve_serve_model_catalog()` (Router Mode) so post-disambiguation
// IDs (`<root>/<id>`) and external-vs-cache ownership NEVER diverge (Codex R2/R4/R5/R6 P0-1 & P1-1).
std::vector<ResolvedServeModelEntry> build_resolved_serve_model_registry(
    const std::vector<std::filesystem::path>& extra_dirs,
    const std::filesystem::path& cache_dir_override,
    bool include_cache = true,
    bool no_drafter = false,
    bool no_vision = false) {
  const fs::path cache_root = resolve_existing_dir_canonical(default_vx_cache_dir(cache_dir_override));
  std::vector<std::pair<fs::path, bool>> roots;
  if (include_cache && !cache_root.empty()) roots.emplace_back(cache_root, true);
  for (const auto& d : extra_dirs) {
    if (d.empty()) continue;
    const fs::path er = resolve_existing_dir_canonical(d);
    if (er.empty()) continue;
    const bool is_this_cache = (!cache_root.empty() && paths_lexically_equal(er, cache_root));
    bool dup_root = false;
    for (const auto& [prev_r, _] : roots) {
      if (paths_lexically_equal(prev_r, er)) {
        dup_root = true;
        break;
      }
    }
    if (!dup_root) {
      // Codex R6 P1-1: Whenever `cache_root` is among the effective roots, ALWAYS process it FIRST
      // (before nested child roots like `cache/sub`) regardless of `include_cache` or `--models-dir` order,
      // so `seen_canon` deduplication produces identical relative IDs across `vx list` and Router Mode!
      if (is_this_cache) {
        roots.insert(roots.begin(), std::make_pair(er, true));
      } else {
        roots.emplace_back(er, false);
      }
    }
  }

  std::vector<ResolvedServeModelEntry> out;
  std::vector<std::string> out_root_labels;
  std::set<std::string> seen_canon;

  for (const auto& [root, is_cache] : roots) {
    std::string root_label = vx::platform::path_to_utf8(root.filename());
    if (root_label.empty()) root_label = "root";
    const auto bundles = scan_serve_models_dir(root, no_drafter, no_vision);
    for (const auto& b : bundles) {
      std::error_code cec;
      const fs::path canon = fs::weakly_canonical(b.model_path, cec);
      const std::string ckey = vx::platform::path_to_utf8(cec ? b.model_path : canon);
      if (!seen_canon.insert(ckey).second) continue;

      ResolvedServeModelEntry entry;
      entry.final_id = b.model_id;
      entry.root_label = root_label;
      entry.is_cache = is_cache;
      entry.root_dir = root;
      entry.bundle = b;
      entry.modified_unix = file_mtime_unix(b.model_path);
      out.push_back(std::move(entry));
      out_root_labels.push_back(root_label);
    }
  }

  // Reserve ALL external models' protected canonical IDs BEFORE assigning `final_id` to cache entries!
  std::map<std::string, int> id_counts;
  for (const auto& it : out) id_counts[it.final_id]++;

  std::set<std::string> ext_protected_exact;
  std::set<std::string> ext_protected_ci;
  for (const auto& it : out) {
    collect_external_protected_ids(it, ext_protected_exact, ext_protected_ci);
  }

  std::set<std::string> used_final_ids;
  std::set<std::string> used_final_ids_ci;
  // Pass 1: External entries keep priority for their own `<root_label>/<id>` IDs.
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i].is_cache) continue;
    std::string fid = out[i].final_id;
    if (id_counts[fid] > 1 || used_final_ids.count(fid) > 0 || used_final_ids_ci.count(to_lower_ascii(fid)) > 0) {
      std::string cand = out_root_labels[i] + "/" + fid;
      if (used_final_ids.count(cand) > 0 || used_final_ids_ci.count(to_lower_ascii(cand)) > 0) {
        int suffix = 2;
        while (used_final_ids.count(cand + "#" + std::to_string(suffix)) > 0 ||
               used_final_ids_ci.count(to_lower_ascii(cand + "#" + std::to_string(suffix))) > 0) {
          ++suffix;
        }
        cand += "#" + std::to_string(suffix);
      }
      fid = std::move(cand);
    }
    out[i].final_id = fid;
    used_final_ids.insert(fid);
    used_final_ids_ci.insert(to_lower_ascii(fid));
  }
  // Pass 2: Cache entries NEVER take any ID that collides with multi-root names, used IDs, or external protected IDs.
  for (size_t i = 0; i < out.size(); ++i) {
    if (!out[i].is_cache) continue;
    std::string fid = out[i].final_id;
    auto is_taken_for_cache = [&](const std::string& cand) {
      const std::string clow = to_lower_ascii(cand);
      return used_final_ids.count(cand) > 0 || used_final_ids_ci.count(clow) > 0 ||
             ext_protected_exact.count(cand) > 0 || ext_protected_ci.count(clow) > 0;
    };
    if (id_counts[fid] > 1 || is_taken_for_cache(fid)) {
      std::string cand = out_root_labels[i] + "/" + fid;
      if (is_taken_for_cache(cand) || id_counts.count(cand) > 0) {
        int suffix = 2;
        while (is_taken_for_cache(cand + "#" + std::to_string(suffix)) ||
               id_counts.count(cand + "#" + std::to_string(suffix)) > 0) {
          ++suffix;
        }
        cand += "#" + std::to_string(suffix);
      }
      fid = std::move(cand);
    }
    out[i].final_id = fid;
    used_final_ids.insert(fid);
    used_final_ids_ci.insert(to_lower_ascii(fid));
  }
  return out;
}

std::vector<ResolvedServeCatalogEntry> resolve_serve_model_catalog(
    const std::vector<std::filesystem::path>& extra_dirs,
    const std::filesystem::path& cache_dir_override,
    bool include_cache,
    bool no_drafter,
    bool no_vision) {
  auto registry = build_resolved_serve_model_registry(
      extra_dirs, cache_dir_override, include_cache, no_drafter, no_vision);
  std::vector<ResolvedServeCatalogEntry> out;
  out.reserve(registry.size());
  for (auto& e : registry) {
    ResolvedServeCatalogEntry item;
    item.id = e.final_id;
    item.is_cache = e.is_cache;
    item.root_dir = std::move(e.root_dir);
    item.bundle = std::move(e.bundle);
    item.bundle.model_id = item.id;
    item.modified_unix = e.modified_unix;
    out.push_back(std::move(item));
  }
  return out;
}

std::vector<CachedServeModelInfo> list_cached_serve_models(
    const std::vector<std::filesystem::path>& extra_dirs,
    const std::filesystem::path& cache_dir_override) {
  auto registry = build_resolved_serve_model_registry(extra_dirs, cache_dir_override);
  std::vector<CachedServeModelInfo> out;
  out.reserve(registry.size());
  for (auto& e : registry) {
    CachedServeModelInfo info;
    info.id = std::move(e.final_id);
    info.entry_path = e.bundle.model_path;
    info.bundle = std::move(e.bundle);
    info.modified_unix = e.modified_unix;
    out.push_back(std::move(info));
  }
  std::sort(out.begin(), out.end(), [](const CachedServeModelInfo& a, const CachedServeModelInfo& b) {
    if (a.modified_unix != b.modified_unix) return a.modified_unix > b.modified_unix;
    return a.id < b.id;
  });
  return out;
}

bool remove_cached_serve_model(std::string_view query,
                               std::string& removed_id_out,
                               std::string& err_out,
                               const std::filesystem::path& cache_dir_override,
                               const std::vector<std::filesystem::path>& extra_dirs) {
  removed_id_out.clear();
  err_out.clear();

  const fs::path raw_root = default_vx_cache_dir(cache_dir_override);
  std::error_code ec;
  if (!fs::is_directory(raw_root, ec)) {
    err_out = "cache directory does not exist: " + vx::platform::path_to_utf8(raw_root);
    return false;
  }
  const fs::path root = resolve_existing_dir_canonical(raw_root, &err_out);
  if (root.empty()) {
    if (err_out.empty()) err_out = "cache directory does not exist";
    return false;
  }

  std::string q = trim_ws(query);
  if (q.empty()) {
    err_out = "model name is required";
    return false;
  }

  bool is_hf_prefix = false;
  if (q.starts_with("hf://")) {
    q = q.substr(5);
    is_hf_prefix = true;
  } else if (q.starts_with("hf:")) {
    q = q.substr(3);
    is_hf_prefix = true;
  }

  std::string q_slug = q;
  if (const size_t sl = q_slug.find('/'); sl != std::string::npos) {
    q_slug.replace(sl, 1, "__");
  }
  const std::string q_low = to_lower_ascii(q);
  const std::string q_slug_low = to_lower_ascii(q_slug);

  std::vector<fs::path> repo_exact_matches;
  std::vector<fs::path> repo_ci_matches;
  if (is_hf_prefix || q.find('/') != std::string::npos || q.find("__") != std::string::npos) {
    for (const auto& ent : fs::directory_iterator(root, ec)) {
      if (!ent.is_directory(ec)) continue;
      const std::string dn_exact = vx::platform::path_to_utf8(ent.path().filename());
      const std::string dn_low = to_lower_ascii(dn_exact);
      if (dn_exact == q || dn_exact == q_slug) repo_exact_matches.push_back(ent.path());
      if (dn_low == q_low || dn_low == q_slug_low) repo_ci_matches.push_back(ent.path());
    }
  }
  auto resolve_unique_repo_dir = [&](std::string& rerr) -> fs::path {
    if (repo_exact_matches.size() == 1) return repo_exact_matches[0];
    if (repo_exact_matches.size() > 1) {
      rerr = "ambiguous repository specifier '" + std::string(query) + "' matches multiple directories";
      return {};
    }
    if (repo_ci_matches.size() == 1) return repo_ci_matches[0];
    if (repo_ci_matches.size() > 1) {
      rerr = "ambiguous repository specifier '" + std::string(query) + "' matches " +
             std::to_string(repo_ci_matches.size()) + " directories with different casing; specify exact case";
      return {};
    }
    return {};
  };

  if (is_hf_prefix) {
    const fs::path rd = resolve_unique_repo_dir(err_out);
    if (!err_out.empty()) return false;
    if (rd.empty()) {
      err_out = "no cached repository matched '" + std::string(query) + "'";
      return false;
    }
    if (!safe_remove_dir_tree_under_root(rd, root, err_out)) {
      return false;
    }
    removed_id_out = vx::platform::path_to_utf8(rd.filename());
    return true;
  }

  // Codex R2 P0-1: Share the EXACT same resolved model registry (`final_id`, `is_cache`, `bundle`)
  // as `list_cached_serve_models()` so post-disambiguation IDs (e.g. `cache/m`, `org/m`) resolve
  // identically and external listed IDs NEVER fall through to cache alias deletion!
  const auto registry = build_resolved_serve_model_registry(extra_dirs, cache_dir_override);

  std::vector<const ResolvedServeModelEntry*> cache_entries;
  std::vector<const ResolvedServeModelEntry*> external_entries;
  std::set<std::string> external_display_ids_exact;
  std::set<std::string> external_display_ids_ci;
  std::set<std::string> external_alias_ids_exact;
  std::set<std::string> external_alias_ids_ci;
  std::set<std::string> all_display_ids_exact;
  std::set<std::string> all_display_ids_ci;
  std::unordered_map<std::string, int> single_filename_counts_exact;
  std::unordered_map<std::string, int> single_filename_counts_ci;
  std::map<std::pair<std::string, std::string>, int> dir_stem_counts;

  for (const auto& entry : registry) {
    all_display_ids_exact.insert(entry.final_id);
    all_display_ids_ci.insert(to_lower_ascii(entry.final_id));
    all_display_ids_exact.insert(entry.bundle.model_id);
    all_display_ids_ci.insert(to_lower_ascii(entry.bundle.model_id));
    if (entry.is_cache) {
      cache_entries.push_back(&entry);
      if (entry.bundle.shard_count == 1) {
        const std::string fn = vx::platform::path_to_utf8(entry.bundle.model_path.filename());
        single_filename_counts_exact[fn]++;
        single_filename_counts_ci[to_lower_ascii(fn)]++;
      }
      dir_stem_counts[{entry.bundle.source_dir, entry.bundle.display_name}]++;
    } else {
      external_entries.push_back(&entry);
      // Codex R5 P0-1: Reuse the exact same external protected ID set as `build_resolved_serve_model_registry()`
      // (including `<root_label>/<raw_filename>`, `<root_label>/<stem>`, `<root_label>/<model_id>`, etc.)!
      std::set<std::string> ext_ex;
      std::set<std::string> ext_ci;
      collect_external_protected_ids(entry, ext_ex, ext_ci);
      for (const auto& s : ext_ex) {
        external_display_ids_exact.insert(s);
        external_alias_ids_exact.insert(s);
        all_display_ids_exact.insert(s);
      }
      for (const auto& s : ext_ci) {
        external_display_ids_ci.insert(s);
        external_alias_ids_ci.insert(s);
        all_display_ids_ci.insert(s);
      }
    }
  }

  std::vector<const ResolvedServeModelEntry*> final_ext_exact;
  std::vector<const ResolvedServeModelEntry*> final_ext_ci;
  std::vector<const ResolvedServeModelEntry*> display_exact_matches;
  std::vector<const ResolvedServeModelEntry*> alias_exact_matches;
  std::vector<const ResolvedServeModelEntry*> combined_ci_matches;
  bool has_repo_conflict_model = false;

  for (const auto* ep : external_entries) {
    if (ep->final_id == q) final_ext_exact.push_back(ep);
    if (to_lower_ascii(ep->final_id) == q_low) final_ext_ci.push_back(ep);
  }
  if (!final_ext_exact.empty()) {
    err_out = "model ID '" + std::string(query) +
              "' refers to an external model outside the user cache (" +
              vx::platform::path_to_utf8(final_ext_exact[0]->bundle.model_path) +
              "); delete the external file directly instead of `vx rm`";
    return false;
  }

  for (const auto* cp : cache_entries) {
    const auto& b = cp->bundle;
    const fs::path sd = vx::platform::utf8_path(b.source_dir);
    const std::string rel_dir = relative_dir_label(sd, root);
    const bool in_subdir = !rel_dir.empty();
    const std::string shard1_stem = vx::platform::path_to_utf8(b.model_path.stem());
    const std::string raw_filename = vx::platform::path_to_utf8(b.model_path.filename());
    const bool stem_unique_in_dir = (dir_stem_counts[{b.source_dir, b.display_name}] == 1);

    if (cp->final_id == q) display_exact_matches.push_back(cp);

    std::set<std::string> exact_aliases;
    std::set<std::string> exact_only_aliases;
    std::set<std::string> ci_aliases;
    auto add_alias = [&](const std::string& a, bool allow_exact, bool allow_ci) {
      if (a.empty() || a == cp->final_id) return;
      if (allow_exact && all_display_ids_exact.count(a) == 0) exact_aliases.insert(a);
      const std::string al = to_lower_ascii(a);
      if (allow_ci && all_display_ids_ci.count(al) == 0) ci_aliases.insert(al);
    };
    auto add_exact_only_alias = [&](const std::string& a) {
      if (a.empty() || a == cp->final_id) return;
      if (all_display_ids_exact.count(a) == 0) exact_only_aliases.insert(a);
    };

    if (in_subdir) {
      add_alias(rel_dir + "/" + shard1_stem, true, true);
      add_alias(rel_dir + "/" + b.display_name, true, true);
      (void)stem_unique_in_dir;
      add_alias(shard1_stem, true, true);
      if (b.shard_count > 1) {
        add_alias(b.display_name,
                  single_filename_counts_exact.count(b.display_name) == 0,
                  single_filename_counts_ci.count(to_lower_ascii(b.display_name)) == 0);
      }
      if (b.shard_count == 1) {
        add_exact_only_alias(rel_dir + "/" + raw_filename);
        add_exact_only_alias(raw_filename);
      }
    } else if (b.shard_count == 1) {
      add_exact_only_alias(raw_filename);
      if (b.display_name != cp->final_id) {
        add_alias(b.display_name, true, true);
      }
      if (shard1_stem != cp->final_id && shard1_stem != b.display_name) {
        add_alias(shard1_stem, true, true);
      }
    } else {
      add_alias(b.display_name,
                single_filename_counts_exact.count(b.display_name) == 0,
                single_filename_counts_ci.count(to_lower_ascii(b.display_name)) == 0);
    }

    if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0) {
      alias_exact_matches.push_back(cp);
    }

    bool hit_ci = (to_lower_ascii(cp->final_id) == q_low) || (ci_aliases.count(q_low) > 0);
    if (!hit_ci) {
      for (const auto& ea : exact_aliases) {
        if (to_lower_ascii(ea) == q_low) {
          hit_ci = true;
          break;
        }
      }
    }
    if (hit_ci) combined_ci_matches.push_back(cp);

    // Unified root/subdir repo-conflict protection so bare `org__demo` or `org/m` NEVER wipes a repo directory
    // when ANY colliding model exists!
    if (!has_repo_conflict_model) {
      if (exact_aliases.count(q) > 0 || exact_only_aliases.count(q) > 0 || ci_aliases.count(q_low) > 0) {
        has_repo_conflict_model = true;
      } else {
        std::set<std::string> conflict_ids;
        conflict_ids.insert(cp->final_id);
        conflict_ids.insert(b.model_id);
        conflict_ids.insert(b.display_name);
        if (b.shard_count == 1) conflict_ids.insert(raw_filename);
        if (!rel_dir.empty()) {
          conflict_ids.insert(rel_dir + "/" + shard1_stem);
          conflict_ids.insert(rel_dir + "/" + b.display_name);
          if (b.shard_count == 1) conflict_ids.insert(rel_dir + "/" + raw_filename);
        }
        for (const auto& cid : conflict_ids) {
          if (cid == q || to_lower_ascii(cid) == q_low) {
            has_repo_conflict_model = true;
            break;
          }
        }
      }
    }
  }

  const bool has_repo_candidate = (!repo_exact_matches.empty() || !repo_ci_matches.empty());
  if (has_repo_candidate && has_repo_conflict_model) {
    err_out = "'" + std::string(query) +
              "' matches both a cached repository directory and a model ID; "
              "use explicit 'hf:org/repo' to delete the entire repository";
    return false;
  }

  const ResolvedServeModelEntry* target_entry = nullptr;
  if (display_exact_matches.size() == 1) {
    target_entry = display_exact_matches[0];
  } else if (display_exact_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(display_exact_matches.size()) +
              " cached models; use the exact listed ID or 'hf:org/repo'";
    return false;
  } else if (!final_ext_ci.empty() || external_display_ids_exact.count(q) > 0 ||
             external_display_ids_ci.count(q_low) > 0 ||
             external_alias_ids_exact.count(q) > 0 || external_alias_ids_ci.count(q_low) > 0) {
    err_out = "model ID '" + std::string(query) +
              "' matches a model outside the user cache (e.g. ./models or --models-dir) rather than an exact cached ID; "
              "use the exact listed cache ID (from `vx list`) or delete the external file directly";
    return false;
  } else if (alias_exact_matches.size() == 1) {
    const ResolvedServeModelEntry* cand = alias_exact_matches[0];
    if (q.find('/') == std::string::npos) {
      size_t bare_conflicts = 0;
      for (const auto* other : cache_entries) {
        if (other == cand) continue;
        const std::string o_stem = vx::platform::path_to_utf8(other->bundle.model_path.stem());
        const std::string o_fn = vx::platform::path_to_utf8(other->bundle.model_path.filename());
        if (other->bundle.display_name == q || o_stem == q || (other->bundle.shard_count == 1 && o_fn == q)) {
          ++bare_conflicts;
        }
      }
      if (bare_conflicts > 0) {
        err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                  std::to_string(bare_conflicts + 1) +
                  " cached models; use the exact listed ID or 'hf:org/repo'";
        return false;
      }
    }
    target_entry = cand;
  } else if (alias_exact_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(alias_exact_matches.size()) +
              " cached models; use the exact listed ID or 'hf:org/repo'";
    return false;
  } else if (combined_ci_matches.size() == 1) {
    const ResolvedServeModelEntry* cand = combined_ci_matches[0];
    size_t ci_conflicts = 0;
    for (const auto* other : cache_entries) {
      if (other == cand) continue;
      const fs::path osd = vx::platform::utf8_path(other->bundle.source_dir);
      const std::string odir = relative_dir_label(osd, root);
      const std::string ostem = vx::platform::path_to_utf8(other->bundle.model_path.stem());
      const std::string ofn = vx::platform::path_to_utf8(other->bundle.model_path.filename());
      bool collides = (to_lower_ascii(other->final_id) == q_low) ||
                      (to_lower_ascii(other->bundle.display_name) == q_low) ||
                      (to_lower_ascii(ostem) == q_low) ||
                      (to_lower_ascii(ofn) == q_low);
      if (!collides && !odir.empty()) {
        collides = (to_lower_ascii(odir + "/" + other->bundle.display_name) == q_low) ||
                   (to_lower_ascii(odir + "/" + ostem) == q_low) ||
                   (to_lower_ascii(odir + "/" + ofn) == q_low);
      }
      if (collides) ++ci_conflicts;
    }
    if (ci_conflicts > 0) {
      err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
                std::to_string(ci_conflicts + 1) +
                " cached models with different casing; specify exact case or 'hf:org/repo'";
      return false;
    }
    target_entry = cand;
  } else if (combined_ci_matches.size() > 1) {
    err_out = "ambiguous model ID '" + std::string(query) + "' matches " +
              std::to_string(combined_ci_matches.size()) +
              " cached models with different casing; specify exact case or 'hf:org/repo'";
    return false;
  }

  const DiscoveredServeBundle* target = target_entry ? &target_entry->bundle : nullptr;
  const std::string target_removed_id = target_entry ? target_entry->final_id : std::string{};

  if (target != nullptr) {
    const fs::path sd = strip_trailing_separators(vx::platform::utf8_path(target->source_dir));
    if (!is_safe_dir_under_canonical_root(sd, root) ||
        !is_safe_delete_target_under_canonical_root(target->model_path, root, /*target_is_dir=*/false)) {
      err_out = "refusing to delete path outside cache directory";
      return false;
    }
    const std::string main_fn = vx::platform::path_to_utf8(target->model_path.filename());
    const SplitShardInfo target_si = parse_split_gguf_name(main_fn);
    bool removed_all = false;
    auto remove_sidecars = [&root](const fs::path& p) {
      std::error_code rec;
      for (const char* ext : {".vx_rev", ".bxd_rev"}) {
        fs::path sp = p;
        sp += ext;
        if (is_safe_delete_target_under_canonical_root(sp, root, /*target_is_dir=*/false)) {
          (void)fs::remove(sp, rec);
        }
      }
    };
    if (target_si.is_split) {
      // P0-3 + P1-16: Verify strictly 1-per-index shards in `sd`, stage ALL shards first (rolling back on any
      // lock/rename error), and require EVERY shard to unlink cleanly (NEVER succeed on partial shard delete!).
      if (static_cast<int>(target->shard_paths.size()) != target_si.shard_total) {
        err_out = "refusing to delete split group with incomplete or inconsistent shard list";
        return false;
      }
      std::set<int> live_indices;
      for (const auto& ent : fs::directory_iterator(sd, ec)) {
        if (ec) break;
        const fs::file_status est = fs::symlink_status(ent.path(), ec);
        if (ec || fs::is_symlink(est) || !fs::is_regular_file(est)) continue;
        const SplitShardInfo si = parse_split_gguf_name(vx::platform::path_to_utf8(ent.path().filename()));
        if (si.is_split && si.base_stem == target_si.base_stem && si.shard_total == target_si.shard_total) {
          if (si.shard_idx < 1 || si.shard_idx > si.shard_total || !live_indices.insert(si.shard_idx).second) {
            err_out = "refusing to delete split group with duplicate or invalid shard indices";
            return false;
          }
        }
      }
      if (static_cast<int>(live_indices.size()) != target_si.shard_total) {
        err_out = "refusing to delete split group with inconsistent shards on disk";
        return false;
      }
      for (const auto& sp : target->shard_paths) {
        if (!is_safe_delete_target_under_canonical_root(sp, root, /*target_is_dir=*/false)) {
          err_out = "refusing to delete path outside cache directory";
          return false;
        }
      }
      // Phase 1: Stage all shards via atomic same-directory rename so locked files (e.g. Win32) abort cleanly
      // and previously staged shards are rolled back intact!
      const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
      std::vector<std::pair<fs::path, fs::path>> staged;
      staged.reserve(target->shard_paths.size());
      for (size_t i = 0; i < target->shard_paths.size(); ++i) {
        const fs::path& orig = target->shard_paths[i];
        fs::path tmp = orig;
        tmp += ".vx_rm_stage_" + std::to_string(stamp) + "_" + std::to_string(i);
        std::error_code rec;
        fs::rename(orig, tmp, rec);
        if (rec) {
          for (auto it = staged.rbegin(); it != staged.rend(); ++it) {
            std::error_code rbec;
            fs::rename(it->second, it->first, rbec);
          }
          err_out = "failed to remove split shard '" + vx::platform::path_to_utf8(orig) +
                    "' (" + rec.message() + "); restored all shards";
          return false;
        }
        staged.emplace_back(orig, std::move(tmp));
      }
      // Phase 2: Unlink every staged shard; fail loudly if ANY unlink fails!
      std::vector<std::string> failed_unlinks;
      for (const auto& [orig, tmp] : staged) {
        std::error_code rec;
        if (!fs::remove(tmp, rec) || rec) {
          failed_unlinks.push_back(vx::platform::path_to_utf8(orig) +
                                   (rec ? (" (" + rec.message() + ")") : ""));
        } else {
          remove_sidecars(orig);
        }
      }
      if (!failed_unlinks.empty()) {
        err_out = "partial deletion failure for '" + target->model_id + "': could not remove " + failed_unlinks.front();
        return false;
      }
      removed_all = true;
    } else {
      std::error_code rec;
      if (!fs::remove(target->model_path, rec) || rec) {
        err_out = "failed removing '" + vx::platform::path_to_utf8(target->model_path) +
                  "'" + (rec ? (": " + rec.message()) : "");
        return false;
      }
      remove_sidecars(target->model_path);
      removed_all = true;
    }
    if (removed_all) {
      fs::path prune = sd;
      while (!paths_lexically_equal(prune, root) &&
             is_safe_delete_target_under_canonical_root(prune, root, /*target_is_dir=*/true)) {
        std::error_code eec;
        if (!fs::is_empty(prune, eec) || eec) break;
        if (!fs::remove(prune, eec) || eec) break;
        if (!prune.has_parent_path() || prune.parent_path() == prune) break;
        prune = strip_trailing_separators(prune.parent_path());
      }
      removed_id_out = target_removed_id.empty() ? target->model_id : target_removed_id;
      return true;
    }
    err_out = "failed removing files for '" + target->model_id + "'";
    return false;
  }

  if (has_repo_candidate) {
    // P0-1: Restrict whole-repository directory removal strictly to explicit `hf:org/repo` specifiers!
    err_out = "'" + std::string(query) +
              "' matches a cached repository directory; use explicit 'hf:org/repo' to delete an entire repository";
    return false;
  }
  for (const auto& ent : fs::directory_iterator(root, ec)) {
    if (!ent.is_directory(ec)) continue;
    const std::string dn_exact = vx::platform::path_to_utf8(ent.path().filename());
    if (dn_exact == q || to_lower_ascii(dn_exact) == q_low) {
      err_out = "'" + std::string(query) +
                "' matches a cached repository directory; use explicit 'hf:" + dn_exact +
                "' to delete an entire repository";
      return false;
    }
  }

  err_out = "no cached model matched '" + std::string(query) + "'";
  return false;
}

bool load_serve_config_file(const std::filesystem::path& path,
                            std::map<std::string, std::string>& out_kv,
                            std::string& err_out) {
  out_kv.clear();
  err_out.clear();
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    err_out = "cannot open config file '" + vx::platform::path_to_utf8(path) + "'";
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  const std::string raw = ss.str();

  const std::string ext = to_lower_ascii(vx::platform::path_to_utf8(path.extension()));
  const std::string trimmed = trim_ws(raw);
  const bool is_json = (ext == ".json") || (!trimmed.empty() && trimmed.front() == '{');

  if (is_json) {
    try {
      const auto root = nlohmann::ordered_json::parse(raw);
      if (!root.is_object()) {
        err_out = "JSON config root must be an object";
        return false;
      }
      auto ingest_obj = [&](const nlohmann::ordered_json& obj, auto&& self) -> void {
        for (const auto& [k, v] : obj.items()) {
          if (v.is_object()) {
            self(v, self);
            continue;
          }
          const std::string nk = normalize_key(k);
          if (v.is_string()) {
            out_kv[nk] = v.get<std::string>();
          } else if (v.is_boolean()) {
            out_kv[nk] = v.get<bool>() ? "true" : "false";
          } else if (v.is_number_integer()) {
            out_kv[nk] = std::to_string(v.get<int64_t>());
          } else if (v.is_number_float()) {
            std::ostringstream os;
            os << v.get<double>();
            out_kv[nk] = os.str();
          } else if (v.is_array()) {
            // P1-13: `models-dir` uses newline-delimited internal representation matching repeated `--models-dir`.
            const char sep = (nk == "models-dir") ? '\n' : ',';
            std::string joined;
            for (const auto& elem : v) {
              std::string item;
              if (elem.is_string()) item = elem.get<std::string>();
              else if (elem.is_number_integer()) item = std::to_string(elem.get<int64_t>());
              else if (elem.is_number_float()) {
                std::ostringstream os;
                os << elem.get<double>();
                item = os.str();
              } else if (elem.is_boolean()) {
                item = elem.get<bool>() ? "true" : "false";
              }
              if (!item.empty()) {
                if (!joined.empty()) joined.push_back(sep);
                joined += item;
              }
            }
            out_kv[nk] = std::move(joined);
          }
        }
      };
      ingest_obj(root, ingest_obj);
      return true;
    } catch (const std::exception& e) {
      err_out = std::string("invalid JSON config: ") + e.what();
      return false;
    }
  }

  auto strip_toml_line = [](std::string s) -> std::string {
    if (!s.empty() && s.back() == '\r') s.pop_back();
    bool in_sq = false, in_dq = false, esc = false;
    size_t comment_pos = std::string::npos;
    for (size_t i = 0; i < s.size(); ++i) {
      const char c = s[i];
      if (esc) { esc = false; continue; }
      if (in_dq && c == '\\') { esc = true; continue; }
      if (!in_sq && c == '"') { in_dq = !in_dq; continue; }
      if (!in_dq && c == '\'') { in_sq = !in_sq; continue; }
      if (!in_sq && !in_dq && c == '#') { comment_pos = i; break; }
    }
    if (comment_pos != std::string::npos) s.resize(comment_pos);
    return trim_ws(s);
  };
  auto array_bracket_balance = [](std::string_view s) -> int {
    int bal = 0;
    bool in_sq = false, in_dq = false, esc = false;
    for (char c : s) {
      if (esc) { esc = false; continue; }
      if (in_dq && c == '\\') { esc = true; continue; }
      if (!in_sq && c == '"') { in_dq = !in_dq; continue; }
      if (!in_dq && c == '\'') { in_sq = !in_sq; continue; }
      if (!in_sq && !in_dq) {
        if (c == '[') ++bal;
        else if (c == ']') --bal;
      }
    }
    return bal;
  };

  std::istringstream lines(raw);
  std::string line;
  int line_no = 0;
  while (std::getline(lines, line)) {
    ++line_no;
    const std::string t = strip_toml_line(std::move(line));
    if (t.empty()) continue;
    if (t.front() == '[' && t.back() == ']') continue;
    const size_t eq = t.find('=');
    if (eq == std::string::npos) {
      err_out = "TOML syntax error at line " + std::to_string(line_no) + ": missing '='";
      return false;
    }
    const int start_line = line_no;
    const std::string key = normalize_key(trim_ws(std::string_view(t).substr(0, eq)));
    std::string val = trim_ws(std::string_view(t).substr(eq + 1));
    if (key.empty()) {
      err_out = "TOML syntax error at line " + std::to_string(line_no) + ": empty key";
      return false;
    }
    // Codex R2 P1-6: Accumulate multi-line TOML arrays (`key = [\n "a",\n "b",\n]`) stripping `#` comments outside quotes.
    if (!val.empty() && val.front() == '[') {
      while (array_bracket_balance(val) > 0) {
        std::string cont;
        if (!std::getline(lines, cont)) {
          err_out = "TOML syntax error at line " + std::to_string(start_line) + ": unterminated array";
          return false;
        }
        ++line_no;
        const std::string ct = strip_toml_line(std::move(cont));
        if (!ct.empty()) {
          val.push_back(' ');
          val += ct;
        }
      }
      val = trim_ws(val);
    }
    auto unquote = [](std::string_view sv) -> std::string {
      std::string s = trim_ws(sv);
      if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        std::string res;
        res.reserve(s.size() - 2);
        for (size_t i = 1; i + 1 < s.size(); ++i) {
          if (s[i] == '\\' && i + 2 < s.size()) {
            const char nx = s[++i];
            if (nx == 'n') res.push_back('\n');
            else if (nx == 't') res.push_back('\t');
            else if (nx == 'r') res.push_back('\r');
            else res.push_back(nx);
          } else {
            res.push_back(s[i]);
          }
        }
        return res;
      }
      if (s.size() >= 2 && s.front() == '\'' && s.back() == '\'') {
        return s.substr(1, s.size() - 2);
      }
      return s;
    };
    if (val.size() >= 2 && val.front() == '[' && val.back() == ']') {
      // P1-13: Quote-aware array splitting + newline delimiter for `models-dir` (matches repeated `--models-dir`).
      const char sep = (key == "models-dir") ? '\n' : ',';
      std::string inner = val.substr(1, val.size() - 2);
      std::string joined;
      bool a_sq = false, a_dq = false, a_esc = false;
      size_t start = 0;
      auto flush_tok = [&](size_t end) {
        std::string uq = unquote(std::string_view(inner).substr(start, end - start));
        if (!uq.empty()) {
          if (!joined.empty()) joined.push_back(sep);
          joined += uq;
        }
      };
      for (size_t i = 0; i < inner.size(); ++i) {
        const char ch = inner[i];
        if (a_esc) { a_esc = false; continue; }
        if (a_dq && ch == '\\') { a_esc = true; continue; }
        if (!a_sq && ch == '"') { a_dq = !a_dq; continue; }
        if (!a_dq && ch == '\'') { a_sq = !a_sq; continue; }
        if (!a_sq && !a_dq && ch == ',') {
          flush_tok(i);
          start = i + 1;
        }
      }
      flush_tok(inner.size());
      out_kv[key] = std::move(joined);
    } else {
      out_kv[key] = unquote(val);
    }
  }
  return true;
}

size_t levenshtein_distance(std::string_view a, std::string_view b) {
  const size_t n = a.size();
  const size_t m = b.size();
  if (n == 0) return m;
  if (m == 0) return n;
  // Optimal String Alignment (Damerau-Levenshtein) so adjacent transpositions like `--prot` -> `--port` cost 1.
  std::vector<size_t> prev2(m + 1, 0), prev(m + 1, 0), cur(m + 1, 0);
  for (size_t j = 0; j <= m; ++j) prev[j] = j;
  for (size_t i = 1; i <= n; ++i) {
    cur[0] = i;
    for (size_t j = 1; j <= m; ++j) {
      const size_t cost = (a[i - 1] == b[j - 1]) ? 0u : 1u;
      size_t best = std::min({prev[j] + 1u, cur[j - 1] + 1u, prev[j - 1] + cost});
      if (i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1]) {
        best = std::min(best, prev2[j - 2] + 1u);
      }
      cur[j] = best;
    }
    prev2.swap(prev);
    prev.swap(cur);
  }
  return prev[m];
}

std::string suggest_closest_option(std::string_view unknown,
                                   const std::vector<std::string>& known,
                                   size_t max_dist) {
  std::string best;
  size_t best_d = max_dist + 1u;
  const std::string unk_lo = to_lower_ascii(unknown);
  for (const auto& cand : known) {
    const size_t d = levenshtein_distance(unk_lo, to_lower_ascii(cand));
    if (d < best_d) {
      best_d = d;
      best = cand;
    }
  }
  return (best_d <= max_dist) ? best : std::string();
}

std::string format_serve_bytes(uint64_t bytes) {
  char buf[64];
  constexpr double kKiB = 1024.0;
  constexpr double kMiB = kKiB * 1024.0;
  constexpr double kGiB = kMiB * 1024.0;
  if (bytes >= static_cast<uint64_t>(kGiB)) {
    std::snprintf(buf, sizeof(buf), "%.2f GB", static_cast<double>(bytes) / kGiB);
  } else if (bytes >= static_cast<uint64_t>(kMiB)) {
    std::snprintf(buf, sizeof(buf), "%.1f MB", static_cast<double>(bytes) / kMiB);
  } else if (bytes >= static_cast<uint64_t>(kKiB)) {
    std::snprintf(buf, sizeof(buf), "%.1f KB", static_cast<double>(bytes) / kKiB);
  } else {
    std::snprintf(buf, sizeof(buf), "%llu B", static_cast<unsigned long long>(bytes));
  }
  return buf;
}

bool has_inconsistent_split_shards(const std::vector<std::string>& filenames) {
  std::map<std::pair<std::string, int>, std::set<int>> seen;
  for (const auto& fname : filenames) {
    const SplitShardInfo sp = parse_split_gguf_name(fname);
    if (!sp.is_split) continue;
    if (sp.shard_idx < 1 || sp.shard_idx > sp.shard_total || sp.shard_total < 1) return true;
    if (!seen[{sp.base_stem, sp.shard_total}].insert(sp.shard_idx).second) return true;
  }
  return false;
}

bool same_physical_model_path(const std::filesystem::path& a, const std::filesystem::path& b) {
  if (a.empty() || b.empty()) return false;
  std::error_code eq_ec;
  if (fs::equivalent(a, b, eq_ec) && !eq_ec) return true;
  std::error_code e1, e2;
  const fs::path ca = fs::weakly_canonical(a, e1);
  const fs::path cb = fs::weakly_canonical(b, e2);
  const std::string sa = vx::platform::path_to_utf8(e1 ? a : ca);
  const std::string sb = vx::platform::path_to_utf8(e2 ? b : cb);
#ifdef _WIN32
  return to_lower_ascii(sa) == to_lower_ascii(sb);
#else
  return sa == sb;
#endif
}

bool check_serve_model_id_collision(
    const std::string& resolved_id,
    const ServeModelIdentity& candidate,
    const std::map<std::string, std::filesystem::path>& catalog_paths,
    const std::map<std::string, ServeModelIdentity>& alias_identities,
    std::string& collision_err_out) {
  if (resolved_id.empty()) return false;
  auto same_ident = [](const ServeModelIdentity& lhs, const ServeModelIdentity& rhs) -> bool {
    if (!lhs.phys_path.empty() || !rhs.phys_path.empty()) {
      return same_physical_model_path(lhs.phys_path, rhs.phys_path);
    }
    if (!lhs.tok_dir.empty() || !rhs.tok_dir.empty()) {
      return same_physical_model_path(lhs.tok_dir, rhs.tok_dir);
    }
    return true;
  };
  auto strip_latest = [](std::string_view sv) -> std::string {
    if (sv.size() > 7 && sv.compare(sv.size() - 7, 7, ":latest") == 0) {
      return std::string(sv.substr(0, sv.size() - 7));
    }
    return std::string(sv);
  };

  bool is_exact_existing_catalog = false;
  if (auto cit = catalog_paths.find(resolved_id); cit != catalog_paths.end()) {
    if (!same_physical_model_path(candidate.phys_path, cit->second)) {
      collision_err_out = "model ID '" + resolved_id + "' (" +
                          (candidate.phys_path.empty() ? std::string("<mock>")
                                                       : vx::platform::path_to_utf8(candidate.phys_path)) +
                          ") collides with --models-dir catalog entry (" +
                          vx::platform::path_to_utf8(cit->second) +
                          "); pass a distinct --alias <id> or model_id";
      return true;
    }
    is_exact_existing_catalog = true;
  }
  if (auto ait = alias_identities.find(resolved_id); ait != alias_identities.end()) {
    if (!same_ident(candidate, ait->second)) {
      collision_err_out = "model ID '" + resolved_id + "' (" +
                          (candidate.phys_path.empty() ? std::string("<mock>")
                                                       : vx::platform::path_to_utf8(candidate.phys_path)) +
                          ") collides with reserved model alias '" + resolved_id + "' (" +
                          (ait->second.phys_path.empty() ? std::string("<mock>")
                                                         : vx::platform::path_to_utf8(ait->second.phys_path)) +
                          "); pass a distinct --alias <id> or model_id";
      return true;
    }
  }
  // Codex R6 P1-3: Loading an EXISTING exact catalog model by its own registered catalog ID is always
  // permitted (even when both `primary` and `primary:latest` exist as distinct catalog files), whereas
  // creating a NEW dynamic alias that collides under Ollama `:latest` normalization is rejected!
  if (!is_exact_existing_catalog) {
    const std::string norm_id = strip_latest(resolved_id);
    for (const auto& [cid, cp] : catalog_paths) {
      (void)cp;
      if (cid != resolved_id && strip_latest(cid) == norm_id) {
        collision_err_out = "model ID '" + resolved_id + "' conflicts with existing catalog entry '" + cid +
                            "' under Ollama ':latest' tag normalization; pass a distinct --alias <id> or model_id";
        return true;
      }
    }
    for (const auto& [aid, ai] : alias_identities) {
      (void)ai;
      if (aid != resolved_id && strip_latest(aid) == norm_id) {
        collision_err_out = "model ID '" + resolved_id + "' conflicts with existing model alias '" + aid +
                            "' under Ollama ':latest' tag normalization; pass a distinct --alias <id> or model_id";
        return true;
      }
    }
  }
  return false;
}

}  // namespace vx::serve
