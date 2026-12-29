// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc/spdb.h"

#include "dxbc/container.h"
#include "dxbc/tokens.h"

#include <algorithm>
#include <cctype>
#include <string_view>
#include <unordered_map>

namespace dxbc2hlsl::dxbc {

namespace {

bool IsPrintablePathChar(unsigned char c) {
  return c >= 0x20 && c <= 0x7E;
}

std::string TrimWhitespace(std::string_view sv) {
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
    sv.remove_suffix(1);
  }
  return std::string(sv);
}

bool LooksLikeSourcePath(std::string_view s) {
  if (s.size() < 4 || s.size() > 512) return false;
  for (unsigned char c : s) {
    if (!IsPrintablePathChar(c)) return false;
  }
  auto has_ext = [&](std::string_view ext) {
    if (s.size() < ext.size()) return false;
    std::string_view tail = s.substr(s.size() - ext.size());
    for (size_t i = 0; i < ext.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(tail[i])) != std::tolower(static_cast<unsigned char>(ext[i]))) {
        return false;
      }
    }
    return true;
  };
  return has_ext(".hlsl") || has_ext(".hlsli") || has_ext(".fx") || has_ext(".fxh") || has_ext(".shdr") || has_ext(".usf") || has_ext(".ush") || has_ext(".cginc") || has_ext(".shader");
}

bool ParseSdbg(std::span<const uint8_t> chunk, DebugInfo& out,
               bool parse_inst_scopes) {
  // SDBG header is 21 uint32s (84 bytes):
  //   w[0]  = headerSize (offset to data section, typically 84)
  //   w[1]  = compiler version string offset relative to asciiBase
  //   w[2]  = entry point name offset relative to asciiBase
  //   w[3]  = target profile string offset relative to asciiBase
  //   w[7]  = instruction count, w[8]  = instructions offset relative to headerSize
  //   w[15] = scope count,       w[16] = scopes offset relative to headerSize
  //   w[19] = int32 table offset relative to headerSize
  //   w[20] = asciiDataOffset relative to headerSize
  if (chunk.size() < 84) return false;
  const uint32_t header_size = ReadU32(chunk, 0);
  if (header_size < 84 || header_size >= chunk.size()) return false;

  const uint32_t ascii_rel = ReadU32(chunk, size_t{20} * 4u);
  if (ascii_rel >= chunk.size() - header_size) return false;
  const size_t ascii_base = static_cast<size_t>(header_size) + ascii_rel;
  const size_t ascii_len = chunk.size() - ascii_base;

  auto read_ascii_at = [&](uint32_t rel) -> std::string {
    if (rel >= chunk.size() - ascii_base) return {};
    const size_t start = ascii_base + rel;
    size_t end = start;
    const size_t limit = std::min(chunk.size(), start + 256u);
    while (end < limit && chunk[end] != 0 && chunk[end] != '\r' && chunk[end] != '\n') {
      if (!IsPrintablePathChar(chunk[end])) return {};
      ++end;
    }
    return TrimWhitespace(std::string_view(
        reinterpret_cast<const char*>(chunk.data() + start), end - start));
  };

  // First line at asciiBase in D3D11 SDBG is the source file path followed by
  // preprocessed source lines (#line ...).
  size_t end = ascii_base;
  const size_t limit = std::min(chunk.size(), ascii_base + 512u);
  while (end < limit && chunk[end] != 0 && chunk[end] != '\r' && chunk[end] != '\n') {
    if (!IsPrintablePathChar(chunk[end])) break;
    ++end;
  }
  const std::string candidate = TrimWhitespace(std::string_view(
      reinterpret_cast<const char*>(chunk.data() + ascii_base),
      end - ascii_base));
  if (!candidate.empty() && LooksLikeSourcePath(candidate)) {
    out.source_file = candidate;
  }

  // Fallback: check file info offset at w[2] relative to headerSize if sourceFile empty.
  if (out.source_file.empty()) {
    const uint32_t file_info_rel = ReadU32(chunk, size_t{2} * 4u);
    if (file_info_rel < chunk.size() - header_size) {
      const size_t fi_base = static_cast<size_t>(header_size) + file_info_rel;
      if (chunk.size() - fi_base >= 8) {
        const uint32_t name_rel = ReadU32(chunk, fi_base);
        const uint32_t name_len = ReadU32(chunk, fi_base + 4);
        if (name_len > 0 && name_len <= 512 && name_rel < chunk.size() - header_size && name_len <= chunk.size() - header_size - name_rel) {
          const size_t pos = static_cast<size_t>(header_size) + name_rel;
          const std::string fn = TrimWhitespace(std::string_view(
              reinterpret_cast<const char*>(chunk.data() + pos), name_len));
          if (LooksLikeSourcePath(fn)) {
            out.source_file = fn;
          }
        }
      }
    }
  }

  const std::string comp = read_ascii_at(ReadU32(chunk, size_t{1} * 4u));
  if (!comp.empty() && comp.find("Compiler") != std::string::npos) {
    out.compiler_info = comp;
  }
  const std::string entry = read_ascii_at(ReadU32(chunk, size_t{2} * 4u));
  if (!entry.empty() && entry.size() <= 128 && (std::isalpha(static_cast<unsigned char>(entry[0])) || entry[0] == '_')) {
    bool ident = true;
    for (unsigned char c : entry) {
      if (!(std::isalnum(c) || c == '_')) {
        ident = false;
        break;
      }
    }
    if (ident) out.entry_point = entry;
  }
  const std::string prof = read_ascii_at(ReadU32(chunk, size_t{3} * 4u));
  if (!prof.empty() && prof.size() <= 16 && prof.find('_') != std::string::npos) {
    out.profile = prof;
  }

  if (parse_inst_scopes) {
    const uint32_t n_insts = ReadU32(chunk, size_t{7} * 4u);
    const uint32_t insts_rel = ReadU32(chunk, size_t{8} * 4u);
    const uint32_t n_scopes = ReadU32(chunk, size_t{15} * 4u);
    const uint32_t scopes_rel = ReadU32(chunk, size_t{16} * 4u);
    const uint32_t ints_rel = ReadU32(chunk, size_t{19} * 4u);
    const size_t data_len = chunk.size() - header_size;
    if (n_insts > 0 && n_insts <= 65536u && n_scopes > 0 && n_scopes <= 65536u && insts_rel <= data_len && scopes_rel <= data_len && ints_rel <= data_len) {
      const size_t insts_off = static_cast<size_t>(header_size) + insts_rel;
      const size_t scopes_off = static_cast<size_t>(header_size) + scopes_rel;
      const size_t ints_off = static_cast<size_t>(header_size) + ints_rel;
      const size_t ints_len = chunk.size() - ints_off;
      constexpr size_t SCOPE_STRIDE = 20u;
      constexpr size_t INST_STRIDE = 396u;
      if (static_cast<size_t>(n_scopes) * SCOPE_STRIDE <= chunk.size() - scopes_off && static_cast<size_t>(n_insts) * INST_STRIDE <= chunk.size() - insts_off) {
        std::vector<uint32_t> scope_to_fn(n_scopes, 0xFFFFFFFFu);
        std::unordered_map<std::string_view, uint32_t> name_to_id;
        out.function_names.reserve(32);
        for (uint32_t s = 0; s < n_scopes; ++s) {
          const size_t so = scopes_off + static_cast<size_t>(s) * SCOPE_STRIDE;
          const uint32_t scope_type = ReadU32(chunk, so + 0u);
          if (scope_type != 4u) continue;
          const uint32_t name_off = ReadU32(chunk, so + 4u);
          const uint32_t name_len = ReadU32(chunk, so + 8u);
          if (name_len == 0 || name_len > 256u || name_off > ascii_len || name_len > ascii_len - name_off) {
            continue;
          }
          bool printable = true;
          for (uint32_t k = 0; k < name_len; ++k) {
            if (!IsPrintablePathChar(chunk[ascii_base + name_off + k])) {
              printable = false;
              break;
            }
          }
          if (!printable) continue;
          const std::string_view name_sv(
              reinterpret_cast<const char*>(chunk.data() + ascii_base + name_off),
              name_len);
          auto it = name_to_id.find(name_sv);
          uint32_t fn_id = 0;
          if (it != name_to_id.end()) {
            fn_id = it->second;
          } else {
            fn_id = static_cast<uint32_t>(out.function_names.size());
            name_to_id.emplace(name_sv, fn_id);
            out.function_names.emplace_back(name_sv);
          }
          scope_to_fn[s] = fn_id;
        }
        if (!out.function_names.empty()) {
          out.inst_function_ids.assign(n_insts, 0xFFFFFFFFu);
          for (uint32_t k = 0; k < n_insts; ++k) {
            const size_t io = insts_off + static_cast<size_t>(k) * INST_STRIDE;
            const uint32_t num_scopes = ReadU32(chunk, io + size_t{95} * 4u);
            const uint32_t scope_list_off = ReadU32(chunk, io + size_t{96} * 4u);
            if (num_scopes == 0 || num_scopes > 64u || scope_list_off > ints_len || static_cast<size_t>(num_scopes) * 4u > ints_len - scope_list_off) {
              continue;
            }
            uint32_t innermost_fn = 0xFFFFFFFFu;
            for (uint32_t s = 0; s < num_scopes; ++s) {
              const uint32_t sid =
                  ReadU32(chunk, ints_off + scope_list_off + static_cast<size_t>(s) * 4u);
              if (sid < n_scopes && scope_to_fn[sid] != 0xFFFFFFFFu) {
                innermost_fn = scope_to_fn[sid];
              }
            }
            out.inst_function_ids[k] = innermost_fn;
          }
        }
      }
    }
  }

  out.valid = !out.source_file.empty() || !out.entry_point.empty() || !out.compiler_info.empty() || !out.inst_function_ids.empty();
  return out.valid;
}

bool ParseSpdb(std::span<const uint8_t> chunk, DebugInfo& out) {
  // SPDB embeds a PDB/MSF container; safely scan for a null-terminated source
  // filename ending in a known shader extension.
  if (chunk.size() < 16) return false;
  const size_t scan_limit = std::min<size_t>(chunk.size(), 1024u * 1024u);
  static constexpr std::string_view EXTS[] = {".hlsl", ".fx", ".shdr", ".usf"};
  for (size_t i = 0; i + 5 < scan_limit; ++i) {
    if (chunk[i] != '.') continue;
    for (std::string_view ext : EXTS) {
      if (i + ext.size() > scan_limit) continue;
      bool match = true;
      for (size_t k = 0; k < ext.size(); ++k) {
        if (std::tolower(static_cast<unsigned char>(chunk[i + k])) != std::tolower(static_cast<unsigned char>(ext[k]))) {
          match = false;
          break;
        }
      }
      if (!match) continue;
      const size_t end = i + ext.size();
      if (end < chunk.size() && chunk[end] != 0 && chunk[end] != '\r' && chunk[end] != '\n' && chunk[end] != '"') {
        continue;
      }
      size_t start = i;
      while (start > 0 && (i - start) < 260 && IsPrintablePathChar(chunk[start - 1]) && chunk[start - 1] != '"') {
        --start;
      }
      const std::string cand = TrimWhitespace(std::string_view(
          reinterpret_cast<const char*>(chunk.data() + start), end - start));
      if (LooksLikeSourcePath(cand)) {
        out.source_file = cand;
        out.valid = true;
        return true;
      }
    }
  }
  return false;
}

}  // namespace

bool ParseDebugInfo(std::span<const uint8_t> chunk, uint32_t fourcc,
                    DebugInfo& out, bool parse_inst_scopes) {
  out = {};
  if (chunk.empty()) return false;
  if (fourcc == FOURCC_SDBG) {
    return ParseSdbg(chunk, out, parse_inst_scopes);
  }
  if (fourcc == FOURCC_SPDB) {
    return ParseSpdb(chunk, out);
  }
  return false;
}

bool ExtractSdbgSources(std::span<const uint8_t> chunk, uint32_t fourcc,
                        std::vector<DebugSourceChunkFile>& out) {
  out.clear();
  if (fourcc != FOURCC_SDBG || chunk.size() < 84) return false;

  const uint32_t header_size = ReadU32(chunk, 0);
  if (header_size < 84 || header_size >= chunk.size()) return false;

  const uint32_t num_files = ReadU32(chunk, size_t{5} * 4u);
  const uint32_t files_rel = ReadU32(chunk, size_t{6} * 4u);
  const uint32_t ascii_rel = ReadU32(chunk, size_t{20} * 4u);
  if (num_files == 0 || num_files > 1024u) return false;
  if (files_rel >= chunk.size() - header_size) return false;
  if (ascii_rel >= chunk.size() - header_size) return false;

  const size_t files_off = static_cast<size_t>(header_size) + files_rel;
  const size_t ascii_base = static_cast<size_t>(header_size) + ascii_rel;
  const size_t ascii_len = chunk.size() - ascii_base;
  const size_t table_bytes = static_cast<size_t>(num_files) * 16u;
  if (table_bytes > chunk.size() - files_off) return false;

  for (uint32_t i = 0; i < num_files; ++i) {
    const size_t entry_off = files_off + static_cast<size_t>(i) * 16u;
    const uint32_t name_off = ReadU32(chunk, entry_off + 0u);
    const uint32_t name_len = ReadU32(chunk, entry_off + 4u);
    const uint32_t src_off = ReadU32(chunk, entry_off + 8u);
    const uint32_t src_len = ReadU32(chunk, entry_off + 12u);

    if (name_len == 0 || name_len > 4096u || src_len == 0 || src_len > 16u * 1024u * 1024u) {
      continue;
    }
    if (name_off > ascii_len || name_len > ascii_len - name_off) continue;
    if (src_off > ascii_len || src_len > ascii_len - src_off) continue;

    bool name_ok = true;
    for (uint32_t k = 0; k < name_len; ++k) {
      if (!IsPrintablePathChar(chunk[ascii_base + name_off + k])) {
        name_ok = false;
        break;
      }
    }
    if (!name_ok) continue;

    DebugSourceChunkFile file;
    file.filename.assign(
        reinterpret_cast<const char*>(chunk.data() + ascii_base + name_off),
        name_len);
    file.content.assign(
        reinterpret_cast<const char*>(chunk.data() + ascii_base + src_off),
        src_len);
    while (!file.content.empty() && file.content.back() == '\0') {
      file.content.pop_back();
    }
    if (!file.content.empty()) {
      out.push_back(std::move(file));
    }
  }
  return !out.empty();
}

}  // namespace dxbc2hlsl::dxbc
