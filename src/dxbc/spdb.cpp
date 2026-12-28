// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc/spdb.h"

#include "dxbc/container.h"
#include "dxbc/tokens.h"

#include <algorithm>
#include <cctype>
#include <string_view>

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
  auto hasExt = [&](std::string_view ext) {
    if (s.size() < ext.size()) return false;
    std::string_view tail = s.substr(s.size() - ext.size());
    for (size_t i = 0; i < ext.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(tail[i])) !=
          std::tolower(static_cast<unsigned char>(ext[i]))) {
        return false;
      }
    }
    return true;
  };
  return hasExt(".hlsl") || hasExt(".hlsli") || hasExt(".fx") ||
         hasExt(".fxh") || hasExt(".shdr") || hasExt(".usf") ||
         hasExt(".ush") || hasExt(".cginc") || hasExt(".shader");
}

bool ParseSdbg(std::span<const uint8_t> chunk, DebugInfo& out) {
  // SDBG header is 21 uint32s (84 bytes):
  //   w[0]  = headerSize (offset to data section, typically 84)
  //   w[1]  = compiler version string offset relative to asciiBase
  //   w[2]  = entry point name offset relative to asciiBase
  //   w[3]  = target profile string offset relative to asciiBase
  //   w[20] = asciiDataOffset relative to headerSize
  if (chunk.size() < 84) return false;
  const uint32_t headerSize = ReadU32(chunk, 0);
  if (headerSize < 84 || headerSize >= chunk.size()) return false;

  const uint32_t asciiRel = ReadU32(chunk, 20u * 4u);
  if (asciiRel >= chunk.size() - headerSize) return false;
  const size_t asciiBase = static_cast<size_t>(headerSize) + asciiRel;

  auto readAsciiAt = [&](uint32_t rel) -> std::string {
    if (rel >= chunk.size() - asciiBase) return {};
    const size_t start = asciiBase + rel;
    size_t end = start;
    const size_t limit = std::min(chunk.size(), start + 256u);
    while (end < limit && chunk[end] != 0 && chunk[end] != '\r' &&
           chunk[end] != '\n') {
      if (!IsPrintablePathChar(chunk[end])) return {};
      ++end;
    }
    return TrimWhitespace(std::string_view(
        reinterpret_cast<const char*>(chunk.data() + start), end - start));
  };

  // First line at asciiBase in D3D11 SDBG is the source file path followed by
  // preprocessed source lines (#line ...).
  size_t end = asciiBase;
  const size_t limit = std::min(chunk.size(), asciiBase + 512u);
  while (end < limit && chunk[end] != 0 && chunk[end] != '\r' &&
         chunk[end] != '\n') {
    if (!IsPrintablePathChar(chunk[end])) break;
    ++end;
  }
  const std::string candidate = TrimWhitespace(std::string_view(
      reinterpret_cast<const char*>(chunk.data() + asciiBase),
      end - asciiBase));
  if (!candidate.empty() && LooksLikeSourcePath(candidate)) {
    out.sourceFile = candidate;
  }

  // Fallback: check file info offset at w[2] relative to headerSize if sourceFile empty.
  if (out.sourceFile.empty()) {
    const uint32_t fileInfoRel = ReadU32(chunk, 2u * 4u);
    if (fileInfoRel < chunk.size() - headerSize) {
      const size_t fiBase = static_cast<size_t>(headerSize) + fileInfoRel;
      if (chunk.size() - fiBase >= 8) {
        const uint32_t nameRel = ReadU32(chunk, fiBase);
        const uint32_t nameLen = ReadU32(chunk, fiBase + 4);
        if (nameLen > 0 && nameLen <= 512 &&
            nameRel < chunk.size() - headerSize &&
            nameLen <= chunk.size() - headerSize - nameRel) {
          const size_t pos = static_cast<size_t>(headerSize) + nameRel;
          const std::string fn = TrimWhitespace(std::string_view(
              reinterpret_cast<const char*>(chunk.data() + pos), nameLen));
          if (LooksLikeSourcePath(fn)) {
            out.sourceFile = fn;
          }
        }
      }
    }
  }

  const std::string comp = readAsciiAt(ReadU32(chunk, 1u * 4u));
  if (!comp.empty() && comp.find("Compiler") != std::string::npos) {
    out.compilerInfo = comp;
  }
  const std::string entry = readAsciiAt(ReadU32(chunk, 2u * 4u));
  if (!entry.empty() && entry.size() <= 128 &&
      (std::isalpha(static_cast<unsigned char>(entry[0])) || entry[0] == '_')) {
    bool ident = true;
    for (unsigned char c : entry) {
      if (!(std::isalnum(c) || c == '_')) {
        ident = false;
        break;
      }
    }
    if (ident) out.entryPoint = entry;
  }
  const std::string prof = readAsciiAt(ReadU32(chunk, 3u * 4u));
  if (!prof.empty() && prof.size() <= 16 && prof.find('_') != std::string::npos) {
    out.profile = prof;
  }

  out.valid = !out.sourceFile.empty() || !out.entryPoint.empty() ||
              !out.compilerInfo.empty();
  return out.valid;
}

bool ParseSpdb(std::span<const uint8_t> chunk, DebugInfo& out) {
  // SPDB embeds a PDB/MSF container; safely scan for a null-terminated source
  // filename ending in a known shader extension.
  if (chunk.size() < 16) return false;
  const size_t scanLimit = std::min<size_t>(chunk.size(), 65536u);
  static constexpr std::string_view kExts[] = {".hlsl", ".fx", ".shdr", ".usf"};
  for (size_t i = 0; i + 5 < scanLimit; ++i) {
    if (chunk[i] != '.') continue;
    for (std::string_view ext : kExts) {
      if (i + ext.size() > scanLimit) continue;
      bool match = true;
      for (size_t k = 0; k < ext.size(); ++k) {
        if (std::tolower(static_cast<unsigned char>(chunk[i + k])) !=
            std::tolower(static_cast<unsigned char>(ext[k]))) {
          match = false;
          break;
        }
      }
      if (!match) continue;
      const size_t end = i + ext.size();
      if (end < chunk.size() && chunk[end] != 0 && chunk[end] != '\r' &&
          chunk[end] != '\n' && chunk[end] != '"') {
        continue;
      }
      size_t start = i;
      while (start > 0 && (i - start) < 260 &&
             IsPrintablePathChar(chunk[start - 1]) &&
             chunk[start - 1] != '"') {
        --start;
      }
      const std::string cand = TrimWhitespace(std::string_view(
          reinterpret_cast<const char*>(chunk.data() + start), end - start));
      if (LooksLikeSourcePath(cand)) {
        out.sourceFile = cand;
        out.valid = true;
        return true;
      }
    }
  }
  return false;
}

}  // namespace

bool ParseDebugInfo(std::span<const uint8_t> chunk, uint32_t fourcc,
                    DebugInfo& out) {
  out = {};
  if (chunk.empty()) return false;
  if (fourcc == kFourCC_SDBG) {
    return ParseSdbg(chunk, out);
  }
  if (fourcc == kFourCC_SPDB) {
    return ParseSpdb(chunk, out);
  }
  return false;
}

bool ExtractSdbgSources(std::span<const uint8_t> chunk, uint32_t fourcc,
                        std::vector<DebugSourceChunkFile>& out) {
  out.clear();
  if (fourcc != kFourCC_SDBG || chunk.size() < 84) return false;

  const uint32_t headerSize = ReadU32(chunk, 0);
  if (headerSize < 84 || headerSize >= chunk.size()) return false;

  const uint32_t numFiles = ReadU32(chunk, 5u * 4u);
  const uint32_t filesRel = ReadU32(chunk, 6u * 4u);
  const uint32_t asciiRel = ReadU32(chunk, 20u * 4u);
  if (numFiles == 0 || numFiles > 1024u) return false;
  if (filesRel >= chunk.size() - headerSize) return false;
  if (asciiRel >= chunk.size() - headerSize) return false;

  const size_t filesOff = static_cast<size_t>(headerSize) + filesRel;
  const size_t asciiBase = static_cast<size_t>(headerSize) + asciiRel;
  const size_t asciiLen = chunk.size() - asciiBase;
  const size_t tableBytes = static_cast<size_t>(numFiles) * 16u;
  if (tableBytes > chunk.size() - filesOff) return false;

  for (uint32_t i = 0; i < numFiles; ++i) {
    const size_t entryOff = filesOff + static_cast<size_t>(i) * 16u;
    const uint32_t nameOff = ReadU32(chunk, entryOff + 0u);
    const uint32_t nameLen = ReadU32(chunk, entryOff + 4u);
    const uint32_t srcOff = ReadU32(chunk, entryOff + 8u);
    const uint32_t srcLen = ReadU32(chunk, entryOff + 12u);

    if (nameLen == 0 || nameLen > 4096u || srcLen == 0 ||
        srcLen > 16u * 1024u * 1024u) {
      continue;
    }
    if (nameOff > asciiLen || nameLen > asciiLen - nameOff) continue;
    if (srcOff > asciiLen || srcLen > asciiLen - srcOff) continue;

    bool nameOk = true;
    for (uint32_t k = 0; k < nameLen; ++k) {
      if (!IsPrintablePathChar(chunk[asciiBase + nameOff + k])) {
        nameOk = false;
        break;
      }
    }
    if (!nameOk) continue;

    DebugSourceChunkFile file;
    file.filename.assign(
        reinterpret_cast<const char*>(chunk.data() + asciiBase + nameOff),
        nameLen);
    file.content.assign(
        reinterpret_cast<const char*>(chunk.data() + asciiBase + srcOff),
        srcLen);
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
