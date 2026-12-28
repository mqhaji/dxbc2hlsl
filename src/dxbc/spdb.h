// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace dxbc2hlsl::dxbc {

struct DebugInfo {
  bool valid = false;
  std::string source_file;
  std::string compiler_info;
  std::string entry_point;
  std::string profile;
};

struct DebugSourceChunkFile {
  std::string filename;
  std::string content;
};

// Best-effort SDBG / SPDB parser. Never throws or fails decompilation.
bool ParseDebugInfo(std::span<const uint8_t> chunk, uint32_t fourcc,
                    DebugInfo& out);

// Extracts embedded original HLSL source files from an SDBG chunk.
bool ExtractSdbgSources(std::span<const uint8_t> chunk, uint32_t fourcc,
                        std::vector<DebugSourceChunkFile>& out);

}  // namespace dxbc2hlsl::dxbc
