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
  // Optional per-instruction innermost function scope (indexed by SHEX instruction index).
  // Each entry is an index into `function_names`, or `0xFFFFFFFFu` if absent.
  std::vector<std::string> function_names;
  std::vector<uint32_t> inst_function_ids;
};

struct DebugSourceChunkFile {
  std::string filename;
  std::string content;
};

// Best-effort SDBG / SPDB parser. Never throws or fails decompilation.
bool ParseDebugInfo(std::span<const uint8_t> chunk, uint32_t fourcc,
                    DebugInfo& out, bool parse_inst_scopes = false);

// Extracts embedded original HLSL source files from an SDBG chunk.
bool ExtractSdbgSources(std::span<const uint8_t> chunk, uint32_t fourcc,
                        std::vector<DebugSourceChunkFile>& out);

}  // namespace dxbc2hlsl::dxbc
