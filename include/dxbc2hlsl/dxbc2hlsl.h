// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Binary DXBC (SM 4.0-5.1) to HLSL decompiler.
// Pure C++20 STL with no third-party runtime dependencies; all functions are thread-safe.

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace dxbc2hlsl {

// Both modes produce 1:1 (0-ULP) equivalent HLSL.
enum class Mode {
  EXACT,     // Raw register/cbuffer layout with minimal transforms.
  READABLE,  // Named cbuffer/I/O, bit-exact intrinsic collapses, and structured control flow.
};

struct Options {
  Mode mode = Mode::READABLE;
  bool emit_debug_names = true;
  bool emit_comments = false;
};

struct Result {
  bool ok = false;
  std::string hlsl;
  std::string entry_point = "main";
  std::string target_profile;
  std::vector<std::string> warnings;
  std::string error;
};

struct DebugSourceFile {
  std::string filename;
  std::string content;
};

struct ResourceSummary {
  uint32_t bind_slot = 0;
  uint32_t space = 0;
  uint32_t range_id = 0;
  std::string name;
  std::string kind;
};

struct InspectInfo {
  bool ok = false;
  std::string target_profile;
  std::string stage;  // "vs", "ps", "cs", "gs", "hs", "ds"
  bool has_rdef = false;
  bool has_debug_info = false;
  std::string source_file;
  std::string entry_point;
  std::string compiler_info;
  uint32_t debug_source_file_count = 0;
  uint32_t instruction_count = 0;
  uint32_t temp_count = 0;
  uint32_t input_count = 0;
  uint32_t output_count = 0;
  uint32_t cbuffer_count = 0;
  uint32_t srv_count = 0;
  uint32_t uav_count = 0;
  uint32_t sampler_count = 0;
  uint32_t tgsm_count = 0;
  std::vector<std::string> input_semantics;
  std::vector<std::string> output_semantics;
  std::vector<ResourceSummary> resources;
  std::string error;
};

// Decompiles a binary DXBC container to HLSL; does not throw on malformed input.
Result Decompile(std::span<const uint8_t> dxbc, const Options& options = {});

// Extracts original HLSL source files embedded in an SDBG chunk, if present.
std::vector<DebugSourceFile> ExtractDebugSources(std::span<const uint8_t> dxbc);

// Returns container, reflection, debug, and instruction metadata without emitting HLSL.
InspectInfo Inspect(std::span<const uint8_t> dxbc);

}  // namespace dxbc2hlsl
