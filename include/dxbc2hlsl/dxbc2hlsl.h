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
  Exact,     // Raw register/cbuffer layout with minimal transforms.
  Readable,  // Named cbuffer/I/O, bit-exact intrinsic collapses, and structured control flow.
};

struct Options {
  Mode mode = Mode::Readable;
  bool emitDebugNames = true;
  bool emitComments = false;
};

struct Result {
  bool ok = false;
  std::string hlsl;
  std::string entryPoint = "main";
  std::string targetProfile;
  std::vector<std::string> warnings;
  std::string error;
};

struct DebugSourceFile {
  std::string filename;
  std::string content;
};

struct ResourceSummary {
  uint32_t bindSlot = 0;
  uint32_t space = 0;
  uint32_t rangeId = 0;
  std::string name;
  std::string kind;
};

struct InspectInfo {
  bool ok = false;
  std::string targetProfile;
  std::string stage;  // "vs", "ps", "cs", "gs", "hs", "ds"
  bool hasRdef = false;
  bool hasDebugInfo = false;
  std::string sourceFile;
  std::string entryPoint;
  std::string compilerInfo;
  uint32_t debugSourceFileCount = 0;
  uint32_t instructionCount = 0;
  uint32_t tempCount = 0;
  uint32_t inputCount = 0;
  uint32_t outputCount = 0;
  uint32_t cbufferCount = 0;
  uint32_t srvCount = 0;
  uint32_t uavCount = 0;
  uint32_t samplerCount = 0;
  uint32_t tgsmCount = 0;
  std::vector<std::string> inputSemantics;
  std::vector<std::string> outputSemantics;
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
