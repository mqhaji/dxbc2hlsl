#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace dxbc2hlsl {

enum class Mode {
  Exact,
  Readable,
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

Result Decompile(std::span<const uint8_t> dxbc, const Options& options = {});
std::vector<DebugSourceFile> ExtractDebugSources(std::span<const uint8_t> dxbc);
InspectInfo Inspect(std::span<const uint8_t> dxbc);

}  // namespace dxbc2hlsl
