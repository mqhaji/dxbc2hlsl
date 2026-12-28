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

Result Decompile(std::span<const uint8_t> dxbc, const Options& options = {});

}  // namespace dxbc2hlsl
