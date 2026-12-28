#pragma once

#include <cstdint>
#include <span>
#include <string>

namespace dxbc2hlsl::dxbc {

struct DebugInfo {
  bool valid = false;
  std::string sourceFile;
  std::string compilerInfo;
  std::string entryPoint;
  std::string profile;
};

// Best-effort SDBG / SPDB parser. Never throws or fails decompilation.
bool ParseDebugInfo(std::span<const uint8_t> chunk, uint32_t fourcc,
                    DebugInfo& out);

}  // namespace dxbc2hlsl::dxbc
