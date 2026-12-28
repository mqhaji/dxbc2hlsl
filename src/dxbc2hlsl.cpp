#include "dxbc2hlsl/dxbc2hlsl.h"

namespace dxbc2hlsl {

Result Decompile(std::span<const uint8_t> dxbc, const Options& options) {
  (void)dxbc;
  (void)options;
  Result result;
  result.error = "Not implemented yet (Milestone 1 pending)";
  return result;
}

}  // namespace dxbc2hlsl
