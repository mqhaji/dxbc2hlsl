// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Shared IR indexing keys and operand-clobber helpers.

#include "analysis/cfg.h"
#include "dxbc/decoder.h"

#include <cstddef>
#include <cstdint>

namespace dxbc2hlsl::analysis {

inline size_t DefSlotIdx(uint32_t instIdx, uint32_t dstSlot, uint8_t lane) {
  return (static_cast<size_t>(instIdx) << 3) |
         (static_cast<size_t>(dstSlot & 1u) << 2) |
         static_cast<size_t>(lane & 3u);
}

inline size_t UseSlotIdx(uint32_t instIdx, uint32_t opIdx, uint8_t lane) {
  return (static_cast<size_t>(instIdx) << 5) |
         (static_cast<size_t>(opIdx & 7u) << 2) |
         static_cast<size_t>(lane & 3u);
}

inline uint64_t FuseKey(uint32_t instIdx, uint32_t opIdx, uint8_t lane) {
  return (static_cast<uint64_t>(instIdx) << 6) |
         (static_cast<uint64_t>(opIdx & 0xFu) << 2) |
         static_cast<uint64_t>(lane & 3u);
}

inline uint64_t RelUseKey(uint32_t instIdx, uint32_t opIdx, uint32_t dim,
                          uint8_t lane) {
  return (static_cast<uint64_t>(instIdx) << 10) |
         (static_cast<uint64_t>(opIdx & 0xFu) << 6) |
         (static_cast<uint64_t>(dim & 3u) << 2) |
         static_cast<uint64_t>(lane & 3u);
}

inline uint32_t SingleMaskLane(uint8_t mask, uint8_t& outLane) {
  uint32_t cnt = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0) {
      outLane = c;
      ++cnt;
    }
  }
  return cnt;
}

inline bool InstructionClobbersOperand(const dxbc::Instruction& mid,
                                       const dxbc::Operand& op,
                                       uint8_t opReadMask) {
  if (mid.opcode == dxbc::Opcode::Discard ||
      mid.opcode == dxbc::Opcode::Sync) {
    return true;
  }
  const uint32_t nd = NumDestOperands(mid);
  for (uint32_t d = 0; d < nd; ++d) {
    const auto& dst = mid.operands[d];
    if (dst.type != op.type || dst.Reg() != op.Reg()) continue;
    if (op.type != dxbc::OperandType::Temp) return true;
    const uint8_t wm = MaskForOperandWrite(dst);
    if ((wm & opReadMask) != 0) return true;
  }
  return false;
}

}  // namespace dxbc2hlsl::analysis
