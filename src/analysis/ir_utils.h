// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Shared IR indexing keys and operand-clobber helpers.

#include "analysis/cfg.h"
#include "dxbc/decoder.h"

#include <cstddef>
#include <cstdint>

namespace dxbc2hlsl::analysis {

inline size_t DefSlotIdx(uint32_t inst_idx, uint32_t dst_slot, uint8_t lane) {
  return (static_cast<size_t>(inst_idx) << 3) | (static_cast<size_t>(dst_slot & 1u) << 2) | static_cast<size_t>(lane & 3u);
}

inline size_t UseSlotIdx(uint32_t inst_idx, uint32_t op_idx, uint8_t lane) {
  return (static_cast<size_t>(inst_idx) << 5) | (static_cast<size_t>(op_idx & 7u) << 2) | static_cast<size_t>(lane & 3u);
}

inline uint64_t FuseKey(uint32_t inst_idx, uint32_t op_idx, uint8_t lane) {
  return (static_cast<uint64_t>(inst_idx) << 6) | (static_cast<uint64_t>(op_idx & 0xFu) << 2) | static_cast<uint64_t>(lane & 3u);
}

inline uint64_t RelUseKey(uint32_t inst_idx, uint32_t op_idx, uint32_t dim,
                          uint8_t lane) {
  return (static_cast<uint64_t>(inst_idx) << 10) | (static_cast<uint64_t>(op_idx & 0xFu) << 6) | (static_cast<uint64_t>(dim & 3u) << 2) | static_cast<uint64_t>(lane & 3u);
}

inline uint8_t MaskLaneCount(uint8_t mask) {
  return static_cast<uint8_t>(((mask >> 0) & 1u) + ((mask >> 1) & 1u) + ((mask >> 2) & 1u) + ((mask >> 3) & 1u));
}

inline uint32_t SingleMaskLane(uint8_t mask, uint8_t& out_lane) {
  uint32_t cnt = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0) {
      out_lane = c;
      ++cnt;
    }
  }
  return cnt;
}

inline bool InstructionClobbersOperand(const dxbc::Instruction& mid,
                                       const dxbc::Operand& op,
                                       uint8_t op_read_mask) {
  if (mid.opcode == dxbc::Opcode::DISCARD || mid.opcode == dxbc::Opcode::SYNC) {
    return true;
  }
  const uint32_t nd = NumDestOperands(mid);
  for (uint32_t d = 0; d < nd; ++d) {
    const auto& dst = mid.operands[d];
    if (dst.type != op.type || dst.Reg() != op.Reg()) continue;
    if (op.type != dxbc::OperandType::TEMP) return true;
    const uint8_t wm = MaskForOperandWrite(dst);
    if ((wm & op_read_mask) != 0) return true;
  }
  return false;
}

}  // namespace dxbc2hlsl::analysis
