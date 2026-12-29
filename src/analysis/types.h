// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Per-lane storage-bank inference, expression fusion, and collapse entry point.

#include "analysis/collapse.h"
#include "analysis/resources.h"
#include "analysis/signatures.h"
#include "dxbc/decoder.h"
#include "dxbc2hlsl/dxbc2hlsl.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace dxbc2hlsl::analysis {

enum class StorageBank : uint8_t {
  FLOAT32 = 0,      // rN
  UINT32 = 1,       // rN_u
  SINT32 = 2,       // rN_i
  BOOL = 3,         // rN_b
  MIN16_FLOAT = 4,  // rN_f16
  MIN16_INT = 5,    // rN_i16
  MIN16_UINT = 6,   // rN_u16
};

struct RegLaneKey {
  uint32_t reg = 0;
  uint8_t lane = 0;
  bool operator==(const RegLaneKey& o) const {
    return reg == o.reg && lane == o.lane;
  }
};

struct PhaseTypeInfo {
  uint32_t inst_count = 0;

  // Per-temp register -> bit mask indexed by StorageBank.
  std::vector<uint8_t> temp_bank_used;
  std::vector<uint8_t> temp_bank_needs_init;
  std::vector<uint8_t> temp_bank_precise;
  bool output_needs_init = true;

  // Flat bank tables indexed by instruction / operand / lane:
  // defBank index = (instIdx << 3) | ((dstSlot & 1u) << 2) | (lane & 3u)
  std::vector<StorageBank> def_bank;
  // useBank index = (instIdx << 5) | ((opIdx & 7u) << 2) | (lane & 3u)
  std::vector<StorageBank> use_bank;

  // Single-use comparisons (and pure ALU ops in Mode::Readable) fused into consumer.
  std::vector<uint8_t> fused_def_skip;
  std::vector<uint8_t> inst_has_fused_use;
  std::unordered_map<uint64_t, uint32_t> fused_use_to_def;

  // Per-instruction flag: Op::Mad requires `precise` temp guard to avoid
  // driver/hardware FFMA reassociation against preceding mul/mad or phis.
  std::vector<uint8_t> mad_needs_precise;

  // Per-def-slot flag: raw/structured load whose every live use is pure float ALU
  // (Mode::Readable only), allowing `asfloat(...)` instead of `asfloatbits(...)`.
  std::vector<uint8_t> def_float_alu_only;

  // Multi-instruction bit-exact intrinsic collapses (Mode::Readable only).
  std::vector<uint8_t> has_collapse;
  std::unordered_map<uint32_t, CollapsedOp> collapsed_ops;

  // (instIdx, opIdx, dim, srcLane) -> StorageBank for relative index operands.
  std::unordered_map<uint64_t, StorageBank> rel_use_bank;

  bool has_subroutines = false;

  StorageBank GetDefBank(uint32_t inst_idx, uint32_t dst_slot, uint8_t lane) const;
  StorageBank GetUseBank(uint32_t inst_idx, uint32_t op_idx, uint8_t lane) const;
  StorageBank GetRelUseBank(uint32_t inst_idx, uint32_t op_idx, uint32_t dim,
                            uint8_t lane) const;
  bool IsDefSkipped(uint32_t inst_idx) const;
  bool IsDefFloatAluOnly(uint32_t inst_idx, uint32_t dst_slot, uint8_t lane) const;
  bool MadNeedsPrecise(uint32_t inst_idx) const;
  int32_t GetFusedDefInst(uint32_t inst_idx, uint32_t op_idx, uint8_t lane) const;
  bool IsTempBankUsed(uint32_t reg, StorageBank bank) const;
  bool IsTempBankNeedsInit(uint32_t reg, StorageBank bank) const;
  bool IsTempBankPrecise(uint32_t reg, StorageBank bank) const;
};

struct ShaderTypeAnalysis {
  std::vector<PhaseTypeInfo> phases;
};

bool IsSubnormalOrRawIntBits(uint32_t bits);
bool IsComparisonOpcode(dxbc::Opcode op);

ShaderTypeAnalysis AnalyzeTypes(const dxbc::DecodedShader& shader,
                                const ShaderLayout& layout,
                                const SignatureLayout& sigs,
                                Mode mode = Mode::EXACT);

}  // namespace dxbc2hlsl::analysis
