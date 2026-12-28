#pragma once

#include "analysis/resources.h"
#include "analysis/signatures.h"
#include "dxbc/decoder.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace dxbc2hlsl::analysis {

enum class StorageBank : uint8_t {
  Float32 = 0,     // rN
  Uint32 = 1,      // rN_u
  Sint32 = 2,      // rN_i
  Bool = 3,        // rN_b
  Min16Float = 4,  // rN_f16
  Min16Int = 5,    // rN_i16
  Min16Uint = 6,   // rN_u16
};

struct RegLaneKey {
  uint32_t reg = 0;
  uint8_t lane = 0;
  bool operator==(const RegLaneKey& o) const {
    return reg == o.reg && lane == o.lane;
  }
};

struct PhaseTypeInfo {
  // Per-temp lane (reg*4 + lane) -> which banks are actually declared.
  // Bit mask indexed by StorageBank.
  std::vector<uint8_t> tempBankUsed;
  // Bit mask indexed by StorageBank per register (OR of all 4 lanes), for precise tracking.
  std::vector<uint8_t> tempBankPrecise;
  std::vector<uint32_t> tempBankDeclaredLanes;  // low 4 = float, next 4 = uint, etc.

  // (instIdx * 4 + lane) -> StorageBank for every temp DEF at instIdx (dst0/dst1).
  // Key = (uint64_t(instIdx) << 3) | (dstSlot << 2) | lane
  std::unordered_map<uint64_t, StorageBank> defBank;

  // (instIdx, operandIdx, srcLane) -> StorageBank for every temp USE at instIdx.
  // Key = (uint64_t(instIdx) << 6) | (operandIdx << 2) | (srcLane & 3)
  std::unordered_map<uint64_t, StorageBank> useBank;

  // Single-use comparison instructions fused into their consumer as native bool.
  // Map: defInstIdx -> true (skip emitting def)
  std::vector<bool> fusedDefSkip;
  // Map: (useInstIdx << 6) | (operandIdx << 2) | (srcLane & 3) -> defInstIdx
  std::unordered_map<uint64_t, uint32_t> fusedUseToDef;

  // (instIdx, opIdx, dim, srcLane) -> StorageBank for relative index operands.
  std::unordered_map<uint64_t, StorageBank> relUseBank;

  bool hasSubroutines = false;

  StorageBank GetDefBank(uint32_t instIdx, uint32_t dstSlot, uint8_t lane) const;
  StorageBank GetUseBank(uint32_t instIdx, uint32_t opIdx, uint8_t lane) const;
  StorageBank GetRelUseBank(uint32_t instIdx, uint32_t opIdx, uint32_t dim,
                            uint8_t lane) const;
  bool IsDefSkipped(uint32_t instIdx) const;
  int32_t GetFusedDefInst(uint32_t instIdx, uint32_t opIdx, uint8_t lane) const;
  bool IsTempBankUsed(uint32_t reg, StorageBank bank) const;
  bool IsTempBankPrecise(uint32_t reg, StorageBank bank) const;
};

struct ShaderTypeAnalysis {
  std::vector<PhaseTypeInfo> phases;
};

bool IsSubnormalOrRawIntBits(uint32_t bits);
bool IsComparisonOpcode(dxbc::Opcode op);

ShaderTypeAnalysis AnalyzeTypes(const dxbc::DecodedShader& shader,
                                const ShaderLayout& layout,
                                const SignatureLayout& sigs);

}  // namespace dxbc2hlsl::analysis
