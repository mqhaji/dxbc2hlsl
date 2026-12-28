#pragma once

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
  uint32_t instCount = 0;

  // Per-temp register -> bit mask indexed by StorageBank.
  std::vector<uint8_t> tempBankUsed;
  std::vector<uint8_t> tempBankPrecise;

  // Flat bank tables indexed by instruction / operand / lane:
  // defBank index = (instIdx << 3) | ((dstSlot & 1u) << 2) | (lane & 3u)
  std::vector<StorageBank> defBank;
  // useBank index = (instIdx << 5) | ((opIdx & 7u) << 2) | (lane & 3u)
  std::vector<StorageBank> useBank;

  // Single-use comparisons (and pure ALU ops in Mode::Readable) fused into consumer.
  std::vector<uint8_t> fusedDefSkip;
  std::vector<uint8_t> instHasFusedUse;
  std::unordered_map<uint64_t, uint32_t> fusedUseToDef;

  // Per-instruction flag: Op::Mad requires `precise` temp guard to avoid
  // driver/hardware FFMA reassociation against preceding mul/mad or phis.
  std::vector<uint8_t> madNeedsPrecise;

  // Multi-instruction bit-exact intrinsic collapses (Mode::Readable only).
  std::vector<uint8_t> hasCollapse;
  std::unordered_map<uint32_t, CollapsedOp> collapsedOps;

  // (instIdx, opIdx, dim, srcLane) -> StorageBank for relative index operands.
  std::unordered_map<uint64_t, StorageBank> relUseBank;

  bool hasSubroutines = false;

  StorageBank GetDefBank(uint32_t instIdx, uint32_t dstSlot, uint8_t lane) const;
  StorageBank GetUseBank(uint32_t instIdx, uint32_t opIdx, uint8_t lane) const;
  StorageBank GetRelUseBank(uint32_t instIdx, uint32_t opIdx, uint32_t dim,
                            uint8_t lane) const;
  bool IsDefSkipped(uint32_t instIdx) const;
  bool MadNeedsPrecise(uint32_t instIdx) const;
  int32_t GetFusedDefInst(uint32_t instIdx, uint32_t opIdx, uint8_t lane) const;
  bool IsTempBankUsed(uint32_t reg, StorageBank bank) const;
  bool IsTempBankPrecise(uint32_t reg, StorageBank bank) const;
};

struct ShaderTypeAnalysis {
  std::vector<PhaseTypeInfo> phases;
};

bool IsSubnormalOrRawIntBits(uint32_t bits);
bool IsComparisonOpcode(dxbc::Opcode op);
bool IsFoldableAluOpcode(dxbc::Opcode op);

struct FusionDefInfo {
  uint32_t instIdx = 0;
  uint32_t blockIdx = 0;
  uint32_t useCount = 0;
  uint8_t lane = 0;
  bool isCmp = false;
  StorageBank bank = StorageBank::Float32;
};

struct FusionUseInfo {
  uint32_t instIdx = 0;
  uint32_t blockIdx = 0;
  uint32_t reg = 0;
  uint32_t singleDefId = 0;
  uint32_t reachingDefCount = 0;
  uint8_t opIdx = 0;
  uint8_t lane = 0;
  bool boolOnlyUse = false;
  bool isRelIndex = false;
};

struct TypeDefRec {
  uint32_t instIdx = 0;
  uint32_t blockIdx = 0;
  uint32_t reg = 0;
  uint32_t useCount = 0;
  uint8_t dstSlot = 0;
  uint8_t lane = 0;
  uint8_t flags = 0;
  bool hasRawBits = false;
  bool isPrecise = false;
  bool isCmp = false;
};

struct TypeUseRec {
  uint32_t instIdx = 0;
  uint32_t blockIdx = 0;
  uint32_t reg = 0;
  uint8_t opIdx = 0;
  uint8_t lane = 0;
  uint8_t flags = 0;
  uint8_t relDim = 0;
  bool wantsRawBits = false;
  bool boolOnlyUse = false;
  bool isRelIndex = false;
  std::vector<uint32_t> reachingDefs;
};

struct Cfg;

void SolveReachingDefsAndMadPrecise(
    const dxbc::Phase& phase, const Cfg& cfg, uint32_t numLanes,
    const std::vector<std::vector<uint32_t>>& laneDefs,
    const std::vector<std::vector<uint32_t>>& upwardUses,
    std::vector<TypeDefRec>& defs, std::vector<TypeUseRec>& uses,
    PhaseTypeInfo& info);

void RunFusionPass(const dxbc::DecodedShader& shader, const dxbc::Phase& phase,
                   const std::vector<FusionDefInfo>& defs,
                   const std::vector<FusionUseInfo>& uses, Mode mode,
                   PhaseTypeInfo& info);

ShaderTypeAnalysis AnalyzeTypes(const dxbc::DecodedShader& shader,
                                const ShaderLayout& layout,
                                const SignatureLayout& sigs,
                                Mode mode = Mode::Exact);

}  // namespace dxbc2hlsl::analysis
