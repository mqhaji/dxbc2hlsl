// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

#include "analysis/cfg.h"
#include "analysis/ir_utils.h"
#include "analysis/types.h"

#include <cstdint>
#include <vector>

namespace dxbc2hlsl::analysis {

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

void RunCollapsePass(const dxbc::DecodedShader& shader,
                     const dxbc::Phase& phase, const Cfg& cfg,
                     const std::vector<uint32_t>& defIdTable,
                     const std::vector<TypeDefRec>& defs,
                     const std::vector<TypeUseRec>& uses,
                     const std::vector<StorageBank>& defBanks,
                     Mode mode, PhaseTypeInfo& info,
                     std::vector<uint8_t>& outClaimed);

}  // namespace dxbc2hlsl::analysis
