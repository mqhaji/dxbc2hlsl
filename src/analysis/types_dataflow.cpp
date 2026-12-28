// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/types_internal.h"

#include <algorithm>
#include <bit>
#include <limits>

namespace dxbc2hlsl::analysis {

void SolveReachingDefsAndMadPrecise(
    const dxbc::Phase& phase, const Cfg& cfg, uint32_t numLanes,
    const std::vector<std::vector<uint32_t>>& laneDefs,
    const std::vector<std::vector<uint32_t>>& upwardUses,
    std::vector<TypeDefRec>& defs, std::vector<TypeUseRec>& uses,
    PhaseTypeInfo& info) {
  constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  const uint32_t numBlocks = static_cast<uint32_t>(cfg.blocks.size());

  // Fast flat-bitset reaching definitions ONLY for lanes with upward-exposed uses.
  std::vector<uint32_t> blockGenLocal(numBlocks, kInvalidId);
  std::vector<uint64_t> inBits;
  std::vector<uint64_t> outBits;
  std::vector<uint64_t> tmpIn;

  for (uint32_t l = 0; l < numLanes; ++l) {
    if (upwardUses[l].empty()) continue;
    const auto& ldefs = laneDefs[l];
    const size_t kCount = ldefs.size();
    const size_t words = (kCount + 63u) / 64u;

    std::fill(blockGenLocal.begin(), blockGenLocal.end(), kInvalidId);
    for (size_t k = 0; k < kCount; ++k) {
      blockGenLocal[defs[ldefs[k]].blockIdx] = static_cast<uint32_t>(k);
    }

    if (words == 1) {
      inBits.assign(numBlocks, 0ULL);
      outBits.assign(numBlocks, 0ULL);
      bool changed = true;
      int iter = 0;
      while (changed && iter < 64) {
        changed = false;
        ++iter;
        for (uint32_t b = 0; b < numBlocks; ++b) {
          uint64_t newIn = 0ULL;
          for (uint32_t p : cfg.blocks[b].pred) newIn |= outBits[p];
          if (newIn != inBits[b]) {
            inBits[b] = newIn;
            changed = true;
          }
          const uint32_t gen = blockGenLocal[b];
          const uint64_t newOut =
              (gen != kInvalidId) ? (1ULL << gen) : newIn;
          if (newOut != outBits[b]) {
            outBits[b] = newOut;
            changed = true;
          }
        }
      }
      for (uint32_t useIdx : upwardUses[l]) {
        auto& ur = uses[useIdx];
        uint64_t bits = inBits[ur.blockIdx];
        while (bits != 0) {
          const int tz = std::countr_zero(bits);
          const uint32_t did = ldefs[static_cast<size_t>(tz)];
          ur.reachingDefs.push_back(did);
          defs[did].useCount++;
          bits &= (bits - 1ULL);
        }
      }
    } else {
      inBits.assign(static_cast<size_t>(numBlocks) * words, 0ULL);
      outBits.assign(static_cast<size_t>(numBlocks) * words, 0ULL);
      tmpIn.assign(words, 0ULL);
      bool changed = true;
      int iter = 0;
      while (changed && iter < 64) {
        changed = false;
        ++iter;
        for (uint32_t b = 0; b < numBlocks; ++b) {
          const size_t base = static_cast<size_t>(b) * words;
          std::fill(tmpIn.begin(), tmpIn.end(), 0ULL);
          for (uint32_t p : cfg.blocks[b].pred) {
            const size_t pBase = static_cast<size_t>(p) * words;
            for (size_t w = 0; w < words; ++w) tmpIn[w] |= outBits[pBase + w];
          }
          for (size_t w = 0; w < words; ++w) {
            if (tmpIn[w] != inBits[base + w]) {
              inBits[base + w] = tmpIn[w];
              changed = true;
            }
          }
          const uint32_t gen = blockGenLocal[b];
          if (gen != kInvalidId) {
            const size_t gw = gen / 64u;
            const uint64_t gm = 1ULL << (gen & 63u);
            for (size_t w = 0; w < words; ++w) {
              const uint64_t nw = (w == gw) ? gm : 0ULL;
              if (nw != outBits[base + w]) {
                outBits[base + w] = nw;
                changed = true;
              }
            }
          } else {
            for (size_t w = 0; w < words; ++w) {
              if (tmpIn[w] != outBits[base + w]) {
                outBits[base + w] = tmpIn[w];
                changed = true;
              }
            }
          }
        }
      }
      for (uint32_t useIdx : upwardUses[l]) {
        auto& ur = uses[useIdx];
        const size_t base = static_cast<size_t>(ur.blockIdx) * words;
        for (size_t w = 0; w < words; ++w) {
          uint64_t bits = inBits[base + w];
          while (bits != 0) {
            const int tz = std::countr_zero(bits);
            const uint32_t did = ldefs[w * 64u + static_cast<size_t>(tz)];
            ur.reachingDefs.push_back(did);
            defs[did].useCount++;
            bits &= (bits - 1ULL);
          }
        }
      }
    }
  }

  // Narrow `precise` guard on Op::Mad to cases where operand 3 (c) may come
  // from a preceding Mul/Mad, a multi-def phi, or explicit precise.
  for (uint32_t i = 0; i < n; ++i) {
    const auto& inst = phase.insts[i];
    if (inst.opcode != dxbc::Opcode::Mad) continue;
    if (inst.preciseMask != 0) {
      info.madNeedsPrecise[i] = 1;
      continue;
    }
    if (inst.numOperands >= 4 &&
        inst.operands[3].type == dxbc::OperandType::Temp &&
        info.hasSubroutines) {
      info.madNeedsPrecise[i] = 1;
    }
  }
  for (const auto& u : uses) {
    if (u.isRelIndex || u.opIdx != 3) continue;
    const auto& inst = phase.insts[u.instIdx];
    if (inst.opcode != dxbc::Opcode::Mad) continue;
    if (info.madNeedsPrecise[u.instIdx]) continue;
    if (u.reachingDefs.size() >= 2) {
      info.madNeedsPrecise[u.instIdx] = 1;
      continue;
    }
    for (uint32_t rd : u.reachingDefs) {
      const auto defOp = phase.insts[defs[rd].instIdx].opcode;
      if (defOp == dxbc::Opcode::Mul || defOp == dxbc::Opcode::Mad ||
          defs[rd].isPrecise) {
        info.madNeedsPrecise[u.instIdx] = 1;
        break;
      }
    }
  }
}

}  // namespace dxbc2hlsl::analysis
