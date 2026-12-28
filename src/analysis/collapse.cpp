// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/collapse_internal.h"

#include <limits>

namespace dxbc2hlsl::analysis {

namespace {
constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();

bool RelIndexEqual(const dxbc::OperandIndex& a, const dxbc::OperandIndex& b,
                   const std::vector<dxbc::Operand>* relOps) {
  if (a.rep != b.rep) return false;
  if (a.rep == dxbc::IndexRep::Imm32 || a.rep == dxbc::IndexRep::Imm64) {
    return a.imm == b.imm;
  }
  if (!relOps || a.imm != b.imm) return false;
  if (a.rep != dxbc::IndexRep::Relative &&
      a.rep != dxbc::IndexRep::Imm32PlusRelative) {
    return false;
  }
  if (a.relOperandIdx < 0 || b.relOperandIdx < 0 ||
      static_cast<size_t>(a.relOperandIdx) >= relOps->size() ||
      static_cast<size_t>(b.relOperandIdx) >= relOps->size()) {
    return false;
  }
  const auto& ra = (*relOps)[a.relOperandIdx];
  const auto& rb = (*relOps)[b.relOperandIdx];
  return ra.type == dxbc::OperandType::Temp &&
         rb.type == dxbc::OperandType::Temp &&
         ra.Reg() == rb.Reg() && ra.SourceLane(0) == rb.SourceLane(0);
}
}  // namespace

void CollapseCtx::Commit(uint32_t sinkIdx, CollapsedOp cop) const {
  claimed[sinkIdx] = 1;
  for (uint8_t i = 0; i < cop.consumedCount; ++i) {
    const uint32_t ci = cop.consumedInsts[i];
    claimed[ci] = 1;
    info.fusedDefSkip[ci] = 1;
  }
  info.hasCollapse[sinkIdx] = 1;
  info.collapsedOps[sinkIdx] = cop;
}

bool IsDefaultPrec(const dxbc::Instruction& inst) {
  if (inst.preciseMask != 0) return false;
  for (uint32_t i = 0; i < inst.numOperands; ++i) {
    if (inst.operands[i].minPrecision != dxbc::MinPrecision::Default) {
      return false;
    }
  }
  return true;
}

bool IsImmScalarBits(const dxbc::Operand& op, uint8_t mask, uint32_t bits) {
  if (op.type != dxbc::OperandType::Immediate32 ||
      op.modifier != dxbc::OperandModifier::None) {
    return false;
  }
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0 && op.imm32[op.SourceLane(c)] != bits) {
      return false;
    }
  }
  return true;
}

bool OperandsSameBase(const dxbc::Operand& a, const dxbc::Operand& b,
                      uint8_t mask,
                      const std::vector<dxbc::Operand>* relOps) {
  if (a.type != b.type || a.indexDims != b.indexDims ||
      a.nonUniform != b.nonUniform || a.minPrecision != b.minPrecision) {
    return false;
  }
  if (a.type == dxbc::OperandType::Immediate32 ||
      a.type == dxbc::OperandType::Null ||
      a.type == dxbc::OperandType::ImmediateConstantBuffer) {
    return false;
  }
  for (uint8_t d = 0; d < a.indexDims && d < 3; ++d) {
    if (!RelIndexEqual(a.indices[d], b.indices[d], relOps)) {
      return false;
    }
  }
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0 && a.SourceLane(c) != b.SourceLane(c)) {
      return false;
    }
  }
  return true;
}

bool OperandsEqual(const dxbc::Operand& a, const dxbc::Operand& b,
                   uint8_t mask,
                   const std::vector<dxbc::Operand>* relOps) {
  if (a.type == dxbc::OperandType::Immediate32 &&
      b.type == dxbc::OperandType::Immediate32) {
    if (a.modifier != b.modifier) return false;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) != 0 &&
          a.imm32[a.SourceLane(c)] != b.imm32[b.SourceLane(c)]) {
        return false;
      }
    }
    return true;
  }
  return a.modifier == b.modifier && OperandsSameBase(a, b, mask, relOps);
}

bool OperandsOppositeSign(const dxbc::Operand& a, const dxbc::Operand& b,
                          uint8_t mask,
                          const std::vector<dxbc::Operand>* relOps) {
  if (a.type == dxbc::OperandType::Immediate32 &&
      b.type == dxbc::OperandType::Immediate32) {
    if (a.modifier != b.modifier) return false;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      if ((a.imm32[a.SourceLane(c)] ^ 0x80000000u) !=
          b.imm32[b.SourceLane(c)]) {
        return false;
      }
    }
    return true;
  }
  if (!OperandsSameBase(a, b, mask, relOps)) return false;
  using M = dxbc::OperandModifier;
  return (a.modifier == M::Neg && b.modifier == M::None) ||
         (a.modifier == M::None && b.modifier == M::Neg) ||
         (a.modifier == M::AbsNeg && b.modifier == M::Abs) ||
         (a.modifier == M::Abs && b.modifier == M::AbsNeg);
}

bool IsNegMod(dxbc::OperandModifier m) {
  return m == dxbc::OperandModifier::Neg || m == dxbc::OperandModifier::AbsNeg;
}

bool HasClobberBetween(const dxbc::Phase& phase, uint32_t startInst,
                       uint32_t endInst, const dxbc::Instruction& srcInst,
                       uint32_t opIdx, const uint32_t* skipIds,
                       uint8_t skipCount,
                       const std::vector<dxbc::Operand>* relOps) {
  if (opIdx >= srcInst.numOperands) return true;
  const auto& op = srcInst.operands[opIdx];
  const bool checkSelf = (op.type == dxbc::OperandType::Temp ||
                          op.type == dxbc::OperandType::Output ||
                          op.type == dxbc::OperandType::IndexableTemp);
  const uint8_t rm = checkSelf ? ReadLaneMaskForOperand(op, 0xFu, false) : 0u;
  bool hasRelTemp = false;
  for (uint8_t d = 0; d < op.indexDims && d < 3; ++d) {
    const int32_t ri = op.indices[d].relOperandIdx;
    if (relOps && ri >= 0 && static_cast<size_t>(ri) < relOps->size() &&
        (*relOps)[ri].type == dxbc::OperandType::Temp) {
      hasRelTemp = true;
    }
  }
  if (!checkSelf && !hasRelTemp) return false;
  for (uint32_t k = startInst + 1; k < endInst; ++k) {
    bool skipped = false;
    for (uint8_t si = 0; si < skipCount; ++si) {
      if (skipIds[si] == k) {
        skipped = true;
        break;
      }
    }
    if (skipped) continue;
    if (checkSelf && InstructionClobbersOperand(phase.insts[k], op, rm)) {
      return true;
    }
    if (hasRelTemp) {
      for (uint8_t d = 0; d < op.indexDims && d < 3; ++d) {
        const int32_t ri = op.indices[d].relOperandIdx;
        if (ri >= 0 && static_cast<size_t>(ri) < relOps->size()) {
          const auto& relOp = (*relOps)[ri];
          if (relOp.type == dxbc::OperandType::Temp &&
              InstructionClobbersOperand(
                  phase.insts[k], relOp,
                  ReadLaneMaskForOperand(relOp, 1u, true))) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

uint8_t DpDim(dxbc::Opcode op) {
  switch (op) {
    case dxbc::Opcode::Dp2: return 2;
    case dxbc::Opcode::Dp3: return 3;
    case dxbc::Opcode::Dp4: return 4;
    default: return 0;
  }
}

bool SameBaseVecLanes(const dxbc::Operand& a, const dxbc::Operand& b,
                      uint8_t aMask, uint8_t bLaneCount,
                      const std::vector<dxbc::Operand>* relOps) {
  if (a.modifier != b.modifier || a.type != b.type ||
      a.indexDims != b.indexDims || a.minPrecision != b.minPrecision ||
      a.nonUniform != b.nonUniform ||
      a.type == dxbc::OperandType::Immediate32 ||
      a.type == dxbc::OperandType::Null ||
      a.type == dxbc::OperandType::ImmediateConstantBuffer) {
    return false;
  }
  for (uint8_t d = 0; d < a.indexDims && d < 3; ++d) {
    if (!RelIndexEqual(a.indices[d], b.indices[d], relOps)) {
      return false;
    }
  }
  uint8_t k = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((aMask & (1u << c)) == 0) continue;
    if (k >= bLaneCount || a.SourceLane(c) != b.SourceLane(k)) return false;
    ++k;
  }
  return k == bLaneCount;
}

bool FindSingleProducer(const CollapseCtx& ctx, uint32_t instIdx, uint8_t opIdx,
                        uint8_t readMask, uint32_t expectedUseCount,
                        bool allowBroadcast, bool allowNegMod,
                        uint32_t& outProdIdx) {
  const auto& op = ctx.phase.insts[instIdx].operands[opIdx];
  if (op.type != dxbc::OperandType::Temp) return false;
  if (!allowNegMod && op.modifier != dxbc::OperandModifier::None) return false;
  if (allowNegMod && op.modifier != dxbc::OperandModifier::Neg) return false;
  uint32_t prodIdx = kInvalidId;
  bool first = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((readMask & (1u << c)) == 0) continue;
    const uint8_t sl = op.SourceLane(c);
    if (!allowBroadcast && sl != c) return false;
    bool foundUse = false;
    for (uint32_t ui : ctx.ul.instUses[instIdx]) {
      const auto& u = ctx.uses[ui];
      if (u.opIdx != opIdx || u.lane != sl) continue;
      if (u.reachingDefs.size() != 1) return false;
      const uint32_t did = u.reachingDefs[0];
      if (ctx.defs[did].useCount != expectedUseCount) return false;
      const uint32_t cand = ctx.defs[did].instIdx;
      if (cand >= instIdx || ctx.claimed[cand] ||
          ctx.cfg.instToBlock[cand] != ctx.cfg.instToBlock[instIdx]) {
        return false;
      }
      if (ctx.defIdTable[DefSlotIdx(cand, 0, sl)] != did) return false;
      if (first) {
        prodIdx = cand;
        first = false;
      } else if (cand != prodIdx) {
        return false;
      }
      foundUse = true;
      break;
    }
    if (!foundUse) return false;
  }
  if (first || prodIdx == kInvalidId) return false;
  if (ctx.phase.insts[prodIdx].operands[0].type != dxbc::OperandType::Temp) {
    return false;
  }
  if (!allowBroadcast &&
      MaskForOperandWrite(ctx.phase.insts[prodIdx].operands[0]) != readMask) {
    return false;
  }
  if (!IsDefaultPrec(ctx.phase.insts[prodIdx])) return false;
  outProdIdx = prodIdx;
  return true;
}

bool SameSingleLaneProd(const CollapseCtx& ctx, uint32_t instIdx, uint8_t opIdx,
                        uint32_t expectedUseCount, bool allowNegMod,
                        uint32_t& outProdIdx) {
  const auto& op = ctx.phase.insts[instIdx].operands[opIdx];
  if (op.type != dxbc::OperandType::Temp) return false;
  if (!allowNegMod && op.modifier != dxbc::OperandModifier::None) return false;
  if (allowNegMod && op.modifier != dxbc::OperandModifier::Neg) return false;
  const uint8_t sl = op.SourceLane(0);
  for (uint8_t c = 1; c < 4; ++c) {
    if (op.selMode == dxbc::OperandSelectionMode::Swizzle &&
        op.SourceLane(c) != sl) {
      return false;
    }
  }
  uint32_t prod = kInvalidId;
  if (!FindSingleProducer(ctx, instIdx, opIdx, static_cast<uint8_t>(1u << sl),
                          expectedUseCount, true, allowNegMod, prod)) {
    return false;
  }
  uint8_t prodLane = 0;
  if (SingleMaskLane(MaskForOperandWrite(ctx.phase.insts[prod].operands[0]),
                     prodLane) != 1 ||
      prodLane != sl) {
    return false;
  }
  outProdIdx = prod;
  return true;
}

bool CheckAddSubOperands(const dxbc::Instruction& addInst,
                         uint8_t& outNegIdx, uint8_t& outPosIdx) {
  if (addInst.opcode != dxbc::Opcode::Add || addInst.saturate ||
      !IsDefaultPrec(addInst)) {
    return false;
  }
  const bool n1 = IsNegMod(addInst.operands[1].modifier);
  const bool n2 = IsNegMod(addInst.operands[2].modifier);
  if (n1 && !n2) { outNegIdx = 1; outPosIdx = 2; return true; }
  if (n2 && !n1) { outNegIdx = 2; outPosIdx = 1; return true; }
  return false;
}

void RunCollapsePass(const dxbc::DecodedShader& shader,
                     const dxbc::Phase& phase, const Cfg& cfg,
                     const std::vector<uint32_t>& defIdTable,
                     const std::vector<TypeDefRec>& defs,
                     const std::vector<TypeUseRec>& uses,
                     const std::vector<StorageBank>& defBanks,
                     Mode mode, PhaseTypeInfo& info,
                     std::vector<uint8_t>& outClaimed) {
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  outClaimed.assign(n, 0);
  info.hasCollapse.assign(n, 0);
  info.collapsedOps.clear();
  if (mode != Mode::Readable || info.hasSubroutines || n < 2) return;

  UseLookup ul(n, uses);
  std::vector<uint8_t> feedsPrecise(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    if (info.MadNeedsPrecise(i) || phase.insts[i].preciseMask != 0) {
      feedsPrecise[i] = 1;
    }
  }
  bool fpChanged = true;
  for (int iter = 0; fpChanged && iter < 16; ++iter) {
    fpChanged = false;
    for (const auto& u : uses) {
      if (!feedsPrecise[u.instIdx]) continue;
      for (uint32_t rd : u.reachingDefs) {
        const uint32_t di = defs[rd].instIdx;
        if (!feedsPrecise[di]) {
          feedsPrecise[di] = 1;
          fpChanged = true;
        }
      }
    }
  }

  CollapseCtx ctx{shader, phase, cfg, defIdTable, defs, uses, defBanks, ul,
                  feedsPrecise, info, outClaimed};

  for (uint32_t idx = n; idx-- > 0;) {
    if (outClaimed[idx]) continue;
    const auto& inst = phase.insts[idx];
    if (!IsDefaultPrec(inst) || inst.numOperands == 0) continue;
    const auto& dst = inst.operands[0];
    if (dst.type != dxbc::OperandType::Temp &&
        dst.type != dxbc::OperandType::Output) {
      continue;
    }
    const uint8_t mask = dst.writeMask & 0xFu;
    if (mask == 0) continue;

    if (TryMatchSmoothstep(ctx, idx, mask)) continue;
    if (TryMatchExpPowLog(ctx, idx, mask)) continue;
    if (TryMatchNormalize(ctx, idx, mask)) continue;
    if (TryMatchLengthDistance(ctx, idx, mask)) continue;
    if (TryMatchMadReflectLerp(ctx, idx, mask)) continue;
    if (TryMatchSign(ctx, idx, mask)) continue;
    if (TryMatchFaceforward(ctx, idx, mask)) continue;
    if (TryMatchStep(ctx, idx, mask)) continue;
    if (TryMatchMaskSelectZero(ctx, idx, mask)) continue;
    TryMatchSaturateClamp(ctx, idx, mask);
  }
}

}  // namespace dxbc2hlsl::analysis
