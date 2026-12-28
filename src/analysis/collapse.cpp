#include "analysis/collapse.h"

#include "analysis/cfg.h"
#include "analysis/types.h"

#include <cstring>
#include <limits>

namespace dxbc2hlsl::analysis {

namespace {

constexpr uint32_t kInvalidId = std::numeric_limits<uint32_t>::max();

inline size_t DefSlot(uint32_t instIdx, uint32_t dstSlot, uint8_t lane) {
  return (static_cast<size_t>(instIdx) << 3) |
         (static_cast<size_t>(dstSlot & 1u) << 2) |
         static_cast<size_t>(lane & 3u);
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
                      uint8_t mask) {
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
    if (a.indices[d].rep != b.indices[d].rep ||
        a.indices[d].rep == dxbc::IndexRep::Relative ||
        a.indices[d].rep == dxbc::IndexRep::Imm32PlusRelative ||
        a.indices[d].imm != b.indices[d].imm) {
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

bool OperandsEqual(const dxbc::Operand& a, const dxbc::Operand& b, uint8_t mask) {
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
  return a.modifier == b.modifier && OperandsSameBase(a, b, mask);
}

bool OperandsOppositeSign(const dxbc::Operand& a, const dxbc::Operand& b,
                          uint8_t mask) {
  if (a.type == dxbc::OperandType::Immediate32 &&
      b.type == dxbc::OperandType::Immediate32) {
    if (a.modifier != b.modifier) return false;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      if ((a.imm32[a.SourceLane(c)] ^ 0x80000000u) != b.imm32[b.SourceLane(c)]) {
        return false;
      }
    }
    return true;
  }
  if (!OperandsSameBase(a, b, mask)) return false;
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
                       uint32_t opIdx, const uint32_t* skipIds = nullptr,
                       uint8_t skipCount = 0) {
  if (opIdx >= srcInst.numOperands) return true;
  const auto& op = srcInst.operands[opIdx];
  if (op.type != dxbc::OperandType::Temp &&
      op.type != dxbc::OperandType::Output &&
      op.type != dxbc::OperandType::IndexableTemp) {
    return false;
  }
  const uint8_t rm = ReadLaneMaskForOperand(op, 0xFu, false);
  for (uint32_t k = startInst + 1; k < endInst; ++k) {
    bool skipped = false;
    for (uint8_t si = 0; si < skipCount; ++si) {
      if (skipIds[si] == k) { skipped = true; break; }
    }
    if (skipped) continue;
    const auto& mid = phase.insts[k];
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
      for (uint8_t c = 0; c < 4; ++c) {
        if ((wm & (1u << c)) != 0 && (rm & (1u << c)) != 0) return true;
      }
    }
  }
  return false;
}

uint32_t SingleMaskLane(uint8_t mask, uint8_t& outLane) {
  uint32_t cnt = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0) {
      outLane = c;
      ++cnt;
    }
  }
  return cnt;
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
                      uint8_t aMask, uint8_t bLaneCount) {
  if (a.modifier != b.modifier || a.type != b.type ||
      a.indexDims != b.indexDims || a.minPrecision != b.minPrecision ||
      a.nonUniform != b.nonUniform ||
      a.type == dxbc::OperandType::Immediate32 ||
      a.type == dxbc::OperandType::Null ||
      a.type == dxbc::OperandType::ImmediateConstantBuffer) {
    return false;
  }
  for (uint8_t d = 0; d < a.indexDims && d < 3; ++d) {
    if (a.indices[d].rep != b.indices[d].rep ||
        a.indices[d].rep == dxbc::IndexRep::Relative ||
        a.indices[d].rep == dxbc::IndexRep::Imm32PlusRelative ||
        a.indices[d].imm != b.indices[d].imm) {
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

struct UseLookup {
  std::vector<std::vector<uint32_t>> instUses;
  explicit UseLookup(uint32_t n, const std::vector<TypeUseRec>& uses)
      : instUses(n) {
    for (uint32_t ui = 0; ui < uses.size(); ++ui) {
      if (!uses[ui].isRelIndex) instUses[uses[ui].instIdx].push_back(ui);
    }
  }
};

bool FindSingleProducer(const dxbc::Phase& phase, const Cfg& cfg,
                        const std::vector<uint32_t>& defIdTable,
                        const std::vector<TypeDefRec>& defs,
                        const std::vector<TypeUseRec>& uses,
                        const UseLookup& ul,
                        const std::vector<uint8_t>& claimed,
                        uint32_t instIdx, uint8_t opIdx, uint8_t readMask,
                        uint32_t expectedUseCount, bool allowBroadcast,
                        bool allowNegMod, uint32_t& outProdIdx) {
  const auto& op = phase.insts[instIdx].operands[opIdx];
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
    for (uint32_t ui : ul.instUses[instIdx]) {
      const auto& u = uses[ui];
      if (u.opIdx != opIdx || u.lane != sl) continue;
      if (u.reachingDefs.size() != 1) return false;
      const uint32_t did = u.reachingDefs[0];
      if (defs[did].useCount != expectedUseCount) return false;
      const uint32_t cand = defs[did].instIdx;
      if (cand >= instIdx || claimed[cand] ||
          cfg.instToBlock[cand] != cfg.instToBlock[instIdx]) {
        return false;
      }
      if (defIdTable[DefSlot(cand, 0, sl)] != did) return false;
      if (first) { prodIdx = cand; first = false; }
      else if (cand != prodIdx) return false;
      foundUse = true;
      break;
    }
    if (!foundUse) return false;
  }
  if (first || prodIdx == kInvalidId) return false;
  if (phase.insts[prodIdx].operands[0].type != dxbc::OperandType::Temp) {
    return false;
  }
  if (!allowBroadcast &&
      MaskForOperandWrite(phase.insts[prodIdx].operands[0]) != readMask) {
    return false;
  }
  if (!IsDefaultPrec(phase.insts[prodIdx])) return false;
  outProdIdx = prodIdx;
  return true;
}

bool SameSingleLaneProd(const dxbc::Phase& phase, const Cfg& cfg,
                        const std::vector<uint32_t>& defIdTable,
                        const std::vector<TypeDefRec>& defs,
                        const std::vector<TypeUseRec>& uses,
                        const UseLookup& ul,
                        const std::vector<uint8_t>& claimed,
                        uint32_t instIdx, uint8_t opIdx,
                        uint32_t expectedUseCount, bool allowNegMod,
                        uint32_t& outProdIdx) {
  const auto& op = phase.insts[instIdx].operands[opIdx];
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
  if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, claimed,
                          instIdx, opIdx, static_cast<uint8_t>(1u << sl),
                          expectedUseCount, true, allowNegMod, prod)) {
    return false;
  }
  uint8_t prodLane = 0;
  if (SingleMaskLane(MaskForOperandWrite(phase.insts[prod].operands[0]),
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

}  // namespace

void RunCollapsePass(const dxbc::Phase& phase, const Cfg& cfg,
                     const std::vector<uint32_t>& defIdTable,
                     const std::vector<TypeDefRec>& defs,
                     const std::vector<TypeUseRec>& uses,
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
        if (!feedsPrecise[di]) { feedsPrecise[di] = 1; fpChanged = true; }
      }
    }
  }

  auto commit = [&](uint32_t sinkIdx, CollapsedOp cop) {
    outClaimed[sinkIdx] = 1;
    for (uint8_t i = 0; i < cop.consumedCount; ++i) {
      const uint32_t ci = cop.consumedInsts[i];
      outClaimed[ci] = 1;
      info.fusedDefSkip[ci] = 1;
    }
    info.hasCollapse[sinkIdx] = 1;
    info.collapsedOps[sinkIdx] = cop;
  };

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

    // 1. Smoothstep (7-op FXC pattern)
    if (inst.opcode == dxbc::Opcode::Mul && !inst.saturate) {
      for (int swap = 0; swap < 2; ++swap) {
        const uint8_t t2Op = swap == 0 ? 1 : 2;
        const uint8_t hOp = swap == 0 ? 2 : 1;
        uint32_t t2Idx = 0, hIdx = 0;
        if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                idx, t2Op, mask, 1, false, false, t2Idx) ||
            !FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                idx, hOp, mask, 1, false, false, hIdx)) {
          continue;
        }
        const auto& t2I = phase.insts[t2Idx];
        const auto& hI = phase.insts[hIdx];
        if (t2I.opcode != dxbc::Opcode::Mul || t2I.saturate ||
            hI.opcode != dxbc::Opcode::Mad || hI.saturate) continue;
        if (!OperandsEqual(t2I.operands[1], t2I.operands[2], mask)) continue;
        if (!IsImmScalarBits(hI.operands[3], mask, 0x40400000u)) continue;
        uint8_t hTOp = 0;
        if (IsImmScalarBits(hI.operands[2], mask, 0xC0000000u)) hTOp = 1;
        else if (IsImmScalarBits(hI.operands[1], mask, 0xC0000000u)) hTOp = 2;
        else continue;
        if (!OperandsEqual(hI.operands[hTOp], t2I.operands[1], mask)) continue;
        uint32_t tIdx = 0;
        if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                hIdx, hTOp, mask, 3, false, false, tIdx)) continue;
        const auto& tI = phase.insts[tIdx];
        if (tI.opcode != dxbc::Opcode::Mul || !tI.saturate) continue;
        bool matched = false;
        for (int ts = 0; ts < 2 && !matched; ++ts) {
          uint32_t invIdx = 0, numIdx = 0, dIdx = 0;
          if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  tIdx, ts == 0 ? 1 : 2, mask, 1, false, false, invIdx) ||
              !FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  tIdx, ts == 0 ? 2 : 1, mask, 1, false, false, numIdx)) continue;
          const auto& invI = phase.insts[invIdx];
          const auto& numI = phase.insts[numIdx];
          if (invI.opcode != dxbc::Opcode::Div || invI.saturate ||
              !IsImmScalarBits(invI.operands[1], mask, 0x3F800000u)) continue;
          if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  invIdx, 2, mask, 1, false, false, dIdx)) continue;
          const auto& dI = phase.insts[dIdx];
          uint8_t dNeg = 0, dPos = 0, nNeg = 0, nPos = 0;
          if (!CheckAddSubOperands(dI, dNeg, dPos) ||
              !CheckAddSubOperands(numI, nNeg, nPos)) continue;
          if (!OperandsEqual(dI.operands[dNeg], numI.operands[nNeg], mask)) continue;
          const uint32_t skip[6] = {dIdx, invIdx, numIdx, tIdx, hIdx, t2Idx};
          if (HasClobberBetween(phase, dIdx, idx, dI, dNeg, skip, 6) ||
              HasClobberBetween(phase, dIdx, idx, dI, dPos, skip, 6) ||
              HasClobberBetween(phase, numIdx, idx, numI, nPos, skip, 6)) continue;
          CollapsedOp cop;
          cop.kind = CollapseKind::Smoothstep;
          cop.valueType = static_cast<uint8_t>(ValueType::Float32);
          cop.argCount = 3;
          cop.args[0] = {dIdx, dNeg, mask, false, true};
          cop.args[1] = {dIdx, dPos, mask, false, false};
          cop.args[2] = {numIdx, nPos, mask, false, false};
          std::memcpy(cop.consumedInsts, skip, sizeof(skip));
          cop.consumedCount = 6;
          commit(idx, cop);
          matched = true;
        }
        if (matched) break;
      }
      if (outClaimed[idx]) continue;
    }

    // 2. Pow (3-op): log t1, a; mul t2, t1, b; exp dst, t2 (supports in-place!)
    if (inst.opcode == dxbc::Opcode::Exp) {
      uint32_t mulIdx = 0;
      if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                             idx, 1, mask, 1, false, false, mulIdx)) {
        const auto& mulI = phase.insts[mulIdx];
        if (mulI.opcode == dxbc::Opcode::Mul && !mulI.saturate) {
          for (int swap = 0; swap < 2; ++swap) {
            const uint8_t lOp = swap == 0 ? 1 : 2;
            const uint8_t bOp = swap == 0 ? 2 : 1;
            uint32_t logIdx = 0;
            if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                    mulIdx, lOp, mask, 1, false, false, logIdx)) continue;
            const auto& logI = phase.insts[logIdx];
            if (logI.opcode != dxbc::Opcode::Log || logI.saturate) continue;
            const uint32_t skip[2] = {logIdx, mulIdx};
            if (HasClobberBetween(phase, logIdx, idx, logI, 1, skip, 2) ||
                HasClobberBetween(phase, mulIdx, idx, mulI, bOp, skip, 2)) continue;
            CollapsedOp cop;
            cop.kind = CollapseKind::Pow;
            cop.valueType = static_cast<uint8_t>(ValueType::Float32);
            cop.argCount = 2;
            cop.args[0] = {logIdx, 1, mask, false, false};
            cop.args[1] = {mulIdx, bOp, mask, false, false};
            cop.consumedInsts[0] = logIdx;
            cop.consumedInsts[1] = mulIdx;
            cop.consumedCount = 2;
            commit(idx, cop);
            break;
          }
        }
      }
      if (outClaimed[idx]) continue;

      // 2b. Exp (2-op): mul t, x, 0x3FB8AA3Bu (log2(e)); exp dst, t
      uint32_t emulIdx = 0;
      if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                             idx, 1, mask, 1, false, false, emulIdx)) {
        const auto& emulI = phase.insts[emulIdx];
        if (emulI.opcode == dxbc::Opcode::Mul && !emulI.saturate) {
          uint8_t xOp = 0;
          if (IsImmScalarBits(emulI.operands[2], mask, 0x3FB8AA3Bu)) xOp = 1;
          else if (IsImmScalarBits(emulI.operands[1], mask, 0x3FB8AA3Bu)) xOp = 2;
          if (xOp != 0) {
            const uint32_t skip[1] = {emulIdx};
            if (!HasClobberBetween(phase, emulIdx, idx, emulI, xOp, skip, 1)) {
              CollapsedOp cop;
              cop.kind = CollapseKind::Exp;
              cop.valueType = static_cast<uint8_t>(ValueType::Float32);
              cop.argCount = 1;
              cop.args[0] = {emulIdx, xOp, mask, false, false};
              cop.consumedInsts[0] = emulIdx;
              cop.consumedCount = 1;
              commit(idx, cop);
            }
          }
        }
      }
      if (outClaimed[idx]) continue;
    }

    // 2c. Log (2-op): log t, x; mul dst, t, 0x3F317218u (ln(2))
    if (inst.opcode == dxbc::Opcode::Mul) {
      uint8_t tOp = 0;
      if (IsImmScalarBits(inst.operands[2], mask, 0x3F317218u)) tOp = 1;
      else if (IsImmScalarBits(inst.operands[1], mask, 0x3F317218u)) tOp = 2;
      if (tOp != 0) {
        uint32_t logIdx = 0;
        if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                               idx, tOp, mask, 1, false, false, logIdx)) {
          const auto& logI = phase.insts[logIdx];
          const uint32_t skip[1] = {logIdx};
          if (logI.opcode == dxbc::Opcode::Log && !logI.saturate &&
              !HasClobberBetween(phase, logIdx, idx, logI, 1, skip, 1)) {
            CollapsedOp cop;
            cop.kind = CollapseKind::Log;
            cop.valueType = static_cast<uint8_t>(ValueType::Float32);
            cop.argCount = 1;
            cop.args[0] = {logIdx, 1, mask, false, false};
            cop.consumedInsts[0] = logIdx;
            cop.consumedCount = 1;
            commit(idx, cop);
          }
        }
      }
      if (outClaimed[idx]) continue;
    }

    // 3. Normalize (3-op): dpN t1.s, v, v; rsq t2.s, t1.s; mul dst, t2.s, v
    if (inst.opcode == dxbc::Opcode::Mul) {
      uint8_t dummyLane = 0;
      const uint32_t cnt = SingleMaskLane(mask, dummyLane);
      if (cnt >= 2 && cnt <= 4) {
        for (int swap = 0; swap < 2; ++swap) {
          const uint8_t rsqOp = swap == 0 ? 1 : 2;
          const uint8_t vOp = swap == 0 ? 2 : 1;
          uint32_t rsqIdx = 0, dpIdx = 0;
          if (!SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  idx, rsqOp, 1, false, rsqIdx)) continue;
          const auto& rsqI = phase.insts[rsqIdx];
          if (rsqI.opcode != dxbc::Opcode::Rsq || rsqI.saturate) continue;
          if (!SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  rsqIdx, 1, 1, false, dpIdx)) continue;
          const auto& dpI = phase.insts[dpIdx];
          const uint8_t dim = DpDim(dpI.opcode);
          if (dim != cnt || dpI.saturate) continue;
          const uint8_t dpMask = static_cast<uint8_t>((1u << dim) - 1u);
          if (!OperandsEqual(dpI.operands[1], dpI.operands[2], dpMask)) continue;
          if (!SameBaseVecLanes(inst.operands[vOp], dpI.operands[1], mask, dim)) continue;
          if (HasClobberBetween(phase, dpIdx, idx, inst, vOp)) continue;
          CollapsedOp cop;
          cop.kind = CollapseKind::Normalize;
          cop.valueType = static_cast<uint8_t>(ValueType::Float32);
          cop.argCount = 1;
          cop.args[0] = {idx, vOp, mask, false, false};
          cop.consumedInsts[0] = dpIdx;
          cop.consumedInsts[1] = rsqIdx;
          cop.consumedCount = 2;
          commit(idx, cop);
          break;
        }
      }
      if (outClaimed[idx]) continue;
    }

    // 4. Length / Distance (2-op or 3-op)
    if (inst.opcode == dxbc::Opcode::Sqrt) {
      uint32_t dpIdx = 0;
      if (SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                             idx, 1, 1, false, dpIdx)) {
        const auto& dpI = phase.insts[dpIdx];
        const uint8_t dim = DpDim(dpI.opcode);
        if (dim >= 2 && !dpI.saturate) {
          const uint8_t dpMask = static_cast<uint8_t>((1u << dim) - 1u);
          if (OperandsEqual(dpI.operands[1], dpI.operands[2], dpMask)) {
            uint32_t addIdx = 0;
            if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                   dpIdx, 1, dpMask, 2, false, false, addIdx)) {
              const auto& addI = phase.insts[addIdx];
              uint8_t aNeg = 0, aPos = 0;
              const uint32_t skip[2] = {addIdx, dpIdx};
              if (CheckAddSubOperands(addI, aNeg, aPos) &&
                  !HasClobberBetween(phase, addIdx, idx, addI, aNeg, skip, 2) &&
                  !HasClobberBetween(phase, addIdx, idx, addI, aPos, skip, 2)) {
                CollapsedOp cop;
                cop.kind = CollapseKind::Distance;
                cop.valueType = static_cast<uint8_t>(ValueType::Float32);
                cop.argCount = 2;
                cop.args[0] = {addIdx, aPos, dpMask, false, false};
                cop.args[1] = {addIdx, aNeg, dpMask, false, true};
                cop.consumedInsts[0] = addIdx;
                cop.consumedInsts[1] = dpIdx;
                cop.consumedCount = 2;
                commit(idx, cop);
              }
            }
            const uint32_t skip1[1] = {dpIdx};
            if (!outClaimed[idx] &&
                !HasClobberBetween(phase, dpIdx, idx, dpI, 1, skip1, 1)) {
              CollapsedOp cop;
              cop.kind = CollapseKind::Length;
              cop.valueType = static_cast<uint8_t>(ValueType::Float32);
              cop.argCount = 1;
              cop.args[0] = {dpIdx, 1, dpMask, false, false};
              cop.consumedInsts[0] = dpIdx;
              cop.consumedCount = 1;
              commit(idx, cop);
            }
          }
        }
      }
      if (outClaimed[idx]) continue;
    }

  // Note: `cross(a, b)` is intentionally NOT collapsed because FXC lowers
  // non-precise cross() without preserving mul->mad [precise] semantics, and
  // lowers precise cross() to mul+mul+add (not mul+mad), risking 1-2 ULP drift.

  // 5. Mad collapses (Reflect, Lerp) — only when !feedsPrecise[idx]
    if (inst.opcode == dxbc::Opcode::Mad && !feedsPrecise[idx]) {
      // 5b. Reflect (3-op): dpN t.s, i, n; add t2.s, t.s, t.s; mad dst, n, -t2.s, i
      {
        uint8_t dummyLane = 0;
        const uint32_t cnt = SingleMaskLane(mask, dummyLane);
        if (cnt >= 2 && cnt <= 4) {
          for (int swap = 0; swap < 2; ++swap) {
            const uint8_t tOp = swap == 0 ? 2 : 1;
            const uint8_t nOp = swap == 0 ? 1 : 2;
            const bool tNeg = (inst.operands[tOp].modifier == dxbc::OperandModifier::Neg);
            const bool nNeg = (inst.operands[nOp].modifier == dxbc::OperandModifier::Neg);
            if (tNeg == nNeg) continue;
            uint32_t addIdx = 0, dpIdx = 0;
            if (!SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                    idx, tOp, 1, tNeg, addIdx)) continue;
            const auto& addI = phase.insts[addIdx];
            const bool isDouble =
                (addI.opcode == dxbc::Opcode::Add && !addI.saturate &&
                 OperandsEqual(addI.operands[1], addI.operands[2],
                               MaskForOperandWrite(addI.operands[0]))) ||
                (addI.opcode == dxbc::Opcode::Mul && !addI.saturate &&
                 (IsImmScalarBits(addI.operands[2], MaskForOperandWrite(addI.operands[0]), 0x40000000u) ||
                  IsImmScalarBits(addI.operands[1], MaskForOperandWrite(addI.operands[0]), 0x40000000u)));
            if (!isDouble) continue;
            const uint8_t dOpInAdd =
                (addI.opcode == dxbc::Opcode::Add) ? 1
                : IsImmScalarBits(addI.operands[2], MaskForOperandWrite(addI.operands[0]), 0x40000000u) ? 1 : 2;
            if (!SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                    addIdx, dOpInAdd,
                                    addI.opcode == dxbc::Opcode::Add ? 2 : 1,
                                    false, dpIdx)) continue;
            const auto& dpI = phase.insts[dpIdx];
            const uint8_t dim = DpDim(dpI.opcode);
            if (dim != cnt || dpI.saturate) continue;
            // Match (i, n) in either order against mad's (op3, nOp with stripped Neg).
            dxbc::Operand madN = inst.operands[nOp];
            if (nNeg) madN.modifier = dxbc::OperandModifier::None;
            const bool m1 = SameBaseVecLanes(inst.operands[3], dpI.operands[1], mask, dim) &&
                            SameBaseVecLanes(madN, dpI.operands[2], mask, dim);
            const bool m2 = SameBaseVecLanes(inst.operands[3], dpI.operands[2], mask, dim) &&
                            SameBaseVecLanes(madN, dpI.operands[1], mask, dim);
            if (!m1 && !m2) continue;
            if (HasClobberBetween(phase, dpIdx, idx, inst, nOp) ||
                HasClobberBetween(phase, dpIdx, idx, inst, 3)) continue;
            CollapsedOp cop;
            cop.kind = CollapseKind::Reflect;
            cop.valueType = static_cast<uint8_t>(ValueType::Float32);
            cop.argCount = 2;
            cop.args[0] = {idx, 3, mask, false, false};           // i
            cop.args[1] = {idx, nOp, mask, false, nNeg};          // n (un-negated)
            cop.consumedInsts[0] = dpIdx;
            cop.consumedInsts[1] = addIdx;
            cop.consumedCount = 2;
            commit(idx, cop);
            break;
          }
        }
      }
      if (outClaimed[idx]) continue;

      // 5c. Lerp (2-op): add t, -a, b; mad dst, w, t, a
      for (int swap = 0; swap < 2; ++swap) {
        const uint8_t tOp = swap == 0 ? 2 : 1;
        const uint8_t wOp = swap == 0 ? 1 : 2;
        uint32_t addIdx = 0;
        if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                idx, tOp, mask, 1, false, false, addIdx)) continue;
        const auto& addI = phase.insts[addIdx];
        if (addI.opcode != dxbc::Opcode::Add || addI.saturate) continue;
        uint8_t bOp = 0;
        if (OperandsOppositeSign(addI.operands[1], inst.operands[3], mask)) bOp = 2;
        else if (OperandsOppositeSign(addI.operands[2], inst.operands[3], mask)) bOp = 1;
        else continue;
        const uint32_t skip[1] = {addIdx};
        if (HasClobberBetween(phase, addIdx, idx, addI, bOp, skip, 1)) continue;
        CollapsedOp cop;
        cop.kind = CollapseKind::Lerp;
        cop.valueType = static_cast<uint8_t>(ValueType::Float32);
        cop.argCount = 3;
        cop.args[0] = {idx, 3, mask, false, false};
        cop.args[1] = {addIdx, bOp, mask, false, false};
        cop.args[2] = {idx, wOp, mask, false, false};
        cop.consumedInsts[0] = addIdx;
        cop.consumedCount = 1;
        commit(idx, cop);
        break;
      }
      if (outClaimed[idx]) continue;
    }

    // 6. Sign (4-op): lt t0, 0.0, x; lt t1, x, 0.0; iadd t2, -t0, t1; itof dst, t2
    if (inst.opcode == dxbc::Opcode::ItoF) {
      uint32_t iaddIdx = 0;
      if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                             idx, 1, mask, 1, false, false, iaddIdx)) {
        const auto& ia = phase.insts[iaddIdx];
        if (ia.opcode == dxbc::Opcode::IAdd) {
          uint8_t negOp = 0, posOp = 0;
          if (ia.operands[1].modifier == dxbc::OperandModifier::Neg &&
              ia.operands[2].modifier == dxbc::OperandModifier::None) {
            negOp = 1; posOp = 2;
          } else if (ia.operands[2].modifier == dxbc::OperandModifier::Neg &&
                     ia.operands[1].modifier == dxbc::OperandModifier::None) {
            negOp = 2; posOp = 1;
          }
          uint32_t ltPosIdx = 0, ltNegIdx = 0;
          if (negOp != 0 &&
              FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                 iaddIdx, negOp, mask, 1, false, true, ltPosIdx) &&
              FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                 iaddIdx, posOp, mask, 1, false, false, ltNegIdx)) {
            const auto& lp = phase.insts[ltPosIdx];
            const auto& ln = phase.insts[ltNegIdx];
            if (lp.opcode == dxbc::Opcode::Lt && ln.opcode == dxbc::Opcode::Lt &&
                IsImmScalarBits(lp.operands[1], mask, 0u) &&
                IsImmScalarBits(ln.operands[2], mask, 0u) &&
                OperandsEqual(lp.operands[2], ln.operands[1], mask)) {
              const uint32_t skip[3] = {ltPosIdx, ltNegIdx, iaddIdx};
              if (!HasClobberBetween(phase, ltPosIdx, idx, lp, 2, skip, 3)) {
                CollapsedOp cop;
                cop.kind = CollapseKind::Sign;
                cop.valueType = static_cast<uint8_t>(ValueType::Float32);
                cop.argCount = 1;
                cop.args[0] = {ltPosIdx, 2, mask, false, false};
                std::memcpy(cop.consumedInsts, skip, sizeof(skip));
                cop.consumedCount = 3;
                commit(idx, cop);
              }
            }
          }
        }
      }
      if (outClaimed[idx]) continue;
    }

    // 7. Faceforward (3-op): dpN t.s, i, ng; ge t2.s, t.s, 0.0; movc dst, t2.s, -n, n
    if (inst.opcode == dxbc::Opcode::MovC) {
      uint8_t dummyLane = 0;
      const uint32_t cnt = SingleMaskLane(mask, dummyLane);
      if (cnt >= 2 && cnt <= 4 &&
          IsNegMod(inst.operands[2].modifier) &&
          !IsNegMod(inst.operands[3].modifier) &&
          OperandsOppositeSign(inst.operands[2], inst.operands[3], mask)) {
        uint32_t geIdx = 0, dpIdx = 0;
        if (SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                               idx, 1, 1, false, geIdx)) {
          const auto& geI = phase.insts[geIdx];
          if (geI.opcode == dxbc::Opcode::Ge &&
              IsImmScalarBits(geI.operands[2], MaskForOperandWrite(geI.operands[0]), 0u) &&
              SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                 geIdx, 1, 1, false, dpIdx)) {
            const auto& dpI = phase.insts[dpIdx];
            const uint8_t dim = DpDim(dpI.opcode);
            if (dim == cnt && !dpI.saturate) {
              const uint8_t dpMask = static_cast<uint8_t>((1u << dim) - 1u);
              const uint32_t skip[2] = {dpIdx, geIdx};
              if (!HasClobberBetween(phase, dpIdx, idx, dpI, 1, skip, 2) &&
                  !HasClobberBetween(phase, dpIdx, idx, dpI, 2, skip, 2)) {
                CollapsedOp cop;
                cop.kind = CollapseKind::Faceforward;
                cop.valueType = static_cast<uint8_t>(ValueType::Float32);
                cop.argCount = 3;
                cop.args[0] = {idx, 3, mask, false, false};    // n
                cop.args[1] = {dpIdx, 1, dpMask, false, false}; // i
                cop.args[2] = {dpIdx, 2, dpMask, false, false}; // ng
                cop.consumedInsts[0] = dpIdx;
                cop.consumedInsts[1] = geIdx;
                cop.consumedCount = 2;
                commit(idx, cop);
              }
            }
          }
        }
      }
      if (outClaimed[idx]) continue;
    }

    // 8. Step (2-op): ge t, x, edge; and dst, t, 0x3f800000u
    if (inst.opcode == dxbc::Opcode::And) {
      uint8_t tOp = 0;
      if (IsImmScalarBits(inst.operands[2], mask, 0x3F800000u)) tOp = 1;
      else if (IsImmScalarBits(inst.operands[1], mask, 0x3F800000u)) tOp = 2;
      if (tOp != 0) {
        uint32_t geIdx = 0;
        if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                               idx, tOp, mask, 1, false, false, geIdx)) {
          const auto& geI = phase.insts[geIdx];
          const uint32_t skip[1] = {geIdx};
          if (geI.opcode == dxbc::Opcode::Ge &&
              !HasClobberBetween(phase, geIdx, idx, geI, 1, skip, 1) &&
              !HasClobberBetween(phase, geIdx, idx, geI, 2, skip, 1)) {
            CollapsedOp cop;
            cop.kind = CollapseKind::Step;
            cop.valueType = static_cast<uint8_t>(ValueType::Float32);
            cop.argCount = 2;
            cop.args[0] = {geIdx, 2, mask, false, false};
            cop.args[1] = {geIdx, 1, mask, false, false};
            cop.consumedInsts[0] = geIdx;
            cop.consumedCount = 1;
            commit(idx, cop);
          }
        }
      }
      if (outClaimed[idx]) continue;
    }

    // 9. Saturate / Clamp (2-op, NaN-exact order!)
    if (inst.opcode == dxbc::Opcode::Min ||
        inst.opcode == dxbc::Opcode::IMin ||
        inst.opcode == dxbc::Opcode::UMin) {
      const dxbc::Opcode wantMax =
          inst.opcode == dxbc::Opcode::Min ? dxbc::Opcode::Max
          : inst.opcode == dxbc::Opcode::IMin ? dxbc::Opcode::IMax
                                              : dxbc::Opcode::UMax;
      const ValueType vt =
          inst.opcode == dxbc::Opcode::Min ? ValueType::Float32
          : inst.opcode == dxbc::Opcode::IMin ? ValueType::Sint32
                                              : ValueType::Uint32;
      for (int swap = 0; swap < 2; ++swap) {
        const uint8_t mOp = swap == 0 ? 1 : 2;
        const uint8_t hiOp = swap == 0 ? 2 : 1;
        uint32_t mxIdx = 0;
        if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                idx, mOp, mask, 1, false, false, mxIdx)) continue;
        const auto& mxI = phase.insts[mxIdx];
        if (mxI.opcode != wantMax || mxI.saturate) continue;
        uint8_t loOp = 2, xOp = 1;
        const bool isHiOne = (vt == ValueType::Float32 &&
                              IsImmScalarBits(inst.operands[hiOp], mask, 0x3F800000u));
        bool isSat = false;
        if (isHiOne && IsImmScalarBits(mxI.operands[2], mask, 0u)) {
          isSat = true; xOp = 1; loOp = 2;
        } else if (isHiOne && IsImmScalarBits(mxI.operands[1], mask, 0u)) {
          isSat = true; xOp = 2; loOp = 1;
        }
        const uint32_t skip[1] = {mxIdx};
        if (HasClobberBetween(phase, mxIdx, idx, mxI, xOp, skip, 1) ||
            (!isSat && HasClobberBetween(phase, mxIdx, idx, mxI, loOp, skip, 1))) {
          continue;
        }
        CollapsedOp cop;
        cop.kind = isSat ? CollapseKind::Saturate : CollapseKind::Clamp;
        cop.valueType = static_cast<uint8_t>(vt);
        if (isSat) {
          cop.argCount = 1;
          cop.args[0] = {mxIdx, xOp, mask, false, false};
        } else {
          cop.argCount = 3;
          cop.args[0] = {mxIdx, xOp, mask, false, false};
          cop.args[1] = {mxIdx, loOp, mask, false, false};
          cop.args[2] = {idx, hiOp, mask, false, false};
        }
        cop.consumedInsts[0] = mxIdx;
        cop.consumedCount = 1;
        commit(idx, cop);
        break;
      }
    }
  }
}

}  // namespace dxbc2hlsl::analysis
