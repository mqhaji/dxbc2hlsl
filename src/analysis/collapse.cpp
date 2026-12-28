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
  if (a.type == dxbc::OperandType::Immediate32) {
    return false;  // handled separately where needed
  }
  if (a.type == dxbc::OperandType::Null ||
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
      const uint32_t ba = a.imm32[a.SourceLane(c)];
      const uint32_t bb = b.imm32[b.SourceLane(c)];
      if ((ba ^ 0x80000000u) != bb) return false;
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

bool HasClobberBetween(const dxbc::Phase& phase, uint32_t startInst,
                       uint32_t endInst, const dxbc::Instruction& srcInst,
                       uint32_t opIdx) {
  if (opIdx >= srcInst.numOperands) return true;
  const auto& op = srcInst.operands[opIdx];
  if (op.type != dxbc::OperandType::Temp &&
      op.type != dxbc::OperandType::Output &&
      op.type != dxbc::OperandType::IndexableTemp) {
    return false;
  }
  const uint8_t rm = ReadLaneMaskForOperand(op, 0xFu, false);
  for (uint32_t k = startInst + 1; k < endInst; ++k) {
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

struct UseLookup {
  // Maps (instIdx, opIdx, lane) -> reaching def id (only if single reaching def)
  // Built cleanly for fast O(1) lookups during collapse matching.
  std::vector<std::vector<uint32_t>> instUses;
  explicit UseLookup(uint32_t n, const std::vector<TypeUseRec>& uses)
      : instUses(n) {
    for (uint32_t ui = 0; ui < uses.size(); ++ui) {
      if (!uses[ui].isRelIndex) instUses[uses[ui].instIdx].push_back(ui);
    }
  }
};

// Finds the single producer instruction defining every active lane of (instIdx, opIdx).
// Returns true if ALL active lanes trace to the exact same unclaimed producer instruction
// in the same basic block, with expected useCount per lane.
bool FindSingleProducer(const dxbc::Phase& phase, const Cfg& cfg,
                        const std::vector<uint32_t>& defIdTable,
                        const std::vector<TypeDefRec>& defs,
                        const std::vector<TypeUseRec>& uses,
                        const UseLookup& ul,
                        const std::vector<uint8_t>& claimed,
                        uint32_t instIdx, uint8_t opIdx, uint8_t readMask,
                        uint32_t expectedUseCount, bool allowBroadcast,
                        uint32_t& outProdIdx) {
  const auto& op = phase.insts[instIdx].operands[opIdx];
  if (op.type != dxbc::OperandType::Temp ||
      op.modifier != dxbc::OperandModifier::None) {
    return false;
  }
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
  if (phase.insts[prodIdx].operands[0].type != dxbc::OperandType::Temp) {
    return false;
  }
  if (MaskForOperandWrite(phase.insts[prodIdx].operands[0]) !=
      (allowBroadcast ? MaskForOperandWrite(phase.insts[prodIdx].operands[0]) : readMask)) {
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
                        uint32_t expectedUseCount, uint32_t& outProdIdx) {
  const auto& op = phase.insts[instIdx].operands[opIdx];
  if (op.type != dxbc::OperandType::Temp ||
      op.modifier != dxbc::OperandModifier::None) {
    return false;
  }
  const uint8_t sl = op.SourceLane(0);
  // Ensure all lanes read the same scalar lane (Select1 or uniform swizzle).
  for (uint8_t c = 1; c < 4; ++c) {
    if (op.selMode == dxbc::OperandSelectionMode::Swizzle &&
        op.SourceLane(c) != sl) {
      return false;
    }
  }
  uint32_t prod = kInvalidId;
  if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, claimed,
                          instIdx, opIdx, static_cast<uint8_t>(1u << sl),
                          expectedUseCount, true, prod)) {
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

bool CheckAddSubOperands(const dxbc::Instruction& addInst, uint8_t mask,
                         uint8_t& outNegIdx, uint8_t& outPosIdx) {
  if (addInst.opcode != dxbc::Opcode::Add || addInst.saturate ||
      !IsDefaultPrec(addInst)) {
    return false;
  }
  const auto& s1 = addInst.operands[1];
  const auto& s2 = addInst.operands[2];
  const bool n1 = (s1.modifier == dxbc::OperandModifier::Neg ||
                   s1.modifier == dxbc::OperandModifier::AbsNeg);
  const bool n2 = (s2.modifier == dxbc::OperandModifier::Neg ||
                   s2.modifier == dxbc::OperandModifier::AbsNeg);
  if (n1 && !n2) { outNegIdx = 1; outPosIdx = 2; return true; }
  if (n2 && !n1) { outNegIdx = 2; outPosIdx = 1; return true; }
  (void)mask;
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
  // Propagate `precise` backwards across Temp uses so we never collapse a
  // `mad` into `lerp(...)` when FXC would back-propagate [precise] and split
  // `mad` into separate `mul; add` rounding!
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

  // Scan backwards so outer sinks claim chains before inner intermediates.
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

    // 1. Smoothstep (7-op FXC pattern):
    //    add d, -e0, e1; div inv, 1.0, d; add num, -e0, x;
    //    mul_sat t, inv, num; mad h, t, -2.0, 3.0; mul t2, t, t; mul dst, t2, h
    if (inst.opcode == dxbc::Opcode::Mul && !inst.saturate) {
      for (int swap = 0; swap < 2; ++swap) {
        const uint8_t t2Op = swap == 0 ? 1 : 2;
        const uint8_t hOp = swap == 0 ? 2 : 1;
        uint32_t t2Idx = 0, hIdx = 0;
        if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                idx, t2Op, mask, 1, false, t2Idx) ||
            !FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                idx, hOp, mask, 1, false, hIdx)) {
          continue;
        }
        const auto& t2I = phase.insts[t2Idx];
        const auto& hI = phase.insts[hIdx];
        if (t2I.opcode != dxbc::Opcode::Mul || t2I.saturate ||
            hI.opcode != dxbc::Opcode::Mad || hI.saturate) {
          continue;
        }
        if (!OperandsEqual(t2I.operands[1], t2I.operands[2], mask)) continue;
        // h = mad(t, -2.0, 3.0) or mad(-2.0, t, 3.0)
        if (!IsImmScalarBits(hI.operands[3], mask, 0x40400000u)) continue;  // 3.0f
        uint8_t hTOp = 0;
        if (IsImmScalarBits(hI.operands[2], mask, 0xC0000000u)) hTOp = 1;       // -2.0f
        else if (IsImmScalarBits(hI.operands[1], mask, 0xC0000000u)) hTOp = 2;
        else continue;
        if (!OperandsEqual(hI.operands[hTOp], t2I.operands[1], mask)) continue;
        // t has useCount == 3 (twice in t2, once in h)
        uint32_t tIdx = 0;
        if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                hIdx, hTOp, mask, 3, false, tIdx)) {
          continue;
        }
        const auto& tI = phase.insts[tIdx];
        if (tI.opcode != dxbc::Opcode::Mul || !tI.saturate) continue;
        uint32_t invIdx = 0, numIdx = 0;
        bool matched = false;
        for (int ts = 0; ts < 2 && !matched; ++ts) {
          const uint8_t iOp = ts == 0 ? 1 : 2;
          const uint8_t nOp = ts == 0 ? 2 : 1;
          if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  tIdx, iOp, mask, 1, false, invIdx) ||
              !FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  tIdx, nOp, mask, 1, false, numIdx)) {
            continue;
          }
          const auto& invI = phase.insts[invIdx];
          const auto& numI = phase.insts[numIdx];
          if (invI.opcode != dxbc::Opcode::Div || invI.saturate ||
              !IsImmScalarBits(invI.operands[1], mask, 0x3F800000u)) {
            continue;
          }
          uint32_t dIdx = 0;
          if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  invIdx, 2, mask, 1, false, dIdx)) {
            continue;
          }
          const auto& dI = phase.insts[dIdx];
          uint8_t dNeg = 0, dPos = 0, nNeg = 0, nPos = 0;
          if (!CheckAddSubOperands(dI, mask, dNeg, dPos) ||
              !CheckAddSubOperands(numI, mask, nNeg, nPos)) {
            continue;
          }
          if (!OperandsEqual(dI.operands[dNeg], numI.operands[nNeg], mask)) continue;
          if (HasClobberBetween(phase, dIdx, idx, dI, dNeg) ||
              HasClobberBetween(phase, dIdx, idx, dI, dPos) ||
              HasClobberBetween(phase, numIdx, idx, numI, nPos)) {
            continue;
          }
          CollapsedOp cop;
          cop.kind = CollapseKind::Smoothstep;
          cop.valueType = static_cast<uint8_t>(ValueType::Float32);
          cop.argCount = 3;
          // Use un-negated form by flipping e0 if e0 came from the negated operand.
          cop.args[0] = {dIdx, dNeg, mask, false, true};
          cop.args[1] = {dIdx, dPos, mask, false, false};
          cop.args[2] = {numIdx, nPos, mask, false, false};
          cop.consumedInsts[0] = dIdx;
          cop.consumedInsts[1] = invIdx;
          cop.consumedInsts[2] = numIdx;
          cop.consumedInsts[3] = tIdx;
          cop.consumedInsts[4] = hIdx;
          cop.consumedInsts[5] = t2Idx;
          cop.consumedCount = 6;
          commit(idx, cop);
          matched = true;
        }
        if (matched) break;
      }
      if (outClaimed[idx]) continue;
    }

    // 2. Pow (3-op): log t1, a; mul t2, t1, b; exp dst, t2
    if (inst.opcode == dxbc::Opcode::Exp) {
      uint32_t mulIdx = 0;
      if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                             idx, 1, mask, 1, false, mulIdx)) {
        const auto& mulI = phase.insts[mulIdx];
        if (mulI.opcode == dxbc::Opcode::Mul && !mulI.saturate) {
          for (int swap = 0; swap < 2; ++swap) {
            const uint8_t lOp = swap == 0 ? 1 : 2;
            const uint8_t bOp = swap == 0 ? 2 : 1;
            uint32_t logIdx = 0;
            if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                    mulIdx, lOp, mask, 1, false, logIdx)) {
              continue;
            }
            const auto& logI = phase.insts[logIdx];
            if (logI.opcode != dxbc::Opcode::Log || logI.saturate) continue;
            if (HasClobberBetween(phase, logIdx, idx, logI, 1) ||
                HasClobberBetween(phase, mulIdx, idx, mulI, bOp)) {
              continue;
            }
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
    }

    // 3. Normalize (3-op): dpN t1.s, v, v; rsq t2.s, t1.s; mul dst, t2.s, v
    if (inst.opcode == dxbc::Opcode::Mul) {
      uint8_t dummyLane = 0;
      const uint32_t cnt = SingleMaskLane(mask, dummyLane);
      if (cnt >= 2 && cnt <= 4) {
        for (int swap = 0; swap < 2; ++swap) {
          const uint8_t rsqOp = swap == 0 ? 1 : 2;
          const uint8_t vOp = swap == 0 ? 2 : 1;
          uint32_t rsqIdx = 0;
          if (!SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  idx, rsqOp, 1, rsqIdx)) {
            continue;
          }
          const auto& rsqI = phase.insts[rsqIdx];
          if (rsqI.opcode != dxbc::Opcode::Rsq || rsqI.saturate) continue;
          uint32_t dpIdx = 0;
          if (!SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                  rsqIdx, 1, 1, dpIdx)) {
            continue;
          }
          const auto& dpI = phase.insts[dpIdx];
          const uint8_t dim = DpDim(dpI.opcode);
          if (dim != cnt || dpI.saturate) continue;
          const uint8_t dpMask = static_cast<uint8_t>((1u << dim) - 1u);
          if (!OperandsEqual(dpI.operands[1], dpI.operands[2], dpMask)) continue;
          // Ensure mul's vector operand matches dpN's vector lanes identically.
          const auto& mulV = inst.operands[vOp];
          const auto& dpV = dpI.operands[1];
          bool vMatch = (mulV.modifier == dpV.modifier &&
                         mulV.type == dpV.type &&
                         mulV.indexDims == dpV.indexDims &&
                         mulV.type != dxbc::OperandType::Immediate32 &&
                         mulV.type != dxbc::OperandType::Null);
          if (vMatch) {
            for (uint8_t d = 0; d < mulV.indexDims && d < 3; ++d) {
              if (mulV.indices[d].rep != dpV.indices[d].rep ||
                  mulV.indices[d].rep == dxbc::IndexRep::Relative ||
                  mulV.indices[d].rep == dxbc::IndexRep::Imm32PlusRelative ||
                  mulV.indices[d].imm != dpV.indices[d].imm) {
                vMatch = false;
                break;
              }
            }
          }
          if (vMatch) {
            uint8_t k = 0;
            for (uint8_t c = 0; c < 4; ++c) {
              if ((mask & (1u << c)) == 0) continue;
              if (mulV.SourceLane(c) != dpV.SourceLane(k)) {
                vMatch = false;
                break;
              }
              ++k;
            }
          }
          if (!vMatch) continue;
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

    // 4. Length / Distance (2-op or 3-op): dpN t.s, v, v; sqrt dst, t.s
    if (inst.opcode == dxbc::Opcode::Sqrt) {
      uint32_t dpIdx = 0;
      if (SameSingleLaneProd(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                             idx, 1, 1, dpIdx)) {
        const auto& dpI = phase.insts[dpIdx];
        const uint8_t dim = DpDim(dpI.opcode);
        if (dim >= 2 && !dpI.saturate) {
          const uint8_t dpMask = static_cast<uint8_t>((1u << dim) - 1u);
          if (OperandsEqual(dpI.operands[1], dpI.operands[2], dpMask)) {
            uint32_t addIdx = 0;
            if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                   dpIdx, 1, dpMask, 2, false, addIdx)) {
              const auto& addI = phase.insts[addIdx];
              uint8_t aNeg = 0, aPos = 0;
              if (CheckAddSubOperands(addI, dpMask, aNeg, aPos) &&
                  !HasClobberBetween(phase, addIdx, idx, addI, aNeg) &&
                  !HasClobberBetween(phase, addIdx, idx, addI, aPos)) {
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
            if (!outClaimed[idx] && !HasClobberBetween(phase, dpIdx, idx, dpI, 1)) {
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

    // 5. Lerp (2-op): add t, -a, b; mad dst, w, t, a (skip if MadNeedsPrecise
    //    or feeds a precise chain, where FXC splits lerp() into mul+add!)
    if (inst.opcode == dxbc::Opcode::Mad && !feedsPrecise[idx]) {
      for (int swap = 0; swap < 2; ++swap) {
        const uint8_t tOp = swap == 0 ? 2 : 1;
        const uint8_t wOp = swap == 0 ? 1 : 2;
        uint32_t addIdx = 0;
        if (!FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                                idx, tOp, mask, 1, false, addIdx)) {
          continue;
        }
        const auto& addI = phase.insts[addIdx];
        if (addI.opcode != dxbc::Opcode::Add || addI.saturate) continue;
        uint8_t bOp = 0;
        if (OperandsOppositeSign(addI.operands[1], inst.operands[3], mask)) bOp = 2;
        else if (OperandsOppositeSign(addI.operands[2], inst.operands[3], mask)) bOp = 1;
        else continue;
        if (HasClobberBetween(phase, addIdx, idx, addI, bOp)) continue;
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

    // 6. Step (2-op): ge t, x, edge; and dst, t, 0x3f800000u
    if (inst.opcode == dxbc::Opcode::And) {
      uint8_t tOp = 0;
      if (IsImmScalarBits(inst.operands[2], mask, 0x3F800000u)) tOp = 1;
      else if (IsImmScalarBits(inst.operands[1], mask, 0x3F800000u)) tOp = 2;
      if (tOp != 0) {
        uint32_t geIdx = 0;
        if (FindSingleProducer(phase, cfg, defIdTable, defs, uses, ul, outClaimed,
                               idx, tOp, mask, 1, false, geIdx)) {
          const auto& geI = phase.insts[geIdx];
          if (geI.opcode == dxbc::Opcode::Ge &&
              !HasClobberBetween(phase, geIdx, idx, geI, 1) &&
              !HasClobberBetween(phase, geIdx, idx, geI, 2)) {
            CollapsedOp cop;
            cop.kind = CollapseKind::Step;
            cop.valueType = static_cast<uint8_t>(ValueType::Float32);
            cop.argCount = 2;
            cop.args[0] = {geIdx, 2, mask, false, false};  // edge
            cop.args[1] = {geIdx, 1, mask, false, false};  // x
            cop.consumedInsts[0] = geIdx;
            cop.consumedCount = 1;
            commit(idx, cop);
          }
        }
      }
      if (outClaimed[idx]) continue;
    }

    // 7. Saturate / Clamp (2-op): max t, x, lo; min dst, t, hi (NaN-exact order!)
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
                                idx, mOp, mask, 1, false, mxIdx)) {
          continue;
        }
        const auto& mxI = phase.insts[mxIdx];
        if (mxI.opcode != wantMax || mxI.saturate) continue;
        // Pick x vs lo (if Float32 and one operand is 0.0f and hi is 1.0f -> Saturate!)
        uint8_t loOp = 2, xOp = 1;
        const bool isHiOne = (vt == ValueType::Float32 &&
                              IsImmScalarBits(inst.operands[hiOp], mask, 0x3F800000u));
        bool isSat = false;
        if (isHiOne && IsImmScalarBits(mxI.operands[2], mask, 0x00000000u)) {
          isSat = true; xOp = 1; loOp = 2;
        } else if (isHiOne && IsImmScalarBits(mxI.operands[1], mask, 0x00000000u)) {
          isSat = true; xOp = 2; loOp = 1;
        }
        if (HasClobberBetween(phase, mxIdx, idx, mxI, xOp) ||
            (!isSat && HasClobberBetween(phase, mxIdx, idx, mxI, loOp))) {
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
