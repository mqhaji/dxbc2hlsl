// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/collapse_internal.h"

#include <cstring>

namespace dxbc2hlsl::analysis {

// 1. Smoothstep (7-op FXC pattern)
bool TryMatchSmoothstep(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::Mul || inst.saturate) return false;
  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t t2Op = swap == 0 ? 1 : 2;
    const uint8_t hOp = swap == 0 ? 2 : 1;
    uint32_t t2Idx = 0, hIdx = 0;
    if (!FindSingleProducer(ctx, idx, t2Op, mask, 1, false, false, t2Idx) ||
        !FindSingleProducer(ctx, idx, hOp, mask, 1, false, false, hIdx)) {
      continue;
    }
    const auto& t2I = ctx.phase.insts[t2Idx];
    const auto& hI = ctx.phase.insts[hIdx];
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
    if (!FindSingleProducer(ctx, hIdx, hTOp, mask, 3, false, false, tIdx)) {
      continue;
    }
    const auto& tI = ctx.phase.insts[tIdx];
    if (tI.opcode != dxbc::Opcode::Mul || !tI.saturate) continue;
    for (int ts = 0; ts < 2; ++ts) {
      uint32_t invIdx = 0, numIdx = 0, dIdx = 0;
      if (!FindSingleProducer(ctx, tIdx, ts == 0 ? 1 : 2, mask, 1, false, false, invIdx) ||
          !FindSingleProducer(ctx, tIdx, ts == 0 ? 2 : 1, mask, 1, false, false, numIdx)) {
        continue;
      }
      const auto& invI = ctx.phase.insts[invIdx];
      const auto& numI = ctx.phase.insts[numIdx];
      if (invI.opcode != dxbc::Opcode::Div || invI.saturate ||
          !IsImmScalarBits(invI.operands[1], mask, 0x3F800000u)) continue;
      if (!FindSingleProducer(ctx, invIdx, 2, mask, 1, false, false, dIdx)) {
        continue;
      }
      const auto& dI = ctx.phase.insts[dIdx];
      uint8_t dNeg = 0, dPos = 0, nNeg = 0, nPos = 0;
      if (!CheckAddSubOperands(dI, dNeg, dPos) ||
          !CheckAddSubOperands(numI, nNeg, nPos)) continue;
      if (!OperandsEqual(dI.operands[dNeg], numI.operands[nNeg], mask)) continue;
      const uint32_t skip[6] = {dIdx, invIdx, numIdx, tIdx, hIdx, t2Idx};
      if (HasClobberBetween(ctx.phase, dIdx, idx, dI, dNeg, skip, 6) ||
          HasClobberBetween(ctx.phase, dIdx, idx, dI, dPos, skip, 6) ||
          HasClobberBetween(ctx.phase, numIdx, idx, numI, nPos, skip, 6)) {
        continue;
      }
      CollapsedOp cop;
      cop.kind = CollapseKind::Smoothstep;
      cop.valueType = static_cast<uint8_t>(ValueType::Float32);
      cop.argCount = 3;
      cop.args[0] = {dIdx, dNeg, mask, false, true};
      cop.args[1] = {dIdx, dPos, mask, false, false};
      cop.args[2] = {numIdx, nPos, mask, false, false};
      std::memcpy(cop.consumedInsts, skip, sizeof(skip));
      cop.consumedCount = 6;
      ctx.Commit(idx, cop);
      return true;
    }
  }
  return false;
}

// 2. Pow (3-op), Exp (2-op), Log (2-op)
bool TryMatchExpPowLog(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode == dxbc::Opcode::Exp) {
    uint32_t mulIdx = 0;
    if (FindSingleProducer(ctx, idx, 1, mask, 1, false, false, mulIdx)) {
      const auto& mulI = ctx.phase.insts[mulIdx];
      if (mulI.opcode == dxbc::Opcode::Mul && !mulI.saturate) {
        for (int swap = 0; swap < 2; ++swap) {
          const uint8_t lOp = swap == 0 ? 1 : 2;
          const uint8_t bOp = swap == 0 ? 2 : 1;
          uint32_t logIdx = 0;
          if (!FindSingleProducer(ctx, mulIdx, lOp, mask, 1, false, false, logIdx)) {
            continue;
          }
          const auto& logI = ctx.phase.insts[logIdx];
          if (logI.opcode != dxbc::Opcode::Log || logI.saturate) continue;
          const uint32_t skip[2] = {logIdx, mulIdx};
          if (HasClobberBetween(ctx.phase, logIdx, idx, logI, 1, skip, 2) ||
              HasClobberBetween(ctx.phase, mulIdx, idx, mulI, bOp, skip, 2)) {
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
          ctx.Commit(idx, cop);
          return true;
        }
      }
    }

    // 2b. Exp (2-op): mul t, x, 0x3FB8AA3Bu (log2(e)); exp dst, t
    uint32_t emulIdx = 0;
    if (FindSingleProducer(ctx, idx, 1, mask, 1, false, false, emulIdx)) {
      const auto& emulI = ctx.phase.insts[emulIdx];
      if (emulI.opcode == dxbc::Opcode::Mul && !emulI.saturate) {
        uint8_t xOp = 0;
        if (IsImmScalarBits(emulI.operands[2], mask, 0x3FB8AA3Bu)) xOp = 1;
        else if (IsImmScalarBits(emulI.operands[1], mask, 0x3FB8AA3Bu)) xOp = 2;
        if (xOp != 0) {
          const uint32_t skip[1] = {emulIdx};
          if (!HasClobberBetween(ctx.phase, emulIdx, idx, emulI, xOp, skip, 1)) {
            CollapsedOp cop;
            cop.kind = CollapseKind::Exp;
            cop.valueType = static_cast<uint8_t>(ValueType::Float32);
            cop.argCount = 1;
            cop.args[0] = {emulIdx, xOp, mask, false, false};
            cop.consumedInsts[0] = emulIdx;
            cop.consumedCount = 1;
            ctx.Commit(idx, cop);
            return true;
          }
        }
      }
    }
    return false;
  }

  // 2c. Log (2-op): log t, x; mul dst, t, 0x3F317218u (ln(2))
  if (inst.opcode == dxbc::Opcode::Mul) {
    uint8_t tOp = 0;
    if (IsImmScalarBits(inst.operands[2], mask, 0x3F317218u)) tOp = 1;
    else if (IsImmScalarBits(inst.operands[1], mask, 0x3F317218u)) tOp = 2;
    if (tOp != 0) {
      uint32_t logIdx = 0;
      if (FindSingleProducer(ctx, idx, tOp, mask, 1, false, false, logIdx)) {
        const auto& logI = ctx.phase.insts[logIdx];
        const uint32_t skip[1] = {logIdx};
        if (logI.opcode == dxbc::Opcode::Log && !logI.saturate &&
            !HasClobberBetween(ctx.phase, logIdx, idx, logI, 1, skip, 1)) {
          CollapsedOp cop;
          cop.kind = CollapseKind::Log;
          cop.valueType = static_cast<uint8_t>(ValueType::Float32);
          cop.argCount = 1;
          cop.args[0] = {logIdx, 1, mask, false, false};
          cop.consumedInsts[0] = logIdx;
          cop.consumedCount = 1;
          ctx.Commit(idx, cop);
          return true;
        }
      }
    }
  }
  return false;
}

// 3. Normalize (3-op): dpN t1.s, v, v; rsq t2.s, t1.s; mul dst, t2.s, v
bool TryMatchNormalize(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::Mul) return false;
  uint8_t dummyLane = 0;
  const uint32_t cnt = SingleMaskLane(mask, dummyLane);
  if (cnt < 2 || cnt > 4) return false;
  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t rsqOp = swap == 0 ? 1 : 2;
    const uint8_t vOp = swap == 0 ? 2 : 1;
    uint32_t rsqIdx = 0, dpIdx = 0;
    if (!SameSingleLaneProd(ctx, idx, rsqOp, 1, false, rsqIdx)) continue;
    const auto& rsqI = ctx.phase.insts[rsqIdx];
    if (rsqI.opcode != dxbc::Opcode::Rsq || rsqI.saturate) continue;
    if (!SameSingleLaneProd(ctx, rsqIdx, 1, 1, false, dpIdx)) continue;
    const auto& dpI = ctx.phase.insts[dpIdx];
    const uint8_t dim = DpDim(dpI.opcode);
    if (dim != cnt || dpI.saturate) continue;
    const uint8_t dpMask = static_cast<uint8_t>((1u << dim) - 1u);
    if (!OperandsEqual(dpI.operands[1], dpI.operands[2], dpMask)) continue;
    if (!SameBaseVecLanes(inst.operands[vOp], dpI.operands[1], mask, dim)) {
      continue;
    }
    if (HasClobberBetween(ctx.phase, dpIdx, idx, inst, vOp)) continue;
    CollapsedOp cop;
    cop.kind = CollapseKind::Normalize;
    cop.valueType = static_cast<uint8_t>(ValueType::Float32);
    cop.argCount = 1;
    cop.args[0] = {idx, vOp, mask, false, false};
    cop.consumedInsts[0] = dpIdx;
    cop.consumedInsts[1] = rsqIdx;
    cop.consumedCount = 2;
    ctx.Commit(idx, cop);
    return true;
  }
  return false;
}

// 4. Length / Distance (2-op or 3-op)
bool TryMatchLengthDistance(const CollapseCtx& ctx, uint32_t idx,
                            uint8_t mask) {
  (void)mask;
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::Sqrt) return false;
  uint32_t dpIdx = 0;
  if (!SameSingleLaneProd(ctx, idx, 1, 1, false, dpIdx)) return false;
  const auto& dpI = ctx.phase.insts[dpIdx];
  const uint8_t dim = DpDim(dpI.opcode);
  if (dim < 2 || dpI.saturate) return false;
  const uint8_t dpMask = static_cast<uint8_t>((1u << dim) - 1u);
  if (!OperandsEqual(dpI.operands[1], dpI.operands[2], dpMask)) return false;

  uint32_t addIdx = 0;
  if (FindSingleProducer(ctx, dpIdx, 1, dpMask, 2, false, false, addIdx)) {
    const auto& addI = ctx.phase.insts[addIdx];
    uint8_t aNeg = 0, aPos = 0;
    const uint32_t skip[2] = {addIdx, dpIdx};
    if (CheckAddSubOperands(addI, aNeg, aPos) &&
        !HasClobberBetween(ctx.phase, addIdx, idx, addI, aNeg, skip, 2) &&
        !HasClobberBetween(ctx.phase, addIdx, idx, addI, aPos, skip, 2)) {
      CollapsedOp cop;
      cop.kind = CollapseKind::Distance;
      cop.valueType = static_cast<uint8_t>(ValueType::Float32);
      cop.argCount = 2;
      cop.args[0] = {addIdx, aPos, dpMask, false, false};
      cop.args[1] = {addIdx, aNeg, dpMask, false, true};
      cop.consumedInsts[0] = addIdx;
      cop.consumedInsts[1] = dpIdx;
      cop.consumedCount = 2;
      ctx.Commit(idx, cop);
      return true;
    }
  }
  const uint32_t skip1[1] = {dpIdx};
  if (!HasClobberBetween(ctx.phase, dpIdx, idx, dpI, 1, skip1, 1)) {
    CollapsedOp cop;
    cop.kind = CollapseKind::Length;
    cop.valueType = static_cast<uint8_t>(ValueType::Float32);
    cop.argCount = 1;
    cop.args[0] = {dpIdx, 1, dpMask, false, false};
    cop.consumedInsts[0] = dpIdx;
    cop.consumedCount = 1;
    ctx.Commit(idx, cop);
    return true;
  }
  return false;
}

// Note: `cross(a, b)` is intentionally NOT collapsed because FXC lowers
// non-precise cross() without preserving mul->mad [precise] semantics, and
// lowers precise cross() to mul+mul+add (not mul+mad), risking 1-2 ULP drift.

// 5. Mad collapses (Reflect, Lerp) — only when !feedsPrecise[idx]
bool TryMatchMadReflectLerp(const CollapseCtx& ctx, uint32_t idx,
                            uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::Mad || ctx.feedsPrecise[idx]) return false;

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
        if (!SameSingleLaneProd(ctx, idx, tOp, 1, tNeg, addIdx)) continue;
        const auto& addI = ctx.phase.insts[addIdx];
        const uint8_t addWm = MaskForOperandWrite(addI.operands[0]);
        const bool isDouble =
            (addI.opcode == dxbc::Opcode::Add && !addI.saturate &&
             OperandsEqual(addI.operands[1], addI.operands[2], addWm)) ||
            (addI.opcode == dxbc::Opcode::Mul && !addI.saturate &&
             (IsImmScalarBits(addI.operands[2], addWm, 0x40000000u) ||
              IsImmScalarBits(addI.operands[1], addWm, 0x40000000u)));
        if (!isDouble) continue;
        const uint8_t dOpInAdd =
            (addI.opcode == dxbc::Opcode::Add) ? 1
            : IsImmScalarBits(addI.operands[2], addWm, 0x40000000u) ? 1 : 2;
        if (!SameSingleLaneProd(ctx, addIdx, dOpInAdd,
                                addI.opcode == dxbc::Opcode::Add ? 2 : 1,
                                false, dpIdx)) {
          continue;
        }
        const auto& dpI = ctx.phase.insts[dpIdx];
        const uint8_t dim = DpDim(dpI.opcode);
        if (dim != cnt || dpI.saturate) continue;
        dxbc::Operand madN = inst.operands[nOp];
        if (nNeg) madN.modifier = dxbc::OperandModifier::None;
        const bool m1 = SameBaseVecLanes(inst.operands[3], dpI.operands[1], mask, dim) &&
                        SameBaseVecLanes(madN, dpI.operands[2], mask, dim);
        const bool m2 = SameBaseVecLanes(inst.operands[3], dpI.operands[2], mask, dim) &&
                        SameBaseVecLanes(madN, dpI.operands[1], mask, dim);
        if (!m1 && !m2) continue;
        if (HasClobberBetween(ctx.phase, dpIdx, idx, inst, nOp) ||
            HasClobberBetween(ctx.phase, dpIdx, idx, inst, 3)) {
          continue;
        }
        CollapsedOp cop;
        cop.kind = CollapseKind::Reflect;
        cop.valueType = static_cast<uint8_t>(ValueType::Float32);
        cop.argCount = 2;
        cop.args[0] = {idx, 3, mask, false, false};   // i
        cop.args[1] = {idx, nOp, mask, false, nNeg};  // n (un-negated)
        cop.consumedInsts[0] = dpIdx;
        cop.consumedInsts[1] = addIdx;
        cop.consumedCount = 2;
        ctx.Commit(idx, cop);
        return true;
      }
    }
  }

  // 5c. Lerp (2-op): add t, -a, b; mad dst, w, t, a
  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t tOp = swap == 0 ? 2 : 1;
    const uint8_t wOp = swap == 0 ? 1 : 2;
    uint32_t addIdx = 0;
    if (!FindSingleProducer(ctx, idx, tOp, mask, 1, false, false, addIdx)) {
      continue;
    }
    const auto& addI = ctx.phase.insts[addIdx];
    if (addI.opcode != dxbc::Opcode::Add || addI.saturate) continue;
    uint8_t bOp = 0;
    if (OperandsOppositeSign(addI.operands[1], inst.operands[3], mask,
                             &ctx.shader.relativeOperands)) {
      bOp = 2;
    } else if (OperandsOppositeSign(addI.operands[2], inst.operands[3], mask,
                                    &ctx.shader.relativeOperands)) {
      bOp = 1;
    } else {
      continue;
    }
    const uint32_t skip[1] = {addIdx};
    if (HasClobberBetween(ctx.phase, addIdx, idx, addI, bOp, skip, 1,
                          &ctx.shader.relativeOperands)) {
      continue;
    }
    CollapsedOp cop;
    cop.kind = CollapseKind::Lerp;
    cop.valueType = static_cast<uint8_t>(ValueType::Float32);
    cop.argCount = 3;
    cop.args[0] = {idx, 3, mask, false, false};
    cop.args[1] = {addIdx, bOp, mask, false, false};
    cop.args[2] = {idx, wOp, mask, false, false};
    cop.consumedInsts[0] = addIdx;
    cop.consumedCount = 1;
    ctx.Commit(idx, cop);
    return true;
  }
  return false;
}

// 6. Sign (4-op): lt t0, 0.0, x; lt t1, x, 0.0; iadd t2, -t0, t1; itof dst, t2
bool TryMatchSign(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::ItoF) return false;
  uint32_t iaddIdx = 0;
  if (!FindSingleProducer(ctx, idx, 1, mask, 1, false, false, iaddIdx)) {
    return false;
  }
  const auto& ia = ctx.phase.insts[iaddIdx];
  if (ia.opcode != dxbc::Opcode::IAdd) return false;
  uint8_t negOp = 0, posOp = 0;
  if (ia.operands[1].modifier == dxbc::OperandModifier::Neg &&
      ia.operands[2].modifier == dxbc::OperandModifier::None) {
    negOp = 1; posOp = 2;
  } else if (ia.operands[2].modifier == dxbc::OperandModifier::Neg &&
             ia.operands[1].modifier == dxbc::OperandModifier::None) {
    negOp = 2; posOp = 1;
  }
  uint32_t ltPosIdx = 0, ltNegIdx = 0;
  if (negOp == 0 ||
      !FindSingleProducer(ctx, iaddIdx, negOp, mask, 1, false, true, ltPosIdx) ||
      !FindSingleProducer(ctx, iaddIdx, posOp, mask, 1, false, false, ltNegIdx)) {
    return false;
  }
  const auto& lp = ctx.phase.insts[ltPosIdx];
  const auto& ln = ctx.phase.insts[ltNegIdx];
  if (lp.opcode != dxbc::Opcode::Lt || ln.opcode != dxbc::Opcode::Lt ||
      !IsImmScalarBits(lp.operands[1], mask, 0u) ||
      !IsImmScalarBits(ln.operands[2], mask, 0u) ||
      !OperandsEqual(lp.operands[2], ln.operands[1], mask)) {
    return false;
  }
  const uint32_t skip[3] = {ltPosIdx, ltNegIdx, iaddIdx};
  if (HasClobberBetween(ctx.phase, ltPosIdx, idx, lp, 2, skip, 3)) {
    return false;
  }
  CollapsedOp cop;
  cop.kind = CollapseKind::Sign;
  cop.valueType = static_cast<uint8_t>(ValueType::Float32);
  cop.argCount = 1;
  cop.args[0] = {ltPosIdx, 2, mask, false, false};
  std::memcpy(cop.consumedInsts, skip, sizeof(skip));
  cop.consumedCount = 3;
  ctx.Commit(idx, cop);
  return true;
}

// 7. Faceforward (3-op): dpN t.s, i, ng; ge t2.s, t.s, 0.0; movc dst, t2.s, -n, n
bool TryMatchFaceforward(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::MovC) return false;
  uint8_t dummyLane = 0;
  const uint32_t cnt = SingleMaskLane(mask, dummyLane);
  if (cnt < 2 || cnt > 4 ||
      !IsNegMod(inst.operands[2].modifier) ||
      IsNegMod(inst.operands[3].modifier) ||
      !OperandsOppositeSign(inst.operands[2], inst.operands[3], mask)) {
    return false;
  }
  uint32_t geIdx = 0, dpIdx = 0;
  if (!SameSingleLaneProd(ctx, idx, 1, 1, false, geIdx)) return false;
  const auto& geI = ctx.phase.insts[geIdx];
  if (geI.opcode != dxbc::Opcode::Ge ||
      !IsImmScalarBits(geI.operands[2], MaskForOperandWrite(geI.operands[0]), 0u) ||
      !SameSingleLaneProd(ctx, geIdx, 1, 1, false, dpIdx)) {
    return false;
  }
  const auto& dpI = ctx.phase.insts[dpIdx];
  const uint8_t dim = DpDim(dpI.opcode);
  if (dim != cnt || dpI.saturate) return false;
  const uint8_t dpMask = static_cast<uint8_t>((1u << dim) - 1u);
  const uint32_t skip[2] = {dpIdx, geIdx};
  if (HasClobberBetween(ctx.phase, dpIdx, idx, dpI, 1, skip, 2) ||
      HasClobberBetween(ctx.phase, dpIdx, idx, dpI, 2, skip, 2)) {
    return false;
  }
  CollapsedOp cop;
  cop.kind = CollapseKind::Faceforward;
  cop.valueType = static_cast<uint8_t>(ValueType::Float32);
  cop.argCount = 3;
  cop.args[0] = {idx, 3, mask, false, false};     // n
  cop.args[1] = {dpIdx, 1, dpMask, false, false}; // i
  cop.args[2] = {dpIdx, 2, dpMask, false, false}; // ng
  cop.consumedInsts[0] = dpIdx;
  cop.consumedInsts[1] = geIdx;
  cop.consumedCount = 2;
  ctx.Commit(idx, cop);
  return true;
}

// 8. Step (2-op): ge t, x, edge; and dst, t, 0x3f800000u
bool TryMatchStep(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::And) return false;
  uint8_t tOp = 0;
  if (IsImmScalarBits(inst.operands[2], mask, 0x3F800000u)) tOp = 1;
  else if (IsImmScalarBits(inst.operands[1], mask, 0x3F800000u)) tOp = 2;
  if (tOp == 0) return false;
  uint32_t geIdx = 0;
  if (!FindSingleProducer(ctx, idx, tOp, mask, 1, false, false, geIdx)) {
    return false;
  }
  const auto& geI = ctx.phase.insts[geIdx];
  const uint32_t skip[1] = {geIdx};
  if (geI.opcode != dxbc::Opcode::Ge ||
      HasClobberBetween(ctx.phase, geIdx, idx, geI, 1, skip, 1) ||
      HasClobberBetween(ctx.phase, geIdx, idx, geI, 2, skip, 1)) {
    return false;
  }
  CollapsedOp cop;
  cop.kind = CollapseKind::Step;
  cop.valueType = static_cast<uint8_t>(ValueType::Float32);
  cop.argCount = 2;
  cop.args[0] = {geIdx, 2, mask, false, false};
  cop.args[1] = {geIdx, 1, mask, false, false};
  cop.consumedInsts[0] = geIdx;
  cop.consumedCount = 1;
  ctx.Commit(idx, cop);
  return true;
}

// 8b. SelectZero (2-op or 3-op): cmp t, a, b; [unary u, x;] and dst, t, val -> (a cmp b) ? val : 0.0
bool TryMatchMaskSelectZero(const CollapseCtx& ctx, uint32_t idx,
                            uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::And) return false;

  auto isPureFloatUnary = [](dxbc::Opcode op) -> bool {
    switch (op) {
      case dxbc::Opcode::Sqrt:
      case dxbc::Opcode::Rsq:
      case dxbc::Opcode::Rcp:
      case dxbc::Opcode::Exp:
      case dxbc::Opcode::Log:
      case dxbc::Opcode::Frc:
      case dxbc::Opcode::RoundNe:
      case dxbc::Opcode::RoundNi:
      case dxbc::Opcode::RoundPi:
      case dxbc::Opcode::RoundZ:
        return true;
      default:
        return false;
    }
  };

  uint8_t dummyLane = 0;
  const bool isScalar = (SingleMaskLane(mask, dummyLane) == 1);

  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t cmpOp = swap == 0 ? 1 : 2;
    const uint8_t valOp = swap == 0 ? 2 : 1;
    uint32_t cmpIdx = 0;
    const bool foundCmp =
        isScalar ? SameSingleLaneProd(ctx, idx, cmpOp, 1, false, cmpIdx)
                 : FindSingleProducer(ctx, idx, cmpOp, mask, 1, false, false,
                                      cmpIdx);
    if (!foundCmp) {
      continue;
    }
    const auto& cmpI = ctx.phase.insts[cmpIdx];
    const uint8_t cmpMask = MaskForOperandWrite(cmpI.operands[0]);
    if (!IsComparisonOpcode(cmpI.opcode) || cmpI.saturate) continue;
    const auto& valOperand = inst.operands[valOp];
    if (cmpI.opcode == dxbc::Opcode::Ge &&
        IsImmScalarBits(valOperand, mask, 0x3F800000u)) {
      continue;
    }
    // Never collapse if val is itself a comparison mask.
    if (valOperand.type == dxbc::OperandType::Temp) {
      bool isCmp = false;
      for (uint32_t ui : ctx.ul.instUses[idx]) {
        const auto& u = ctx.uses[ui];
        if (u.opIdx == valOp && !u.reachingDefs.empty() &&
            ctx.defs[u.reachingDefs[0]].isCmp) {
          isCmp = true;
          break;
        }
      }
      if (isCmp) continue;
    }

    // Subcase B: val is produced by a single-use pure float unary op (e.g. sqrt).
    uint32_t valProdIdx = 0;
    const bool foundValProd =
        isScalar ? SameSingleLaneProd(ctx, idx, valOp, 1, false, valProdIdx)
                 : FindSingleProducer(ctx, idx, valOp, mask, 1, false, false,
                                      valProdIdx);
    if (foundValProd) {
      const auto& valProdI = ctx.phase.insts[valProdIdx];
      const uint8_t valMask = MaskForOperandWrite(valProdI.operands[0]);
      if (valProdIdx != cmpIdx && isPureFloatUnary(valProdI.opcode) &&
          IsDefaultPrec(valProdI) && !valProdI.saturate) {
        const uint32_t skip2[2] = {cmpIdx, valProdIdx};
        if (!HasClobberBetween(ctx.phase, cmpIdx, idx, cmpI, 1, skip2, 2,
                               &ctx.shader.relativeOperands) &&
            !HasClobberBetween(ctx.phase, cmpIdx, idx, cmpI, 2, skip2, 2,
                               &ctx.shader.relativeOperands) &&
            !HasClobberBetween(ctx.phase, valProdIdx, idx, valProdI, 1, skip2,
                               2, &ctx.shader.relativeOperands)) {
          CollapsedOp cop;
          cop.kind = CollapseKind::SelectZero;
          cop.valueType = static_cast<uint8_t>(ValueType::Float32);
          cop.cmpOpcode = static_cast<uint16_t>(cmpI.opcode);
          cop.valOpcode = static_cast<uint16_t>(valProdI.opcode);
          cop.valSaturate = valProdI.saturate;
          cop.argCount = 3;
          cop.args[0] = {cmpIdx, 1, cmpMask, isScalar, false};
          cop.args[1] = {cmpIdx, 2, cmpMask, isScalar, false};
          cop.args[2] = {valProdIdx, 1, valMask, isScalar, false};
          cop.consumedInsts[0] = cmpIdx;
          cop.consumedInsts[1] = valProdIdx;
          cop.consumedCount = 2;
          ctx.Commit(idx, cop);
          return true;
        }
      }
    }

    // Subcase A: direct known Float32 temp or non-subnormal float immediate.
    bool valIsFloat = false;
    if (valOperand.type == dxbc::OperandType::Temp &&
        valOperand.modifier == dxbc::OperandModifier::None) {
      valIsFloat = true;
      for (uint8_t c = 0; c < 4 && valIsFloat; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const uint8_t sl = valOperand.SourceLane(c);
        bool found = false;
        for (uint32_t ui : ctx.ul.instUses[idx]) {
          const auto& u = ctx.uses[ui];
          if (u.opIdx != valOp || u.lane != sl) continue;
          if (u.reachingDefs.empty()) { valIsFloat = false; break; }
          for (uint32_t rd : u.reachingDefs) {
            if (ctx.defBanks[rd] != StorageBank::Float32) {
              valIsFloat = false;
              break;
            }
          }
          found = true;
          break;
        }
        if (!found) valIsFloat = false;
      }
    } else if (valOperand.type == dxbc::OperandType::Immediate32 &&
               valOperand.modifier == dxbc::OperandModifier::None) {
      valIsFloat = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const uint32_t bits = valOperand.imm32[valOperand.SourceLane(c)];
        if (bits != 0u && IsSubnormalOrRawIntBits(bits)) {
          valIsFloat = false;
          break;
        }
      }
    }
    if (!valIsFloat) continue;

    const uint32_t skip1[1] = {cmpIdx};
    if (HasClobberBetween(ctx.phase, cmpIdx, idx, cmpI, 1, skip1, 1,
                          &ctx.shader.relativeOperands) ||
        HasClobberBetween(ctx.phase, cmpIdx, idx, cmpI, 2, skip1, 1,
                          &ctx.shader.relativeOperands)) {
      continue;
    }
    CollapsedOp cop;
    cop.kind = CollapseKind::SelectZero;
    cop.valueType = static_cast<uint8_t>(ValueType::Float32);
    cop.cmpOpcode = static_cast<uint16_t>(cmpI.opcode);
    cop.valOpcode = 0;
    cop.argCount = 3;
    cop.args[0] = {cmpIdx, 1, cmpMask, isScalar, false};
    cop.args[1] = {cmpIdx, 2, cmpMask, isScalar, false};
    cop.args[2] = {idx, valOp, mask, isScalar, false};
    cop.consumedInsts[0] = cmpIdx;
    cop.consumedCount = 1;
    ctx.Commit(idx, cop);
    return true;
  }
  return false;
}

// 9. Saturate / Clamp (2-op, NaN-exact order!)
bool TryMatchSaturateClamp(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::Min &&
      inst.opcode != dxbc::Opcode::IMin &&
      inst.opcode != dxbc::Opcode::UMin) {
    return false;
  }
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
    if (!FindSingleProducer(ctx, idx, mOp, mask, 1, false, false, mxIdx)) {
      continue;
    }
    const auto& mxI = ctx.phase.insts[mxIdx];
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
    if (HasClobberBetween(ctx.phase, mxIdx, idx, mxI, xOp, skip, 1) ||
        (!isSat && HasClobberBetween(ctx.phase, mxIdx, idx, mxI, loOp, skip, 1))) {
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
    ctx.Commit(idx, cop);
    return true;
  }
  return false;
}

}  // namespace dxbc2hlsl::analysis
