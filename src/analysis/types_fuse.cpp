// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/types_internal.h"

#include <vector>

namespace dxbc2hlsl::analysis {

namespace {

uint32_t CountLaneReadsInInst(const dxbc::Instruction& inst,
                              const dxbc::DecodedShader& shader,
                              uint32_t reg, uint8_t lane) {
  uint32_t total = 0;
  const uint32_t numDst = NumDestOperands(inst);
  const auto hints = ClassifyOpcode(inst.opcode);
  const bool scalarOp =
      hints.isBoolCondOp || inst.opcode == dxbc::Opcode::Switch;
  const uint8_t dstMask = [&]() -> uint8_t {
    if (numDst == 0) return 0xFu;
    uint8_t m = MaskForOperandWrite(inst.operands[0]);
    if (numDst > 1) m |= MaskForOperandWrite(inst.operands[1]);
    return m == 0 ? 0xFu : m;
  }();
  const bool multiLane = IsMultiLaneReadOpcode(inst.opcode);

  for (uint32_t oi = numDst; oi < inst.numOperands; ++oi) {
    const auto& src = inst.operands[oi];
    if (src.type == dxbc::OperandType::Temp && src.Reg() == reg) {
      const bool isScalar =
          scalarOp || src.numComponents == 1 ||
          src.selMode == dxbc::OperandSelectionMode::Select1 ||
          (hints.isMovC && oi == 1 &&
           src.selMode == dxbc::OperandSelectionMode::Select1);
      if (isScalar) {
        if (src.SourceLane(0) == lane) ++total;
      } else {
        const uint8_t rm = multiLane ? 0xFu : dstMask;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((rm & (1u << c)) != 0 && src.SourceLane(c) == lane) ++total;
        }
      }
    }
    for (uint32_t d = 0; d < src.indexDims && d < 3; ++d) {
      const int32_t ridx = src.indices[d].relOperandIdx;
      if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
        const auto& rel = shader.relativeOperands[ridx];
        if (rel.type == dxbc::OperandType::Temp && rel.Reg() == reg &&
            rel.SourceLane(0) == lane) {
          ++total;
        }
      }
    }
  }
  for (uint32_t di = 0; di < numDst; ++di) {
    const auto& dst = inst.operands[di];
    for (uint32_t d = 0; d < dst.indexDims && d < 3; ++d) {
      const int32_t ridx = dst.indices[d].relOperandIdx;
      if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
        const auto& rel = shader.relativeOperands[ridx];
        if (rel.type == dxbc::OperandType::Temp && rel.Reg() == reg &&
            rel.SourceLane(0) == lane) {
          ++total;
        }
      }
    }
  }
  return total;
}

bool HasInterveningClobber(const dxbc::Phase& phase,
                           const PhaseTypeInfo& info,
                           const dxbc::DecodedShader& shader,
                           uint32_t rootDefIdx, uint32_t useIdx,
                           uint32_t curInstIdx) {
  const auto& exprInst = phase.insts[curInstIdx];
  const uint32_t numDst = NumDestOperands(exprInst);
  const bool multiLane = IsMultiLaneReadOpcode(exprInst.opcode);
  const uint8_t dstMask = [&]() -> uint8_t {
    if (numDst == 0) return 0xFu;
    uint8_t m = MaskForOperandWrite(exprInst.operands[0]);
    if (numDst > 1) m |= MaskForOperandWrite(exprInst.operands[1]);
    return m == 0 ? 0xFu : m;
  }();
  for (uint32_t k = rootDefIdx + 1; k < useIdx; ++k) {
    const auto& mid = phase.insts[k];
    if (mid.opcode == dxbc::Opcode::Discard ||
        mid.opcode == dxbc::Opcode::Sync) {
      return true;
    }
    for (uint32_t si = numDst; si < exprInst.numOperands; ++si) {
      const auto& src = exprInst.operands[si];
      if (src.type == dxbc::OperandType::Temp ||
          src.type == dxbc::OperandType::Output ||
          src.type == dxbc::OperandType::IndexableTemp) {
        const uint8_t rm =
            ReadLaneMaskForOperand(src, multiLane ? 0xFu : dstMask, false);
        if (InstructionClobbersOperand(mid, src, rm)) return true;
      }
      for (uint32_t d = 0; d < src.indexDims && d < 3; ++d) {
        const int32_t ridx = src.indices[d].relOperandIdx;
        if (ridx >= 0 &&
            static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
          const auto& rel = shader.relativeOperands[ridx];
          if (rel.type == dxbc::OperandType::Temp &&
              InstructionClobbersOperand(
                  mid, rel, ReadLaneMaskForOperand(rel, 1u, true))) {
            return true;
          }
        }
      }
    }
  }
  if (info.instHasFusedUse[curInstIdx]) {
    for (uint32_t si = numDst; si < exprInst.numOperands; ++si) {
      const auto& src = exprInst.operands[si];
      if (src.type != dxbc::OperandType::Temp) continue;
      for (uint8_t c = 0; c < 4; ++c) {
        const int32_t subDef = info.GetFusedDefInst(curInstIdx, si, src.SourceLane(c));
        if (subDef >= 0) {
          if (HasInterveningClobber(phase, info, shader, rootDefIdx, useIdx,
                                    static_cast<uint32_t>(subDef))) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

bool WouldReassociateOrContractFp(dxbc::Opcode defOp, dxbc::Opcode useOp) {
  using Op = dxbc::Opcode;
  const bool defAddMul = (defOp == Op::Add || defOp == Op::Mul);
  const bool useAddMulMad =
      (useOp == Op::Add || useOp == Op::Mul || useOp == Op::Mad);
  if (defAddMul && useAddMulMad) return true;
  if ((defOp == Op::Div || defOp == Op::Rcp) &&
      (useOp == Op::Div || useOp == Op::Mul || useOp == Op::Mad)) {
    return true;
  }
  return false;
}

}  // namespace

void RunFusionPass(const dxbc::DecodedShader& shader, const dxbc::Phase& phase,
                   const std::vector<FusionDefInfo>& defs,
                   const std::vector<FusionUseInfo>& uses, Mode mode,
                   PhaseTypeInfo& info) {
  if (info.hasSubroutines) return;
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  std::vector<uint8_t> foldDepth(n, 0);

  for (const auto& u : uses) {
    if (u.isRelIndex || u.reachingDefCount != 1) continue;
    const auto& dr = defs[u.singleDefId];
    if (dr.useCount != 1 || dr.blockIdx != u.blockIdx ||
        dr.instIdx >= u.instIdx) {
      continue;
    }
    if (info.fusedDefSkip[dr.instIdx]) continue;
    const auto& defInst = phase.insts[dr.instIdx];
    const auto& useInst = phase.insts[u.instIdx];
    if (MaskForOperandWrite(defInst.operands[0]) != (1u << dr.lane)) continue;

    const bool isCmpFuse =
        u.boolOnlyUse && dr.isCmp && IsComparisonOpcode(defInst.opcode) &&
        dr.bank == StorageBank::Bool;
    const bool isAluFuse =
        !isCmpFuse && (mode == Mode::Readable) &&
        IsFoldableAluOpcode(defInst.opcode) &&
        defInst.preciseMask == 0 &&
        defInst.operands[0].minPrecision == dxbc::MinPrecision::Default &&
        !(useInst.opcode == dxbc::Opcode::Mov && useInst.numOperands > 0 &&
          useInst.operands[0].type == dxbc::OperandType::IndexableTemp);

    if (!isCmpFuse && !isAluFuse) continue;
    if (isAluFuse) {
      bool anyMinPrec = false;
      for (uint32_t si = 1; si < defInst.numOperands; ++si) {
        if (defInst.operands[si].minPrecision != dxbc::MinPrecision::Default) {
          anyMinPrec = true;
          break;
        }
      }
      if (anyMinPrec) continue;
      if (WouldReassociateOrContractFp(defInst.opcode, useInst.opcode)) continue;
      if (CountLaneReadsInInst(useInst, shader, u.reg, u.lane) != 1) continue;
      if (foldDepth[dr.instIdx] >= 2) continue;
      const StorageBank uBank = info.GetUseBank(u.instIdx, u.opIdx, u.lane);
      if (dr.bank != uBank) continue;
    } else {
      if (info.instHasFusedUse[dr.instIdx]) continue;
    }

    if (HasInterveningClobber(phase, info, shader, dr.instIdx, u.instIdx,
                              dr.instIdx)) {
      continue;
    }

    info.fusedDefSkip[dr.instIdx] = 1;
    info.instHasFusedUse[u.instIdx] = 1;
    info.fusedUseToDef[FuseKey(u.instIdx, u.opIdx, u.lane)] = dr.instIdx;
    const uint8_t newDepth = static_cast<uint8_t>(foldDepth[dr.instIdx] + 1);
    if (newDepth > foldDepth[u.instIdx]) foldDepth[u.instIdx] = newDepth;
  }
}

bool IsSubnormalOrRawIntBits(uint32_t bits) {
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0 && mant != 0) return true;
  if (bits == 0xFFFFFFFFu) return true;
  if (exp == 0x7F800000u && mant != 0) return true;
  return false;
}

bool IsComparisonOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::Eq:
    case Op::Ne:
    case Op::Ge:
    case Op::Lt:
    case Op::IEq:
    case Op::INe:
    case Op::IGe:
    case Op::ILt:
    case Op::UGe:
    case Op::ULt:
    case Op::CheckAccessFullyMapped:
      return true;
    default:
      return false;
  }
}

bool IsFoldableAluOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::Add:
    case Op::Mul:
    case Op::Div:
    case Op::Min:
    case Op::Max:
    case Op::Rcp:
    case Op::Rsq:
    case Op::Sqrt:
    case Op::Exp:
    case Op::Log:
    case Op::Frc:
    case Op::RoundNe:
    case Op::RoundNi:
    case Op::RoundPi:
    case Op::RoundZ:
    case Op::IAdd:
    case Op::INeg:
    case Op::And:
    case Op::Or:
    case Op::Xor:
    case Op::Not:
    case Op::IShl:
    case Op::UShr:
    case Op::IShr:
    case Op::ItoF:
    case Op::UtoF:
    case Op::FtoI:
    case Op::FtoU:
    case Op::F16toF32:
    case Op::F32toF16:
    case Op::Dp2:
    case Op::Dp3:
    case Op::Dp4:
      return true;
    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::analysis
