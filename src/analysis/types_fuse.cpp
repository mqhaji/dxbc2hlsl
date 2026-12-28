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
  const uint32_t num_dst = NumDestOperands(inst);
  const auto hints = ClassifyOpcode(inst.opcode);
  const bool scalar_op =
      hints.isBoolCondOp || inst.opcode == dxbc::Opcode::Switch;
  const uint8_t dst_mask = [&]() -> uint8_t {
    if (num_dst == 0) return 0xFu;
    uint8_t m = MaskForOperandWrite(inst.operands[0]);
    if (num_dst > 1) m |= MaskForOperandWrite(inst.operands[1]);
    return m == 0 ? 0xFu : m;
  }();
  const bool multi_lane = IsMultiLaneReadOpcode(inst.opcode);

  for (uint32_t oi = num_dst; oi < inst.numOperands; ++oi) {
    const auto& src = inst.operands[oi];
    if (src.type == dxbc::OperandType::Temp && src.Reg() == reg) {
      const bool is_scalar =
          scalar_op || src.numComponents == 1 || src.selMode == dxbc::OperandSelectionMode::Select1 || (hints.isMovC && oi == 1 && src.selMode == dxbc::OperandSelectionMode::Select1);
      if (is_scalar) {
        if (src.SourceLane(0) == lane) ++total;
      } else {
        const uint8_t rm = multi_lane ? 0xFu : dst_mask;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((rm & (1u << c)) != 0 && src.SourceLane(c) == lane) ++total;
        }
      }
    }
    for (uint32_t d = 0; d < src.indexDims && d < 3; ++d) {
      const int32_t ridx = src.indices[d].relOperandIdx;
      if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
        const auto& rel = shader.relativeOperands[ridx];
        if (rel.type == dxbc::OperandType::Temp && rel.Reg() == reg && rel.SourceLane(0) == lane) {
          ++total;
        }
      }
    }
  }
  for (uint32_t di = 0; di < num_dst; ++di) {
    const auto& dst = inst.operands[di];
    for (uint32_t d = 0; d < dst.indexDims && d < 3; ++d) {
      const int32_t ridx = dst.indices[d].relOperandIdx;
      if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
        const auto& rel = shader.relativeOperands[ridx];
        if (rel.type == dxbc::OperandType::Temp && rel.Reg() == reg && rel.SourceLane(0) == lane) {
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
                           uint32_t root_def_idx, uint32_t use_idx,
                           uint32_t cur_inst_idx) {
  const auto& expr_inst = phase.insts[cur_inst_idx];
  const uint32_t num_dst = NumDestOperands(expr_inst);
  const bool multi_lane = IsMultiLaneReadOpcode(expr_inst.opcode);
  const uint8_t dst_mask = [&]() -> uint8_t {
    if (num_dst == 0) return 0xFu;
    uint8_t m = MaskForOperandWrite(expr_inst.operands[0]);
    if (num_dst > 1) m |= MaskForOperandWrite(expr_inst.operands[1]);
    return m == 0 ? 0xFu : m;
  }();
  for (uint32_t k = root_def_idx + 1; k < use_idx; ++k) {
    const auto& mid = phase.insts[k];
    if (mid.opcode == dxbc::Opcode::Discard || mid.opcode == dxbc::Opcode::Sync) {
      return true;
    }
    for (uint32_t si = num_dst; si < expr_inst.numOperands; ++si) {
      const auto& src = expr_inst.operands[si];
      if (src.type == dxbc::OperandType::Temp || src.type == dxbc::OperandType::Output || src.type == dxbc::OperandType::IndexableTemp) {
        const uint8_t rm =
            ReadLaneMaskForOperand(src, multi_lane ? 0xFu : dst_mask, false);
        if (InstructionClobbersOperand(mid, src, rm)) return true;
      }
      for (uint32_t d = 0; d < src.indexDims && d < 3; ++d) {
        const int32_t ridx = src.indices[d].relOperandIdx;
        if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
          const auto& rel = shader.relativeOperands[ridx];
          if (rel.type == dxbc::OperandType::Temp && InstructionClobbersOperand(mid, rel, ReadLaneMaskForOperand(rel, 1u, true))) {
            return true;
          }
        }
      }
    }
  }
  if (info.instHasFusedUse[cur_inst_idx]) {
    for (uint32_t si = num_dst; si < expr_inst.numOperands; ++si) {
      const auto& src = expr_inst.operands[si];
      if (src.type != dxbc::OperandType::Temp) continue;
      for (uint8_t c = 0; c < 4; ++c) {
        const int32_t sub_def = info.GetFusedDefInst(cur_inst_idx, si, src.SourceLane(c));
        if (sub_def >= 0) {
          if (HasInterveningClobber(phase, info, shader, root_def_idx, use_idx,
                                    static_cast<uint32_t>(sub_def))) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

bool WouldReassociateOrContractFp(dxbc::Opcode def_op, dxbc::Opcode use_op) {
  using Op = dxbc::Opcode;
  const bool def_add_mul = (def_op == Op::Add || def_op == Op::Mul);
  const bool use_add_mul_mad =
      (use_op == Op::Add || use_op == Op::Mul || use_op == Op::Mad);
  if (def_add_mul && use_add_mul_mad) return true;
  if ((def_op == Op::Div || def_op == Op::Rcp) && (use_op == Op::Div || use_op == Op::Mul || use_op == Op::Mad)) {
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
  std::vector<uint8_t> fold_depth(n, 0);

  for (const auto& u : uses) {
    if (u.isRelIndex || u.reachingDefCount != 1) continue;
    const auto& dr = defs[u.singleDefId];
    if (dr.useCount != 1 || dr.blockIdx != u.blockIdx || dr.instIdx >= u.instIdx) {
      continue;
    }
    if (info.fusedDefSkip[dr.instIdx]) continue;
    const auto& def_inst = phase.insts[dr.instIdx];
    const auto& use_inst = phase.insts[u.instIdx];
    if (MaskForOperandWrite(def_inst.operands[0]) != (1u << dr.lane)) continue;

    const bool is_cmp_fuse =
        u.boolOnlyUse && dr.isCmp && IsComparisonOpcode(def_inst.opcode) && dr.bank == StorageBank::Bool;
    const bool is_alu_fuse =
        !is_cmp_fuse && (mode == Mode::Readable) && IsFoldableAluOpcode(def_inst.opcode) && def_inst.preciseMask == 0 && def_inst.operands[0].minPrecision == dxbc::MinPrecision::Default && !(use_inst.opcode == dxbc::Opcode::Mov && use_inst.numOperands > 0 && use_inst.operands[0].type == dxbc::OperandType::IndexableTemp);

    if (!is_cmp_fuse && !is_alu_fuse) continue;
    if (is_alu_fuse) {
      bool any_min_prec = false;
      for (uint32_t si = 1; si < def_inst.numOperands; ++si) {
        if (def_inst.operands[si].minPrecision != dxbc::MinPrecision::Default) {
          any_min_prec = true;
          break;
        }
      }
      if (any_min_prec) continue;
      if (WouldReassociateOrContractFp(def_inst.opcode, use_inst.opcode)) continue;
      if (CountLaneReadsInInst(use_inst, shader, u.reg, u.lane) != 1) continue;
      if (fold_depth[dr.instIdx] >= 2) continue;
      const StorageBank u_bank = info.GetUseBank(u.instIdx, u.opIdx, u.lane);
      if (dr.bank != u_bank) continue;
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
    const uint8_t new_depth = static_cast<uint8_t>(fold_depth[dr.instIdx] + 1);
    if (new_depth > fold_depth[u.instIdx]) fold_depth[u.instIdx] = new_depth;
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
