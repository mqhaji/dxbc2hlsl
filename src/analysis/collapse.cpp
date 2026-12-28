// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/collapse_internal.h"

#include <limits>

namespace dxbc2hlsl::analysis {

namespace {
constexpr uint32_t INVALID_ID = std::numeric_limits<uint32_t>::max();

bool RelIndexEqual(const dxbc::OperandIndex& a, const dxbc::OperandIndex& b,
                   const std::vector<dxbc::Operand>* rel_ops) {
  if (a.rep != b.rep) return false;
  if (a.rep == dxbc::IndexRep::Imm32 || a.rep == dxbc::IndexRep::Imm64) {
    return a.imm == b.imm;
  }
  if (!rel_ops || a.imm != b.imm) return false;
  if (a.rep != dxbc::IndexRep::Relative && a.rep != dxbc::IndexRep::Imm32PlusRelative) {
    return false;
  }
  if (a.relOperandIdx < 0 || b.relOperandIdx < 0 || static_cast<size_t>(a.relOperandIdx) >= rel_ops->size() || static_cast<size_t>(b.relOperandIdx) >= rel_ops->size()) {
    return false;
  }
  const auto& ra = (*rel_ops)[a.relOperandIdx];
  const auto& rb = (*rel_ops)[b.relOperandIdx];
  return ra.type == dxbc::OperandType::Temp && rb.type == dxbc::OperandType::Temp && ra.Reg() == rb.Reg() && ra.SourceLane(0) == rb.SourceLane(0);
}
}  // namespace

void CollapseCtx::Commit(uint32_t sink_idx, CollapsedOp cop) const {
  claimed[sink_idx] = 1;
  for (uint8_t i = 0; i < cop.consumedCount; ++i) {
    const uint32_t ci = cop.consumedInsts[i];
    claimed[ci] = 1;
    info.fusedDefSkip[ci] = 1;
  }
  info.hasCollapse[sink_idx] = 1;
  info.collapsedOps[sink_idx] = cop;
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
  if (op.type != dxbc::OperandType::Immediate32 || op.modifier != dxbc::OperandModifier::None) {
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
                      const std::vector<dxbc::Operand>* rel_ops) {
  if (a.type != b.type || a.indexDims != b.indexDims || a.nonUniform != b.nonUniform || a.minPrecision != b.minPrecision) {
    return false;
  }
  if (a.type == dxbc::OperandType::Immediate32 || a.type == dxbc::OperandType::Null || a.type == dxbc::OperandType::ImmediateConstantBuffer) {
    return false;
  }
  for (uint8_t d = 0; d < a.indexDims && d < 3; ++d) {
    if (!RelIndexEqual(a.indices[d], b.indices[d], rel_ops)) {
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
                   const std::vector<dxbc::Operand>* rel_ops) {
  if (a.type == dxbc::OperandType::Immediate32 && b.type == dxbc::OperandType::Immediate32) {
    if (a.modifier != b.modifier) return false;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) != 0 && a.imm32[a.SourceLane(c)] != b.imm32[b.SourceLane(c)]) {
        return false;
      }
    }
    return true;
  }
  return a.modifier == b.modifier && OperandsSameBase(a, b, mask, rel_ops);
}

bool OperandsOppositeSign(const dxbc::Operand& a, const dxbc::Operand& b,
                          uint8_t mask,
                          const std::vector<dxbc::Operand>* rel_ops) {
  if (a.type == dxbc::OperandType::Immediate32 && b.type == dxbc::OperandType::Immediate32) {
    if (a.modifier != b.modifier) return false;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      if ((a.imm32[a.SourceLane(c)] ^ 0x80000000u) != b.imm32[b.SourceLane(c)]) {
        return false;
      }
    }
    return true;
  }
  if (!OperandsSameBase(a, b, mask, rel_ops)) return false;
  using M = dxbc::OperandModifier;
  return (a.modifier == M::Neg && b.modifier == M::None) || (a.modifier == M::None && b.modifier == M::Neg) || (a.modifier == M::AbsNeg && b.modifier == M::Abs) || (a.modifier == M::Abs && b.modifier == M::AbsNeg);
}

bool IsNegMod(dxbc::OperandModifier m) {
  return m == dxbc::OperandModifier::Neg || m == dxbc::OperandModifier::AbsNeg;
}

bool HasClobberBetween(const dxbc::Phase& phase, uint32_t start_inst,
                       uint32_t end_inst, const dxbc::Instruction& src_inst,
                       uint32_t op_idx, const uint32_t* skip_ids,
                       uint8_t skip_count,
                       const std::vector<dxbc::Operand>* rel_ops) {
  if (op_idx >= src_inst.numOperands) return true;
  const auto& op = src_inst.operands[op_idx];
  const bool check_self = (op.type == dxbc::OperandType::Temp || op.type == dxbc::OperandType::Output || op.type == dxbc::OperandType::IndexableTemp);
  const uint8_t rm = check_self ? ReadLaneMaskForOperand(op, 0xFu, false) : 0u;
  bool has_rel_temp = false;
  for (uint8_t d = 0; d < op.indexDims && d < 3; ++d) {
    const int32_t ri = op.indices[d].relOperandIdx;
    if (rel_ops && ri >= 0 && static_cast<size_t>(ri) < rel_ops->size() && (*rel_ops)[ri].type == dxbc::OperandType::Temp) {
      has_rel_temp = true;
    }
  }
  if (!check_self && !has_rel_temp) return false;
  for (uint32_t k = start_inst + 1; k < end_inst; ++k) {
    bool skipped = false;
    for (uint8_t si = 0; si < skip_count; ++si) {
      if (skip_ids[si] == k) {
        skipped = true;
        break;
      }
    }
    if (skipped) continue;
    if (check_self && InstructionClobbersOperand(phase.insts[k], op, rm)) {
      return true;
    }
    if (has_rel_temp) {
      for (uint8_t d = 0; d < op.indexDims && d < 3; ++d) {
        const int32_t ri = op.indices[d].relOperandIdx;
        if (ri >= 0 && static_cast<size_t>(ri) < rel_ops->size()) {
          const auto& rel_op = (*rel_ops)[ri];
          if (rel_op.type == dxbc::OperandType::Temp && InstructionClobbersOperand(phase.insts[k], rel_op, ReadLaneMaskForOperand(rel_op, 1u, true))) {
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
    default:                return 0;
  }
}

bool SameBaseVecLanes(const dxbc::Operand& a, const dxbc::Operand& b,
                      uint8_t a_mask, uint8_t b_lane_count,
                      const std::vector<dxbc::Operand>* rel_ops) {
  if (a.modifier != b.modifier || a.type != b.type || a.indexDims != b.indexDims || a.minPrecision != b.minPrecision || a.nonUniform != b.nonUniform || a.type == dxbc::OperandType::Immediate32 || a.type == dxbc::OperandType::Null || a.type == dxbc::OperandType::ImmediateConstantBuffer) {
    return false;
  }
  for (uint8_t d = 0; d < a.indexDims && d < 3; ++d) {
    if (!RelIndexEqual(a.indices[d], b.indices[d], rel_ops)) {
      return false;
    }
  }
  uint8_t k = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((a_mask & (1u << c)) == 0) continue;
    if (k >= b_lane_count || a.SourceLane(c) != b.SourceLane(k)) return false;
    ++k;
  }
  return k == b_lane_count;
}

bool FindSingleProducer(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t op_idx,
                        uint8_t read_mask, uint32_t expected_use_count,
                        bool allow_broadcast, bool allow_neg_mod,
                        uint32_t& out_prod_idx) {
  const auto& op = ctx.phase.insts[inst_idx].operands[op_idx];
  if (op.type != dxbc::OperandType::Temp) return false;
  if (!allow_neg_mod && op.modifier != dxbc::OperandModifier::None) return false;
  if (allow_neg_mod && op.modifier != dxbc::OperandModifier::Neg) return false;
  uint32_t prod_idx = INVALID_ID;
  bool first = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((read_mask & (1u << c)) == 0) continue;
    const uint8_t sl = op.SourceLane(c);
    if (!allow_broadcast && sl != c) return false;
    bool found_use = false;
    for (uint32_t ui : ctx.ul.instUses[inst_idx]) {
      const auto& u = ctx.uses[ui];
      if (u.opIdx != op_idx || u.lane != sl) continue;
      if (u.reachingDefs.size() != 1) return false;
      const uint32_t did = u.reachingDefs[0];
      if (ctx.defs[did].useCount != expected_use_count) return false;
      const uint32_t cand = ctx.defs[did].instIdx;
      if (cand >= inst_idx || ctx.claimed[cand] || ctx.cfg.instToBlock[cand] != ctx.cfg.instToBlock[inst_idx]) {
        return false;
      }
      if (ctx.defIdTable[DefSlotIdx(cand, 0, sl)] != did) return false;
      if (first) {
        prod_idx = cand;
        first = false;
      } else if (cand != prod_idx) {
        return false;
      }
      found_use = true;
      break;
    }
    if (!found_use) return false;
  }
  if (first || prod_idx == INVALID_ID) return false;
  if (ctx.phase.insts[prod_idx].operands[0].type != dxbc::OperandType::Temp) {
    return false;
  }
  if (!allow_broadcast && MaskForOperandWrite(ctx.phase.insts[prod_idx].operands[0]) != read_mask) {
    return false;
  }
  if (!IsDefaultPrec(ctx.phase.insts[prod_idx])) return false;
  out_prod_idx = prod_idx;
  return true;
}

bool SameSingleLaneProd(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t op_idx,
                        uint32_t expected_use_count, bool allow_neg_mod,
                        uint32_t& out_prod_idx) {
  const auto& op = ctx.phase.insts[inst_idx].operands[op_idx];
  if (op.type != dxbc::OperandType::Temp) return false;
  if (!allow_neg_mod && op.modifier != dxbc::OperandModifier::None) return false;
  if (allow_neg_mod && op.modifier != dxbc::OperandModifier::Neg) return false;
  const uint8_t sl = op.SourceLane(0);
  for (uint8_t c = 1; c < 4; ++c) {
    if (op.selMode == dxbc::OperandSelectionMode::Swizzle && op.SourceLane(c) != sl) {
      return false;
    }
  }
  uint32_t prod = INVALID_ID;
  if (!FindSingleProducer(ctx, inst_idx, op_idx, static_cast<uint8_t>(1u << sl),
                          expected_use_count, true, allow_neg_mod, prod)) {
    return false;
  }
  uint8_t prod_lane = 0;
  if (SingleMaskLane(MaskForOperandWrite(ctx.phase.insts[prod].operands[0]),
                     prod_lane)
          != 1
      || prod_lane != sl) {
    return false;
  }
  out_prod_idx = prod;
  return true;
}

bool CheckAddSubOperands(const dxbc::Instruction& add_inst,
                         uint8_t& out_neg_idx, uint8_t& out_pos_idx) {
  if (add_inst.opcode != dxbc::Opcode::Add || add_inst.saturate || !IsDefaultPrec(add_inst)) {
    return false;
  }
  const bool n1 = IsNegMod(add_inst.operands[1].modifier);
  const bool n2 = IsNegMod(add_inst.operands[2].modifier);
  if (n1 && !n2) {
    out_neg_idx = 1;
    out_pos_idx = 2;
    return true;
  }
  if (n2 && !n1) {
    out_neg_idx = 2;
    out_pos_idx = 1;
    return true;
  }
  return false;
}

void RunCollapsePass(const dxbc::DecodedShader& shader,
                     const dxbc::Phase& phase, const Cfg& cfg,
                     const std::vector<uint32_t>& def_id_table,
                     const std::vector<TypeDefRec>& defs,
                     const std::vector<TypeUseRec>& uses,
                     const std::vector<StorageBank>& def_banks,
                     Mode mode, PhaseTypeInfo& info,
                     std::vector<uint8_t>& out_claimed) {
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  out_claimed.assign(n, 0);
  info.hasCollapse.assign(n, 0);
  info.collapsedOps.clear();
  if (mode != Mode::Readable || info.hasSubroutines || n < 2) return;

  UseLookup ul(n, uses);
  std::vector<uint8_t> feeds_precise(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    if (info.MadNeedsPrecise(i) || phase.insts[i].preciseMask != 0) {
      feeds_precise[i] = 1;
    }
  }
  bool fp_changed = true;
  for (int iter = 0; fp_changed && iter < 16; ++iter) {
    fp_changed = false;
    for (const auto& u : uses) {
      if (!feeds_precise[u.instIdx]) continue;
      for (uint32_t rd : u.reachingDefs) {
        const uint32_t di = defs[rd].instIdx;
        if (!feeds_precise[di]) {
          feeds_precise[di] = 1;
          fp_changed = true;
        }
      }
    }
  }

  CollapseCtx ctx{shader, phase, cfg, def_id_table, defs, uses, def_banks, ul,
                  feeds_precise, info, out_claimed};

  for (uint32_t idx = n; idx-- > 0;) {
    if (out_claimed[idx]) continue;
    const auto& inst = phase.insts[idx];
    if (!IsDefaultPrec(inst) || inst.numOperands == 0) continue;
    const auto& dst = inst.operands[0];
    if (dst.type != dxbc::OperandType::Temp && dst.type != dxbc::OperandType::Output) {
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
