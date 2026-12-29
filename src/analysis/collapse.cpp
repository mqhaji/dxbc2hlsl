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
  if (a.rep == dxbc::IndexRep::IMM32 || a.rep == dxbc::IndexRep::IMM64) {
    return a.imm == b.imm;
  }
  if (!rel_ops || a.imm != b.imm) return false;
  if (a.rep != dxbc::IndexRep::RELATIVE && a.rep != dxbc::IndexRep::IMM32_PLUS_RELATIVE) {
    return false;
  }
  if (a.rel_operand_idx < 0 || b.rel_operand_idx < 0 || static_cast<size_t>(a.rel_operand_idx) >= rel_ops->size() || static_cast<size_t>(b.rel_operand_idx) >= rel_ops->size()) {
    return false;
  }
  const auto& ra = (*rel_ops)[a.rel_operand_idx];
  const auto& rb = (*rel_ops)[b.rel_operand_idx];
  return ra.type == dxbc::OperandType::TEMP && rb.type == dxbc::OperandType::TEMP && ra.Reg() == rb.Reg() && ra.SourceLane(0) == rb.SourceLane(0);
}
}  // namespace

void CollapseCtx::Commit(uint32_t sink_idx, CollapsedOp cop) const {
  claimed[sink_idx] = 1;
  for (uint8_t i = 0; i < cop.consumed_count; ++i) {
    const uint32_t ci = cop.consumed_insts[i];
    claimed[ci] = 1;
    info.fused_def_skip[ci] = 1;
  }
  info.has_collapse[sink_idx] = 1;
  info.collapsed_ops[sink_idx] = cop;
}

bool IsDefaultPrec(const dxbc::Instruction& inst) {
  if (inst.precise_mask != 0) return false;
  for (uint32_t i = 0; i < inst.num_operands; ++i) {
    if (inst.operands[i].min_precision != dxbc::MinPrecision::DEFAULT) {
      return false;
    }
  }
  return true;
}

bool IsImmScalarBits(const dxbc::Operand& op, uint8_t mask, uint32_t bits) {
  if (op.type != dxbc::OperandType::IMMEDIATE32 || op.modifier != dxbc::OperandModifier::NONE) {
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
  if (a.type != b.type || a.index_dims != b.index_dims || a.non_uniform != b.non_uniform || a.min_precision != b.min_precision) {
    return false;
  }
  if (a.type == dxbc::OperandType::IMMEDIATE32 || a.type == dxbc::OperandType::Null || a.type == dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER) {
    return false;
  }
  for (uint8_t d = 0; d < a.index_dims && d < 3; ++d) {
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
  if (a.type == dxbc::OperandType::IMMEDIATE32 && b.type == dxbc::OperandType::IMMEDIATE32) {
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
  if (a.type == dxbc::OperandType::IMMEDIATE32 && b.type == dxbc::OperandType::IMMEDIATE32) {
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
  return (a.modifier == M::NEG && b.modifier == M::NONE) || (a.modifier == M::NONE && b.modifier == M::NEG) || (a.modifier == M::ABS_NEG && b.modifier == M::ABS) || (a.modifier == M::ABS && b.modifier == M::ABS_NEG);
}

bool IsNegMod(dxbc::OperandModifier m) {
  return m == dxbc::OperandModifier::NEG || m == dxbc::OperandModifier::ABS_NEG;
}

bool HasClobberBetween(const dxbc::Phase& phase, uint32_t start_inst,
                       uint32_t end_inst, const dxbc::Instruction& src_inst,
                       uint32_t op_idx, const uint32_t* skip_ids,
                       uint8_t skip_count,
                       const std::vector<dxbc::Operand>* rel_ops) {
  if (op_idx >= src_inst.num_operands) return true;
  const auto& op = src_inst.operands[op_idx];
  const bool check_self = (op.type == dxbc::OperandType::TEMP || op.type == dxbc::OperandType::OUTPUT || op.type == dxbc::OperandType::INDEXABLE_TEMP);
  const uint8_t rm = check_self ? ReadLaneMaskForOperand(op, 0xFu, false) : 0u;
  bool has_rel_temp = false;
  for (uint8_t d = 0; d < op.index_dims && d < 3; ++d) {
    const int32_t ri = op.indices[d].rel_operand_idx;
    if (rel_ops && ri >= 0 && static_cast<size_t>(ri) < rel_ops->size() && (*rel_ops)[ri].type == dxbc::OperandType::TEMP) {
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
      for (uint8_t d = 0; d < op.index_dims && d < 3; ++d) {
        const int32_t ri = op.indices[d].rel_operand_idx;
        if (ri >= 0 && static_cast<size_t>(ri) < rel_ops->size()) {
          const auto& rel_op = (*rel_ops)[ri];
          if (rel_op.type == dxbc::OperandType::TEMP && InstructionClobbersOperand(phase.insts[k], rel_op, ReadLaneMaskForOperand(rel_op, 1u, true))) {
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
    case dxbc::Opcode::DP2: return 2;
    case dxbc::Opcode::DP3: return 3;
    case dxbc::Opcode::DP4: return 4;
    default:                return 0;
  }
}

bool SameBaseVecLanes(const dxbc::Operand& a, const dxbc::Operand& b,
                      uint8_t a_mask, uint8_t b_lane_count,
                      const std::vector<dxbc::Operand>* rel_ops) {
  if (a.modifier != b.modifier || a.type != b.type || a.index_dims != b.index_dims || a.min_precision != b.min_precision || a.non_uniform != b.non_uniform || a.type == dxbc::OperandType::IMMEDIATE32 || a.type == dxbc::OperandType::Null || a.type == dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER) {
    return false;
  }
  for (uint8_t d = 0; d < a.index_dims && d < 3; ++d) {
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
  if (op.type != dxbc::OperandType::TEMP) return false;
  if (!allow_neg_mod && op.modifier != dxbc::OperandModifier::NONE) return false;
  if (allow_neg_mod && op.modifier != dxbc::OperandModifier::NEG) return false;
  uint32_t prod_idx = INVALID_ID;
  bool first = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((read_mask & (1u << c)) == 0) continue;
    const uint8_t sl = op.SourceLane(c);
    if (!allow_broadcast && sl != c) return false;
    bool found_use = false;
    for (uint32_t ui : ctx.ul.Uses(inst_idx)) {
      const auto& u = ctx.uses[ui];
      if (u.op_idx != op_idx || u.lane != sl) continue;
      if (u.reaching_defs.size() != 1) return false;
      const uint32_t did = u.reaching_defs[0];
      if (ctx.defs[did].use_count != expected_use_count) return false;
      const uint32_t cand = ctx.defs[did].inst_idx;
      if (cand >= inst_idx || ctx.claimed[cand] || ctx.cfg.inst_to_block[cand] != ctx.cfg.inst_to_block[inst_idx]) {
        return false;
      }
      if (ctx.def_id_table[DefSlotIdx(cand, 0, sl)] != did) return false;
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
  if (ctx.phase.insts[prod_idx].operands[0].type != dxbc::OperandType::TEMP) {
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
                        uint8_t active_mask, uint32_t expected_use_count,
                        bool allow_neg_mod, uint32_t& out_prod_idx) {
  const auto& op = ctx.phase.insts[inst_idx].operands[op_idx];
  if (op.type != dxbc::OperandType::TEMP) return false;
  if (!allow_neg_mod && op.modifier != dxbc::OperandModifier::NONE) return false;
  if (allow_neg_mod && op.modifier != dxbc::OperandModifier::NEG) return false;
  uint8_t first_lane = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((active_mask & (1u << c)) != 0) {
      first_lane = c;
      break;
    }
  }
  const uint8_t sl = op.SourceLane(first_lane);
  if (op.sel_mode == dxbc::OperandSelectionMode::SWIZZLE) {
    for (uint8_t c = 0; c < 4; ++c) {
      if ((active_mask & (1u << c)) != 0 && op.SourceLane(c) != sl) {
        return false;
      }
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

bool FindProducerMatch(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t op_idx,
                       uint8_t read_mask, uint32_t expected_use_count,
                       bool allow_neg_mod, uint32_t& out_prod_idx,
                       uint8_t& out_prod_mask) {
  uint8_t dst_lane = 0;
  if (SingleMaskLane(read_mask, dst_lane) == 1) {
    const auto& op = ctx.phase.insts[inst_idx].operands[op_idx];
    if (op.type != dxbc::OperandType::TEMP) return false;
    if (!allow_neg_mod && op.modifier != dxbc::OperandModifier::NONE) return false;
    if (allow_neg_mod && op.modifier != dxbc::OperandModifier::NEG) return false;
    const uint8_t sl = op.SourceLane(dst_lane);
    for (uint32_t ui : ctx.ul.Uses(inst_idx)) {
      const auto& u = ctx.uses[ui];
      if (u.op_idx != op_idx || u.lane != sl) continue;
      if (u.reaching_defs.size() != 1) return false;
      const uint32_t did = u.reaching_defs[0];
      if (ctx.defs[did].use_count != expected_use_count) return false;
      const uint32_t cand = ctx.defs[did].inst_idx;
      if (cand >= inst_idx || ctx.claimed[cand] || ctx.cfg.inst_to_block[cand] != ctx.cfg.inst_to_block[inst_idx]) {
        return false;
      }
      if (ctx.def_id_table[DefSlotIdx(cand, 0, sl)] != did) return false;
      const auto& prod_inst = ctx.phase.insts[cand];
      if (prod_inst.operands[0].type != dxbc::OperandType::TEMP || !IsDefaultPrec(prod_inst)) {
        return false;
      }
      uint8_t prod_lane = 0;
      if (SingleMaskLane(MaskForOperandWrite(prod_inst.operands[0]), prod_lane) != 1 || prod_lane != sl) {
        return false;
      }
      out_prod_idx = cand;
      out_prod_mask = static_cast<uint8_t>(1u << sl);
      return true;
    }
    return false;
  }
  if (!FindSingleProducer(ctx, inst_idx, op_idx, read_mask, expected_use_count,
                          false, allow_neg_mod, out_prod_idx)) {
    return false;
  }
  out_prod_mask = read_mask;
  return true;
}

bool CheckAddSubOperands(const dxbc::Instruction& add_inst,
                         uint8_t& out_neg_idx, uint8_t& out_pos_idx) {
  if (add_inst.opcode != dxbc::Opcode::ADD || add_inst.saturate || !IsDefaultPrec(add_inst)) {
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

bool IsDefBoolOnly(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t lane) {
  const size_t slot = DefSlotIdx(inst_idx, 0, lane);
  if (slot >= ctx.def_id_table.size()) return false;
  const uint32_t did = ctx.def_id_table[slot];
  return did != INVALID_ID && did < ctx.def_bool_only_uses.size() && ctx.def_bool_only_uses[did] != 0;
}

bool IsDefFloatOnly(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t lane) {
  const size_t slot = DefSlotIdx(inst_idx, 0, lane);
  if (slot >= ctx.def_id_table.size()) return false;
  const uint32_t did = ctx.def_id_table[slot];
  return did != INVALID_ID && did < ctx.def_float_only_uses.size() && ctx.def_float_only_uses[did] != 0;
}

bool IsMaskAllCmpDefs(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t op_idx,
                      uint8_t mask) {
  const auto& op = ctx.phase.insts[inst_idx].operands[op_idx];
  if (op.type != dxbc::OperandType::TEMP || op.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const uint8_t sl = op.SourceLane(c);
    bool found = false;
    for (uint32_t ui : ctx.ul.Uses(inst_idx)) {
      const auto& u = ctx.uses[ui];
      if (u.op_idx != op_idx || u.lane != sl) continue;
      if (u.reaching_defs.empty()) return false;
      for (uint32_t rd : u.reaching_defs) {
        if (!ctx.defs[rd].is_cmp) return false;
      }
      found = true;
      break;
    }
    if (!found) return false;
  }
  return true;
}

void RunCollapsePass(const dxbc::DecodedShader& shader,
                     const dxbc::Phase& phase, const Cfg& cfg,
                     const SignatureLayout& sigs,
                     const std::vector<uint32_t>& def_id_table,
                     const std::vector<TypeDefRec>& defs,
                     const std::vector<TypeUseRec>& uses,
                     const std::vector<StorageBank>& def_banks,
                     Mode mode, PhaseTypeInfo& info,
                     std::vector<uint8_t>& out_claimed) {
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  out_claimed.assign(n, 0);
  info.has_collapse.assign(n, 0);
  info.collapsed_ops.clear();
  if (mode != Mode::READABLE || info.has_subroutines || n < 2) return;

  UseLookup ul(n, uses);
  std::vector<uint8_t> feeds_precise(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    if (info.MadNeedsPrecise(i) || phase.insts[i].precise_mask != 0) {
      feeds_precise[i] = 1;
    }
  }
  bool fp_changed = true;
  for (int iter = 0; fp_changed && iter < 16; ++iter) {
    fp_changed = false;
    for (const auto& u : uses) {
      if (!feeds_precise[u.inst_idx]) continue;
      for (uint32_t rd : u.reaching_defs) {
        const uint32_t di = defs[rd].inst_idx;
        if (!feeds_precise[di]) {
          feeds_precise[di] = 1;
          fp_changed = true;
        }
      }
    }
  }

  std::vector<uint8_t> def_bool_only_uses(defs.size(), 0);
  std::vector<uint8_t> def_float_only_uses(defs.size(), 0);
  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (defs[d].use_count > 0) {
      def_bool_only_uses[d] = 1;
      def_float_only_uses[d] = 1;
    }
  }
  for (const auto& u : uses) {
    for (uint32_t rd : u.reaching_defs) {
      if (u.is_rel_index || !u.bool_only_use) {
        def_bool_only_uses[rd] = 0;
      }
      if (u.is_rel_index || u.wants_raw_bits || u.flags != FLAG_F) {
        def_float_only_uses[rd] = 0;
      }
    }
  }

  CollapseCtx ctx{shader, phase, cfg, sigs, def_id_table, defs, uses, def_banks, ul,
                  feeds_precise, def_bool_only_uses, def_float_only_uses, info,
                  out_claimed};

  for (uint32_t idx = n; idx-- > 0;) {
    if (out_claimed[idx]) continue;
    const auto& inst = phase.insts[idx];
    if (!IsDefaultPrec(inst) || inst.num_operands == 0) continue;
    const auto& dst = inst.operands[0];
    if (dst.type != dxbc::OperandType::TEMP && dst.type != dxbc::OperandType::OUTPUT) {
      continue;
    }
    const uint8_t mask = dst.write_mask & 0xFu;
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
    if (TryMatchAnyAllCmp(ctx, idx, mask)) continue;
    if (TryMatchBoolMaskOp(ctx, idx, mask)) continue;
    if (TryMatchFirstBitHigh(ctx, idx, mask)) continue;
    TryMatchSaturateClamp(ctx, idx, mask);
  }
}

}  // namespace dxbc2hlsl::analysis
