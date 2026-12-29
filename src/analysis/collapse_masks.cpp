// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/collapse_internal.h"

#include <cstring>

namespace dxbc2hlsl::analysis {

// 8. Step (2-op): ge t, x, edge; and dst, t, 0x3f800000u  OR  movc dst, t, 1.0, 0.0
bool TryMatchStep(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  uint8_t t_op = 0;
  if (inst.opcode == dxbc::Opcode::AND) {
    if (IsImmScalarBits(inst.operands[2], mask, 0x3F800000u))
      t_op = 1;
    else if (IsImmScalarBits(inst.operands[1], mask, 0x3F800000u))
      t_op = 2;
  } else if (inst.opcode == dxbc::Opcode::MOV_C) {
    if (IsImmScalarBits(inst.operands[2], mask, 0x3F800000u) && IsImmScalarBits(inst.operands[3], mask, 0u)) {
      t_op = 1;
    }
  }
  if (t_op == 0) return false;
  uint32_t ge_idx = 0;
  uint8_t ge_mask = 0;
  if (!FindProducerMatch(ctx, idx, t_op, mask, 1, false, ge_idx, ge_mask)) {
    return false;
  }
  const auto& ge_i = ctx.phase.insts[ge_idx];
  const uint32_t skip[1] = {ge_idx};
  if (ge_i.opcode != dxbc::Opcode::GE || HasClobberBetween(ctx.phase, ge_idx, idx, ge_i, 1, skip, 1) || HasClobberBetween(ctx.phase, ge_idx, idx, ge_i, 2, skip, 1)) {
    return false;
  }
  CollapsedOp cop;
  cop.kind = CollapseKind::STEP;
  cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
  cop.arg_count = 2;
  cop.args[0] = {ge_idx, 2, ge_mask, false, false};
  cop.args[1] = {ge_idx, 1, ge_mask, false, false};
  cop.consumed_insts[0] = ge_idx;
  cop.consumed_count = 1;
  ctx.Commit(idx, cop);
  return true;
}

// 8b. SelectZero (2-op or 3-op): cmp t, a, b; [unary u, x;] and dst, t, val -> (a cmp b) ? val : 0.0
bool TryMatchMaskSelectZero(const CollapseCtx& ctx, uint32_t idx,
                            uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::AND) return false;

  auto is_pure_float_unary = [](dxbc::Opcode op) -> bool {
    switch (op) {
      case dxbc::Opcode::SQRT:
      case dxbc::Opcode::RSQ:
      case dxbc::Opcode::RCP:
      case dxbc::Opcode::EXP:
      case dxbc::Opcode::LOG:
      case dxbc::Opcode::FRC:
      case dxbc::Opcode::ROUND_NE:
      case dxbc::Opcode::ROUND_NI:
      case dxbc::Opcode::ROUND_PI:
      case dxbc::Opcode::ROUND_Z:
        return true;
      default:
        return false;
    }
  };

  uint8_t dummy_lane = 0;
  const bool is_scalar = (SingleMaskLane(mask, dummy_lane) == 1);

  // Subcase C: v_frontFace & 0x3f800000u -> v_frontFace ? 1.0 : 0.0
  if (is_scalar) {
    for (int swap = 0; swap < 2; ++swap) {
      const uint8_t ff_op_idx = swap == 0 ? 1 : 2;
      const uint8_t one_op_idx = swap == 0 ? 2 : 1;
      if (!IsImmScalarBits(inst.operands[one_op_idx], mask, 0x3F800000u)) continue;
      const auto& ff_op = inst.operands[ff_op_idx];
      if (ff_op.type != dxbc::OperandType::INPUT || ff_op.modifier != dxbc::OperandModifier::NONE) {
        continue;
      }
      const auto* f = ctx.sigs.FindInput(ff_op.Reg(), ff_op.SourceLane(dummy_lane));
      if (!f || f->sys_val != dxbc::SystemValue::IS_FRONT_FACE) continue;
      CollapsedOp cop;
      cop.kind = CollapseKind::SELECT_ZERO;
      cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
      cop.cmp_opcode = 0;
      cop.select_one_float = true;
      cop.arg_count = 1;
      cop.args[0] = {idx, ff_op_idx, mask, false, false};
      cop.consumed_count = 0;
      ctx.Commit(idx, cop);
      return true;
    }
  }

  auto dst_all_float_only = [&]() -> bool {
    const auto& dst = inst.operands[0];
    if (dst.type == dxbc::OperandType::OUTPUT) {
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const auto* f = ctx.sigs.FindOutput(dst.Reg(), c);
        if (!f || f->type != ValueType::FLOAT32) return false;
      }
      return true;
    }
    if (dst.type != dxbc::OperandType::TEMP) return false;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      if (!IsDefFloatOnly(ctx, idx, c)) return false;
    }
    return true;
  };

  auto try_val_with_cmp = [&](uint8_t cmp_op, uint8_t val_op,
                              bool single_use_cmp, uint32_t cmp_idx,
                              uint8_t cmp_mask) -> bool {
    const auto& val_operand = inst.operands[val_op];
    if (single_use_cmp) {
      const auto& cmp_i = ctx.phase.insts[cmp_idx];
      if (!IsComparisonOpcode(cmp_i.opcode) || cmp_i.saturate) return false;
      if (cmp_i.opcode == dxbc::Opcode::GE && IsImmScalarBits(val_operand, mask, 0x3F800000u)) {
        return false;
      }
    }
    // Never collapse if val is itself a comparison mask.
    if (val_operand.type == dxbc::OperandType::TEMP) {
      bool is_cmp = false;
      for (uint32_t ui : ctx.ul.Uses(idx)) {
        const auto& u = ctx.uses[ui];
        if (u.op_idx == val_op && !u.reaching_defs.empty() && ctx.defs[u.reaching_defs[0]].is_cmp) {
          is_cmp = true;
          break;
        }
      }
      if (is_cmp) return false;
    }

    // Subcase B: val is produced by a single-use pure float unary op (e.g. sqrt)
    // or binary mul/div/add when !feeds_precise.
    uint32_t val_prod_idx = 0;
    const bool found_val_prod =
        is_scalar ? SameSingleLaneProd(ctx, idx, val_op, mask, 1, false, val_prod_idx)
                  : FindSingleProducer(ctx, idx, val_op, mask, 1, false, false,
                                       val_prod_idx);
    if (found_val_prod) {
      const auto& val_prod_i = ctx.phase.insts[val_prod_idx];
      const uint8_t val_mask = MaskForOperandWrite(val_prod_i.operands[0]);
      const bool is_unary = is_pure_float_unary(val_prod_i.opcode);
      const bool is_bin = (val_prod_i.opcode == dxbc::Opcode::MUL || val_prod_i.opcode == dxbc::Opcode::DIV || val_prod_i.opcode == dxbc::Opcode::ADD) && !ctx.feeds_precise[idx];
      if ((!single_use_cmp || val_prod_idx != cmp_idx) && (is_unary || is_bin) && IsDefaultPrec(val_prod_i) && !val_prod_i.saturate) {
        uint32_t skip[2] = {};
        uint8_t skip_n = 0;
        if (single_use_cmp) skip[skip_n++] = cmp_idx;
        skip[skip_n++] = val_prod_idx;
        const bool cmp_ok = !single_use_cmp || (!HasClobberBetween(ctx.phase, cmp_idx, idx, ctx.phase.insts[cmp_idx], 1, skip, skip_n, &ctx.shader.relative_operands) && !HasClobberBetween(ctx.phase, cmp_idx, idx, ctx.phase.insts[cmp_idx], 2, skip, skip_n, &ctx.shader.relative_operands));
        if (cmp_ok
            && !HasClobberBetween(ctx.phase, val_prod_idx, idx, val_prod_i, 1, skip,
                                  skip_n, &ctx.shader.relative_operands)
            && (!is_bin || !HasClobberBetween(ctx.phase, val_prod_idx, idx, val_prod_i, 2, skip, skip_n, &ctx.shader.relative_operands))) {
          CollapsedOp cop;
          cop.kind = CollapseKind::SELECT_ZERO;
          cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
          cop.cmp_opcode = single_use_cmp
                               ? static_cast<uint16_t>(ctx.phase.insts[cmp_idx].opcode)
                               : 0;
          cop.val_opcode = static_cast<uint16_t>(val_prod_i.opcode);
          cop.val_saturate = val_prod_i.saturate;
          if (single_use_cmp) {
            cop.args[0] = {cmp_idx, 1, cmp_mask, false, false};
            cop.args[1] = {cmp_idx, 2, cmp_mask, false, false};
          } else {
            cop.args[0] = {idx, cmp_op, mask, false, false};
          }
          cop.args[2] = {val_prod_idx, 1, val_mask, false, false};
          if (is_bin) {
            cop.args[3] = {val_prod_idx, 2, val_mask, false, false};
            cop.arg_count = 4;
          } else {
            cop.arg_count = 3;
          }
          for (uint8_t k = 0; k < skip_n; ++k) cop.consumed_insts[k] = skip[k];
          cop.consumed_count = skip_n;
          ctx.Commit(idx, cop);
          return true;
        }
      }
    }

    // Subcase A: direct known Float32 temp or non-subnormal float immediate.
    bool val_is_float = false;
    if (val_operand.type == dxbc::OperandType::TEMP && val_operand.modifier == dxbc::OperandModifier::NONE) {
      val_is_float = true;
      for (uint8_t c = 0; c < 4 && val_is_float; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const uint8_t sl = val_operand.SourceLane(c);
        bool found = false;
        for (uint32_t ui : ctx.ul.Uses(idx)) {
          const auto& u = ctx.uses[ui];
          if (u.op_idx != val_op || u.lane != sl) continue;
          if (u.reaching_defs.empty()) {
            val_is_float = false;
            break;
          }
          for (uint32_t rd : u.reaching_defs) {
            if (ctx.def_banks[rd] != StorageBank::FLOAT32) {
              val_is_float = false;
              break;
            }
          }
          found = true;
          break;
        }
        if (!found) val_is_float = false;
      }
    } else if (val_operand.type == dxbc::OperandType::IMMEDIATE32 && val_operand.modifier == dxbc::OperandModifier::NONE) {
      val_is_float = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const uint32_t bits = val_operand.imm32[val_operand.SourceLane(c)];
        if (bits != 0u && IsSubnormalOrRawIntBits(bits)) {
          val_is_float = false;
          break;
        }
      }
    }
    if (!val_is_float) return false;

    if (single_use_cmp) {
      const uint32_t skip1[1] = {cmp_idx};
      if (HasClobberBetween(ctx.phase, cmp_idx, idx, ctx.phase.insts[cmp_idx], 1, skip1, 1,
                            &ctx.shader.relative_operands)
          || HasClobberBetween(ctx.phase, cmp_idx, idx, ctx.phase.insts[cmp_idx], 2, skip1, 1,
                               &ctx.shader.relative_operands)) {
        return false;
      }
    }
    CollapsedOp cop;
    cop.kind = CollapseKind::SELECT_ZERO;
    cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
    cop.cmp_opcode = single_use_cmp
                         ? static_cast<uint16_t>(ctx.phase.insts[cmp_idx].opcode)
                         : 0;
    cop.val_opcode = static_cast<uint16_t>(dxbc::Opcode::NOP);
    cop.arg_count = 3;
    if (single_use_cmp) {
      cop.args[0] = {cmp_idx, 1, cmp_mask, false, false};
      cop.args[1] = {cmp_idx, 2, cmp_mask, false, false};
      cop.consumed_insts[0] = cmp_idx;
      cop.consumed_count = 1;
    } else {
      cop.args[0] = {idx, cmp_op, mask, false, false};
      cop.consumed_count = 0;
    }
    cop.args[2] = {idx, val_op, mask, false, false};
    ctx.Commit(idx, cop);
    return true;
  };

  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t cmp_op = swap == 0 ? 1 : 2;
    const uint8_t val_op = swap == 0 ? 2 : 1;
    uint32_t cmp_idx = 0;
    const bool found_cmp =
        is_scalar ? SameSingleLaneProd(ctx, idx, cmp_op, mask, 1, false, cmp_idx)
                  : FindSingleProducer(ctx, idx, cmp_op, mask, 1, false, false,
                                       cmp_idx);
    if (found_cmp) {
      const auto& cmp_i = ctx.phase.insts[cmp_idx];
      const uint8_t cmp_mask = MaskForOperandWrite(cmp_i.operands[0]);
      if (try_val_with_cmp(cmp_op, val_op, true, cmp_idx, cmp_mask)) {
        return true;
      }
    }
  }
  // Multi-use comparison mask fallback when the sink is only used as a float.
  if (dst_all_float_only()) {
    for (int swap = 0; swap < 2; ++swap) {
      const uint8_t cmp_op = swap == 0 ? 1 : 2;
      const uint8_t val_op = swap == 0 ? 2 : 1;
      if (IsMaskAllCmpDefs(ctx, idx, cmp_op, mask) && try_val_with_cmp(cmp_op, val_op, false, 0, mask)) {
        return true;
      }
    }
  }
  return false;
}

// 8c. Any/All reduction over all lanes of a single vector comparison:
//     or/and tree [+ optional trailing & 0xffffffffu] -> any(lhs op rhs) / all(lhs op rhs)
bool TryMatchAnyAllCmp(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  uint8_t dst_lane = 0;
  if (SingleMaskLane(mask, dst_lane) != 1) return false;
  const auto& sink_i = ctx.phase.insts[idx];

  uint32_t root_idx = idx;
  uint32_t consumed[6] = {};
  uint8_t consumed_count = 0;

  if (sink_i.opcode == dxbc::Opcode::AND && !sink_i.saturate && IsDefaultPrec(sink_i)) {
    uint8_t inner_op = 0;
    if (IsImmScalarBits(sink_i.operands[2], mask, 0xFFFFFFFFu)) {
      inner_op = 1;
    } else if (IsImmScalarBits(sink_i.operands[1], mask, 0xFFFFFFFFu)) {
      inner_op = 2;
    }
    if (inner_op != 0) {
      uint32_t prod = 0;
      if (!SameSingleLaneProd(ctx, idx, inner_op, mask, 1, false, prod)) return false;
      root_idx = prod;
      consumed[consumed_count++] = root_idx;
    }
  }

  const auto& root_i = ctx.phase.insts[root_idx];
  if ((root_i.opcode != dxbc::Opcode::OR && root_i.opcode != dxbc::Opcode::AND) || root_i.saturate || !IsDefaultPrec(root_i)) {
    return false;
  }
  const dxbc::Opcode red_op = root_i.opcode;
  const bool is_any = (red_op == dxbc::Opcode::OR);
  uint32_t cmp_idx = 0;
  bool have_cmp = false;
  uint8_t seen_lanes = 0;
  uint8_t red_count = 1;

  auto collect = [&](auto&& self, uint32_t cur_idx, uint8_t cur_op_idx,
                     uint8_t cur_lane, int depth) -> bool {
    if (depth > 3) return false;
    const auto& op = ctx.phase.insts[cur_idx].operands[cur_op_idx];
    if (op.type != dxbc::OperandType::TEMP || op.modifier != dxbc::OperandModifier::NONE) {
      return false;
    }
    bool found_use = false;
    uint32_t did = 0;
    for (uint32_t ui : ctx.ul.Uses(cur_idx)) {
      const auto& u = ctx.uses[ui];
      if (u.op_idx != cur_op_idx || u.lane != cur_lane) continue;
      if (u.reaching_defs.size() != 1) return false;
      did = u.reaching_defs[0];
      found_use = true;
      break;
    }
    if (!found_use || ctx.defs[did].use_count != 1) return false;
    const uint32_t prod_idx = ctx.defs[did].inst_idx;
    if (prod_idx >= cur_idx || ctx.claimed[prod_idx] || ctx.cfg.inst_to_block[prod_idx] != ctx.cfg.inst_to_block[idx]) {
      return false;
    }
    const auto& prod_i = ctx.phase.insts[prod_idx];
    if (!IsDefaultPrec(prod_i) || prod_i.saturate) return false;

    if (IsComparisonOpcode(prod_i.opcode) && prod_i.opcode != dxbc::Opcode::CHECK_ACCESS_FULLY_MAPPED) {
      if (!have_cmp) {
        cmp_idx = prod_idx;
        have_cmp = true;
      } else if (cmp_idx != prod_idx) {
        return false;
      }
      if ((seen_lanes & (1u << cur_lane)) != 0) return false;
      seen_lanes |= static_cast<uint8_t>(1u << cur_lane);
      return true;
    }

    if (prod_i.opcode == red_op && red_count < 3) {
      if (consumed_count >= 5) return false;
      bool already = false;
      for (uint8_t k = 0; k < consumed_count; ++k) {
        if (consumed[k] == prod_idx) already = true;
      }
      if (!already) {
        consumed[consumed_count++] = prod_idx;
        ++red_count;
      }
      const uint8_t l1 = prod_i.operands[1].SourceLane(cur_lane);
      const uint8_t l2 = prod_i.operands[2].SourceLane(cur_lane);
      return self(self, prod_idx, 1, l1, depth + 1) && self(self, prod_idx, 2, l2, depth + 1);
    }
    return false;
  };

  uint8_t root_lane = 0;
  if (SingleMaskLane(MaskForOperandWrite(root_i.operands[0]), root_lane) != 1) {
    return false;
  }
  const uint8_t l1 = root_i.operands[1].SourceLane(root_lane);
  const uint8_t l2 = root_i.operands[2].SourceLane(root_lane);
  if (!collect(collect, root_idx, 1, l1, 0) || !collect(collect, root_idx, 2, l2, 0)) {
    return false;
  }
  if (!have_cmp) return false;
  const auto& cmp_i = ctx.phase.insts[cmp_idx];
  const uint8_t cmp_mask = MaskForOperandWrite(cmp_i.operands[0]);
  if (MaskLaneCount(cmp_mask) < 2 || seen_lanes != cmp_mask) return false;
  if (consumed_count >= 6) return false;
  consumed[consumed_count++] = cmp_idx;

  if (HasClobberBetween(ctx.phase, cmp_idx, idx, cmp_i, 1, consumed,
                        consumed_count, &ctx.shader.relative_operands)
      || HasClobberBetween(ctx.phase, cmp_idx, idx, cmp_i, 2, consumed,
                           consumed_count, &ctx.shader.relative_operands)) {
    return false;
  }

  CollapsedOp cop;
  cop.kind = is_any ? CollapseKind::ANY_CMP : CollapseKind::ALL_CMP;
  cop.value_type = static_cast<uint8_t>(ValueType::BOOL);
  cop.cmp_opcode = static_cast<uint16_t>(cmp_i.opcode);
  cop.arg_count = 2;
  cop.args[0] = {cmp_idx, 1, cmp_mask, false, false};
  cop.args[1] = {cmp_idx, 2, cmp_mask, false, false};
  std::memcpy(cop.consumed_insts, consumed,
              static_cast<size_t>(consumed_count) * sizeof(uint32_t));
  cop.consumed_count = consumed_count;
  ctx.Commit(idx, cop);
  return true;
}

// 8d. Scalar boolean mask pair: (cmp1 & cmp2) / (cmp1 | cmp2) [+ optional & 0x3f800000u]
bool TryMatchBoolMaskOp(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  uint8_t dst_lane = 0;
  if (SingleMaskLane(mask, dst_lane) != 1) return false;
  const auto& sink_i = ctx.phase.insts[idx];
  if ((sink_i.opcode != dxbc::Opcode::AND && sink_i.opcode != dxbc::Opcode::OR) || sink_i.saturate || !IsDefaultPrec(sink_i)) {
    return false;
  }

  auto try_pair = [&](uint32_t root_idx, uint8_t root_mask,
                      bool select_one_float) -> bool {
    const auto& root_i = ctx.phase.insts[root_idx];
    if ((root_i.opcode != dxbc::Opcode::AND && root_i.opcode != dxbc::Opcode::OR) || root_i.saturate || !IsDefaultPrec(root_i)) {
      return false;
    }
    uint32_t c1_idx = 0, c2_idx = 0;
    uint8_t c1_mask = 0, c2_mask = 0;
    if (!FindProducerMatch(ctx, root_idx, 1, root_mask, 1, false, c1_idx, c1_mask) || !FindProducerMatch(ctx, root_idx, 2, root_mask, 1, false, c2_idx, c2_mask)) {
      return false;
    }
    if (c1_idx == c2_idx) return false;
    const auto& c1_i = ctx.phase.insts[c1_idx];
    const auto& c2_i = ctx.phase.insts[c2_idx];
    if (!IsComparisonOpcode(c1_i.opcode) || c1_i.opcode == dxbc::Opcode::CHECK_ACCESS_FULLY_MAPPED || c1_i.saturate) {
      return false;
    }
    if (!IsComparisonOpcode(c2_i.opcode) || c2_i.opcode == dxbc::Opcode::CHECK_ACCESS_FULLY_MAPPED || c2_i.saturate) {
      return false;
    }
    uint32_t skip[3] = {c1_idx, c2_idx, 0};
    uint8_t skip_n = 2;
    if (select_one_float) skip[skip_n++] = root_idx;
    if (HasClobberBetween(ctx.phase, c1_idx, idx, c1_i, 1, skip, skip_n,
                          &ctx.shader.relative_operands)
        || HasClobberBetween(ctx.phase, c1_idx, idx, c1_i, 2, skip, skip_n,
                             &ctx.shader.relative_operands)
        || HasClobberBetween(ctx.phase, c2_idx, idx, c2_i, 1, skip, skip_n,
                             &ctx.shader.relative_operands)
        || HasClobberBetween(ctx.phase, c2_idx, idx, c2_i, 2, skip, skip_n,
                             &ctx.shader.relative_operands)) {
      return false;
    }
    CollapsedOp cop;
    cop.kind = (root_i.opcode == dxbc::Opcode::AND) ? CollapseKind::BOOL_AND
                                                    : CollapseKind::BOOL_OR;
    cop.value_type = static_cast<uint8_t>(select_one_float ? ValueType::FLOAT32
                                                           : ValueType::BOOL);
    cop.cmp_opcode = static_cast<uint16_t>(c1_i.opcode);
    cop.cmp_opcode2 = static_cast<uint16_t>(c2_i.opcode);
    cop.select_one_float = select_one_float;
    cop.arg_count = 4;
    cop.args[0] = {c1_idx, 1, c1_mask, false, false};
    cop.args[1] = {c1_idx, 2, c1_mask, false, false};
    cop.args[2] = {c2_idx, 1, c2_mask, false, false};
    cop.args[3] = {c2_idx, 2, c2_mask, false, false};
    for (uint8_t k = 0; k < skip_n; ++k) cop.consumed_insts[k] = skip[k];
    cop.consumed_count = skip_n;
    ctx.Commit(idx, cop);
    return true;
  };

  // Case B: (cmp1 &/| cmp2) & 0x3f800000u -> ((c1) &&/|| (c2)) ? 1.0 : 0.0
  if (sink_i.opcode == dxbc::Opcode::AND) {
    uint8_t inner_op = 0;
    if (IsImmScalarBits(sink_i.operands[2], mask, 0x3F800000u)) {
      inner_op = 1;
    } else if (IsImmScalarBits(sink_i.operands[1], mask, 0x3F800000u)) {
      inner_op = 2;
    }
    if (inner_op != 0) {
      uint32_t inner_idx = 0;
      uint8_t inner_mask = 0;
      if (FindProducerMatch(ctx, idx, inner_op, mask, 1, false, inner_idx,
                            inner_mask)
          && try_pair(inner_idx, inner_mask, true)) {
        return true;
      }
    }
  }

  // Case A: cmp1 &/| cmp2 directly -> (c1) &&/|| (c2)
  if (try_pair(idx, mask, false)) return true;

  // Hybrid fallbacks only when every consumer of this AND/OR is bool-only.
  if (!IsDefBoolOnly(ctx, idx, dst_lane)) return false;

  // Subcase A1: 1 single-use comparison + 1 non-immediate operand.
  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t cmp_op_idx = swap == 0 ? 1 : 2;
    const uint8_t other_op_idx = swap == 0 ? 2 : 1;
    const auto& other_op = sink_i.operands[other_op_idx];
    if (other_op.type == dxbc::OperandType::IMMEDIATE32 || other_op.modifier != dxbc::OperandModifier::NONE) {
      continue;
    }
    uint32_t c_idx = 0;
    uint8_t c_mask = 0;
    if (!FindProducerMatch(ctx, idx, cmp_op_idx, mask, 1, false, c_idx, c_mask)) {
      continue;
    }
    const auto& c_i = ctx.phase.insts[c_idx];
    if (!IsComparisonOpcode(c_i.opcode) || c_i.opcode == dxbc::Opcode::CHECK_ACCESS_FULLY_MAPPED || c_i.saturate) {
      continue;
    }
    const uint32_t skip[1] = {c_idx};
    if (HasClobberBetween(ctx.phase, c_idx, idx, c_i, 1, skip, 1,
                          &ctx.shader.relative_operands)
        || HasClobberBetween(ctx.phase, c_idx, idx, c_i, 2, skip, 1,
                             &ctx.shader.relative_operands)) {
      continue;
    }
    CollapsedOp cop;
    cop.kind = (sink_i.opcode == dxbc::Opcode::AND) ? CollapseKind::BOOL_AND
                                                    : CollapseKind::BOOL_OR;
    cop.value_type = static_cast<uint8_t>(ValueType::BOOL);
    cop.select_one_float = false;
    cop.arg_count = 4;
    if (swap == 0) {
      cop.cmp_opcode = static_cast<uint16_t>(c_i.opcode);
      cop.cmp_opcode2 = 0;
      cop.args[0] = {c_idx, 1, c_mask, false, false};
      cop.args[1] = {c_idx, 2, c_mask, false, false};
      cop.args[2] = {idx, other_op_idx, mask, false, false};
    } else {
      cop.cmp_opcode = 0;
      cop.cmp_opcode2 = static_cast<uint16_t>(c_i.opcode);
      cop.args[0] = {idx, other_op_idx, mask, false, false};
      cop.args[2] = {c_idx, 1, c_mask, false, false};
      cop.args[3] = {c_idx, 2, c_mask, false, false};
    }
    cop.consumed_insts[0] = c_idx;
    cop.consumed_count = 1;
    ctx.Commit(idx, cop);
    return true;
  }

  // Subcase A2: both operands are TEMP (neither single-use cmp), at least one
  // is guaranteed to come only from comparison defs.
  if (sink_i.operands[1].type == dxbc::OperandType::TEMP && sink_i.operands[1].modifier == dxbc::OperandModifier::NONE && sink_i.operands[2].type == dxbc::OperandType::TEMP && sink_i.operands[2].modifier == dxbc::OperandModifier::NONE && (IsMaskAllCmpDefs(ctx, idx, 1, mask) || IsMaskAllCmpDefs(ctx, idx, 2, mask))) {
    CollapsedOp cop;
    cop.kind = (sink_i.opcode == dxbc::Opcode::AND) ? CollapseKind::BOOL_AND
                                                    : CollapseKind::BOOL_OR;
    cop.value_type = static_cast<uint8_t>(ValueType::BOOL);
    cop.cmp_opcode = 0;
    cop.cmp_opcode2 = 0;
    cop.select_one_float = false;
    cop.arg_count = 4;
    cop.args[0] = {idx, 1, mask, false, false};
    cop.args[2] = {idx, 2, mask, false, false};
    cop.consumed_count = 0;
    ctx.Commit(idx, cop);
    return true;
  }
  return false;
}

namespace {

bool MatchSubFrom31(const dxbc::Instruction& add_inst, uint8_t add_mask,
                    uint8_t& out_neg_op) {
  if (add_inst.opcode != dxbc::Opcode::I_ADD || !IsDefaultPrec(add_inst) || add_inst.num_operands < 3) {
    return false;
  }
  if (IsImmScalarBits(add_inst.operands[1], add_mask, 31u) && add_inst.operands[2].modifier == dxbc::OperandModifier::NEG) {
    out_neg_op = 2;
    return true;
  }
  if (IsImmScalarBits(add_inst.operands[2], add_mask, 31u) && add_inst.operands[1].modifier == dxbc::OperandModifier::NEG) {
    out_neg_op = 1;
    return true;
  }
  return false;
}

bool SameBaseMapped(const dxbc::Operand& a, const dxbc::Operand& b,
                    uint8_t a_mask, uint8_t b_mask,
                    const std::vector<dxbc::Operand>* rel_ops) {
  uint8_t a_lane = 0;
  uint8_t b_lane = 0;
  if (SingleMaskLane(a_mask, a_lane) == 1 && SingleMaskLane(b_mask, b_lane) == 1) {
    if (a.type != b.type || a.index_dims != b.index_dims || a.non_uniform != b.non_uniform || a.min_precision != b.min_precision) {
      return false;
    }
    if (a.type == dxbc::OperandType::IMMEDIATE32 || a.type == dxbc::OperandType::Null || a.type == dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER) {
      return false;
    }
    if (a.modifier != b.modifier) return false;
    for (uint8_t d = 0; d < a.index_dims && d < 3; ++d) {
      if (a.indices[d].rep != b.indices[d].rep || a.indices[d].imm != b.indices[d].imm) {
        return false;
      }
      if (a.indices[d].rep != dxbc::IndexRep::IMM32 && a.indices[d].rep != dxbc::IndexRep::IMM64) {
        if (!rel_ops || a.indices[d].rel_operand_idx < 0 || b.indices[d].rel_operand_idx < 0 || static_cast<size_t>(a.indices[d].rel_operand_idx) >= rel_ops->size() || static_cast<size_t>(b.indices[d].rel_operand_idx) >= rel_ops->size()) {
          return false;
        }
        const auto& ra = (*rel_ops)[a.indices[d].rel_operand_idx];
        const auto& rb = (*rel_ops)[b.indices[d].rel_operand_idx];
        if (ra.type != dxbc::OperandType::TEMP || rb.type != dxbc::OperandType::TEMP || ra.Reg() != rb.Reg() || ra.SourceLane(0) != rb.SourceLane(0)) {
          return false;
        }
      }
    }
    return a.SourceLane(a_lane) == b.SourceLane(b_lane);
  }
  return a_mask == b_mask && OperandsEqual(a, b, a_mask, rel_ops);
}

bool DstOverlapsSrc(const dxbc::Instruction& inst, uint8_t src_op_idx,
                    uint8_t mask) {
  const auto& dst = inst.operands[0];
  const auto& src = inst.operands[src_op_idx];
  if (dst.type != dxbc::OperandType::TEMP || src.type != dxbc::OperandType::TEMP || dst.Reg() != src.Reg()) {
    return false;
  }
  const uint8_t dmask = MaskForOperandWrite(dst);
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0 && (dmask & (1u << src.SourceLane(c))) != 0) {
      return true;
    }
  }
  return false;
}

}  // namespace

// Collapse FXC's firstbithigh lowering back to firstbithigh(x):
//   Pattern A (unsigned, 3-op):
//     firstbit_hi h, x; iadd a, -h, 31; movc dst, x, a, -1
//   Pattern B (unsigned/signed, 4-op):
//     firstbit_[s]hi h, x; ieq e, h, -1; iadd a, -h, 31; movc dst, e, -1, a
//     (or ine e, h, -1 with swapped movc arms)
bool TryMatchFirstBitHigh(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  using Op = dxbc::Opcode;
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != Op::MOV_C || inst.saturate || !IsDefaultPrec(inst) || inst.num_operands < 4) {
    return false;
  }

  // Pattern A: 3-op unsigned firstbithigh(u)
  if (inst.operands[1].modifier == dxbc::OperandModifier::NONE && IsImmScalarBits(inst.operands[3], mask, 0xFFFFFFFFu)) {
    uint32_t add_idx = 0;
    uint8_t add_mask = 0;
    uint8_t neg_op = 0;
    uint32_t h_idx = 0;
    uint8_t h_mask = 0;
    if (FindProducerMatch(ctx, idx, 2, mask, 1, false, add_idx, add_mask) && MatchSubFrom31(ctx.phase.insts[add_idx], add_mask, neg_op) && FindProducerMatch(ctx, add_idx, neg_op, add_mask, 1, true, h_idx, h_mask)) {
      const auto& h_inst = ctx.phase.insts[h_idx];
      const uint32_t skip[2] = {h_idx, add_idx};
      if (h_inst.opcode == Op::FIRST_BIT_HI && IsDefaultPrec(h_inst) && h_inst.num_operands >= 2 && h_inst.operands[1].modifier == dxbc::OperandModifier::NONE && !DstOverlapsSrc(h_inst, 1, h_mask) && SameBaseMapped(inst.operands[1], h_inst.operands[1], mask, h_mask, &ctx.shader.relative_operands) && !HasClobberBetween(ctx.phase, h_idx, idx, h_inst, 1, skip, 2, &ctx.shader.relative_operands)) {
        CollapsedOp cop;
        cop.kind = CollapseKind::FIRST_BIT_HIGH;
        cop.value_type = static_cast<uint8_t>(ValueType::SINT32);
        cop.val_opcode = static_cast<uint16_t>(Op::FIRST_BIT_HI);
        cop.arg_count = 1;
        cop.args[0] = {h_idx, 1, h_mask, false, false};
        cop.consumed_insts[0] = h_idx;
        cop.consumed_insts[1] = add_idx;
        cop.consumed_count = 2;
        ctx.Commit(idx, cop);
        return true;
      }
    }
  }

  // Pattern B: 4-op unsigned/signed firstbithigh(x)
  Op expected_cmp = Op::NOP;
  uint8_t add_src_op = 0;
  if (IsImmScalarBits(inst.operands[2], mask, 0xFFFFFFFFu)) {
    expected_cmp = Op::I_EQ;
    add_src_op = 3;
  } else if (IsImmScalarBits(inst.operands[3], mask, 0xFFFFFFFFu)) {
    expected_cmp = Op::I_NE;
    add_src_op = 2;
  } else {
    return false;
  }

  uint32_t eq_idx = 0;
  uint8_t eq_mask = 0;
  uint32_t add_idx = 0;
  uint8_t add_mask = 0;
  if (!FindProducerMatch(ctx, idx, 1, mask, 1, false, eq_idx, eq_mask) || !FindProducerMatch(ctx, idx, add_src_op, mask, 1, false, add_idx, add_mask) || eq_idx == add_idx) {
    return false;
  }
  const auto& eq_inst = ctx.phase.insts[eq_idx];
  if (eq_inst.opcode != expected_cmp || !IsDefaultPrec(eq_inst) || eq_inst.num_operands < 3) {
    return false;
  }
  uint8_t eq_h_op = 0;
  if (IsImmScalarBits(eq_inst.operands[1], eq_mask, 0xFFFFFFFFu) && eq_inst.operands[2].modifier == dxbc::OperandModifier::NONE) {
    eq_h_op = 2;
  } else if (IsImmScalarBits(eq_inst.operands[2], eq_mask, 0xFFFFFFFFu) && eq_inst.operands[1].modifier == dxbc::OperandModifier::NONE) {
    eq_h_op = 1;
  } else {
    return false;
  }

  uint8_t neg_op = 0;
  if (!MatchSubFrom31(ctx.phase.insts[add_idx], add_mask, neg_op)) {
    return false;
  }
  uint32_t h_idx1 = 0, h_idx2 = 0;
  uint8_t h_mask1 = 0, h_mask2 = 0;
  if (!FindProducerMatch(ctx, eq_idx, eq_h_op, eq_mask, 2, false, h_idx1, h_mask1) || !FindProducerMatch(ctx, add_idx, neg_op, add_mask, 2, true, h_idx2, h_mask2) || h_idx1 != h_idx2 || h_mask1 != h_mask2) {
    return false;
  }
  const auto& h_inst = ctx.phase.insts[h_idx1];
  if ((h_inst.opcode != Op::FIRST_BIT_HI && h_inst.opcode != Op::FIRST_BIT_S_HI) || !IsDefaultPrec(h_inst) || h_inst.num_operands < 2 || h_inst.operands[1].modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  const uint32_t skip[3] = {h_idx1, eq_idx, add_idx};
  if (HasClobberBetween(ctx.phase, h_idx1, idx, h_inst, 1, skip, 3, &ctx.shader.relative_operands)) {
    return false;
  }
  CollapsedOp cop;
  cop.kind = CollapseKind::FIRST_BIT_HIGH;
  cop.value_type = static_cast<uint8_t>(ValueType::SINT32);
  cop.val_opcode = static_cast<uint16_t>(h_inst.opcode);
  cop.arg_count = 1;
  cop.args[0] = {h_idx1, 1, h_mask1, false, false};
  cop.consumed_insts[0] = h_idx1;
  cop.consumed_insts[1] = eq_idx;
  cop.consumed_insts[2] = add_idx;
  cop.consumed_count = 3;
  ctx.Commit(idx, cop);
  return true;
}

}  // namespace dxbc2hlsl::analysis
