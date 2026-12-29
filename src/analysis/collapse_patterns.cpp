// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/collapse_internal.h"

#include <cstring>

namespace dxbc2hlsl::analysis {

// 1. Smoothstep (7-op FXC pattern)
bool TryMatchSmoothstep(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::MUL || inst.saturate) return false;
  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t t2_op = swap == 0 ? 1 : 2;
    const uint8_t h_op = swap == 0 ? 2 : 1;
    uint32_t t2_idx = 0, h_idx = 0;
    if (!FindSingleProducer(ctx, idx, t2_op, mask, 1, false, false, t2_idx) || !FindSingleProducer(ctx, idx, h_op, mask, 1, false, false, h_idx)) {
      continue;
    }
    const auto& t2_i = ctx.phase.insts[t2_idx];
    const auto& h_i = ctx.phase.insts[h_idx];
    if (t2_i.opcode != dxbc::Opcode::MUL || t2_i.saturate || h_i.opcode != dxbc::Opcode::MAD || h_i.saturate) continue;
    if (!OperandsEqual(t2_i.operands[1], t2_i.operands[2], mask)) continue;
    if (!IsImmScalarBits(h_i.operands[3], mask, 0x40400000u)) continue;
    uint8_t h_t_op = 0;
    if (IsImmScalarBits(h_i.operands[2], mask, 0xC0000000u))
      h_t_op = 1;
    else if (IsImmScalarBits(h_i.operands[1], mask, 0xC0000000u))
      h_t_op = 2;
    else
      continue;
    if (!OperandsEqual(h_i.operands[h_t_op], t2_i.operands[1], mask)) continue;
    uint32_t t_idx = 0;
    if (!FindSingleProducer(ctx, h_idx, h_t_op, mask, 3, false, false, t_idx)) {
      continue;
    }
    const auto& t_i = ctx.phase.insts[t_idx];
    if (t_i.opcode != dxbc::Opcode::MUL || !t_i.saturate) continue;
    for (int ts = 0; ts < 2; ++ts) {
      uint32_t inv_idx = 0, num_idx = 0, d_idx = 0;
      if (!FindSingleProducer(ctx, t_idx, ts == 0 ? 1 : 2, mask, 1, false, false, inv_idx) || !FindSingleProducer(ctx, t_idx, ts == 0 ? 2 : 1, mask, 1, false, false, num_idx)) {
        continue;
      }
      const auto& inv_i = ctx.phase.insts[inv_idx];
      const auto& num_i = ctx.phase.insts[num_idx];
      if (inv_i.opcode != dxbc::Opcode::DIV || inv_i.saturate || !IsImmScalarBits(inv_i.operands[1], mask, 0x3F800000u)) continue;
      if (!FindSingleProducer(ctx, inv_idx, 2, mask, 1, false, false, d_idx)) {
        continue;
      }
      const auto& d_i = ctx.phase.insts[d_idx];
      uint8_t d_neg = 0, d_pos = 0, n_neg = 0, n_pos = 0;
      if (!CheckAddSubOperands(d_i, d_neg, d_pos) || !CheckAddSubOperands(num_i, n_neg, n_pos)) continue;
      if (!OperandsEqual(d_i.operands[d_neg], num_i.operands[n_neg], mask)) continue;
      const uint32_t skip[6] = {d_idx, inv_idx, num_idx, t_idx, h_idx, t2_idx};
      if (HasClobberBetween(ctx.phase, d_idx, idx, d_i, d_neg, skip, 6) || HasClobberBetween(ctx.phase, d_idx, idx, d_i, d_pos, skip, 6) || HasClobberBetween(ctx.phase, num_idx, idx, num_i, n_pos, skip, 6)) {
        continue;
      }
      CollapsedOp cop;
      cop.kind = CollapseKind::SMOOTHSTEP;
      cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
      cop.arg_count = 3;
      cop.args[0] = {d_idx, d_neg, mask, false, true};
      cop.args[1] = {d_idx, d_pos, mask, false, false};
      cop.args[2] = {num_idx, n_pos, mask, false, false};
      std::memcpy(cop.consumed_insts, skip, sizeof(skip));
      cop.consumed_count = 6;
      ctx.Commit(idx, cop);
      return true;
    }
  }
  return false;
}

// 2. Pow (3-op), Exp (2-op), Log (2-op)
bool TryMatchExpPowLog(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode == dxbc::Opcode::EXP) {
    uint32_t mul_idx = 0;
    uint8_t mul_mask = 0;
    if (FindProducerMatch(ctx, idx, 1, mask, 1, false, mul_idx, mul_mask)) {
      const auto& mul_i = ctx.phase.insts[mul_idx];
      if (mul_i.opcode == dxbc::Opcode::MUL && !mul_i.saturate) {
        for (int swap = 0; swap < 2; ++swap) {
          const uint8_t l_op = swap == 0 ? 1 : 2;
          const uint8_t b_op = swap == 0 ? 2 : 1;
          uint32_t log_idx = 0;
          uint8_t log_mask = 0;
          if (!FindProducerMatch(ctx, mul_idx, l_op, mul_mask, 1, false, log_idx, log_mask)) {
            continue;
          }
          const auto& log_i = ctx.phase.insts[log_idx];
          if (log_i.opcode != dxbc::Opcode::LOG || log_i.saturate) continue;
          const uint32_t skip[2] = {log_idx, mul_idx};
          if (HasClobberBetween(ctx.phase, log_idx, idx, log_i, 1, skip, 2) || HasClobberBetween(ctx.phase, mul_idx, idx, mul_i, b_op, skip, 2)) {
            continue;
          }
          CollapsedOp cop;
          cop.kind = CollapseKind::POW;
          cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
          cop.arg_count = 2;
          cop.args[0] = {log_idx, 1, log_mask, false, false};
          cop.args[1] = {mul_idx, b_op, mul_mask, false, false};
          cop.consumed_insts[0] = log_idx;
          cop.consumed_insts[1] = mul_idx;
          cop.consumed_count = 2;
          ctx.Commit(idx, cop);
          return true;
        }
      }
    }

    // 2b. Exp (2-op): mul t, x, 0x3FB8AA3Bu (log2(e)); exp dst, t
    uint32_t emul_idx = 0;
    uint8_t emul_mask = 0;
    if (FindProducerMatch(ctx, idx, 1, mask, 1, false, emul_idx, emul_mask)) {
      const auto& emul_i = ctx.phase.insts[emul_idx];
      if (emul_i.opcode == dxbc::Opcode::MUL && !emul_i.saturate) {
        uint8_t x_op = 0;
        if (IsImmScalarBits(emul_i.operands[2], emul_mask, 0x3FB8AA3Bu))
          x_op = 1;
        else if (IsImmScalarBits(emul_i.operands[1], emul_mask, 0x3FB8AA3Bu))
          x_op = 2;
        if (x_op != 0) {
          const uint32_t skip[1] = {emul_idx};
          if (!HasClobberBetween(ctx.phase, emul_idx, idx, emul_i, x_op, skip, 1)) {
            CollapsedOp cop;
            cop.kind = CollapseKind::EXP;
            cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
            cop.arg_count = 1;
            cop.args[0] = {emul_idx, x_op, emul_mask, false, false};
            cop.consumed_insts[0] = emul_idx;
            cop.consumed_count = 1;
            ctx.Commit(idx, cop);
            return true;
          }
        }
      }
    }
    return false;
  }

  // 2c. Log (2-op): log t, x; mul dst, t, 0x3F317218u (ln(2))
  if (inst.opcode == dxbc::Opcode::MUL) {
    uint8_t t_op = 0;
    if (IsImmScalarBits(inst.operands[2], mask, 0x3F317218u))
      t_op = 1;
    else if (IsImmScalarBits(inst.operands[1], mask, 0x3F317218u))
      t_op = 2;
    if (t_op != 0) {
      uint32_t log_idx = 0;
      uint8_t log_mask = 0;
      if (FindProducerMatch(ctx, idx, t_op, mask, 1, false, log_idx, log_mask)) {
        const auto& log_i = ctx.phase.insts[log_idx];
        const uint32_t skip[1] = {log_idx};
        if (log_i.opcode == dxbc::Opcode::LOG && !log_i.saturate && !HasClobberBetween(ctx.phase, log_idx, idx, log_i, 1, skip, 1)) {
          CollapsedOp cop;
          cop.kind = CollapseKind::LOG;
          cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
          cop.arg_count = 1;
          cop.args[0] = {log_idx, 1, log_mask, false, false};
          cop.consumed_insts[0] = log_idx;
          cop.consumed_count = 1;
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
  if (inst.opcode != dxbc::Opcode::MUL) return false;
  uint8_t dummy_lane = 0;
  const uint32_t cnt = SingleMaskLane(mask, dummy_lane);
  if (cnt < 2 || cnt > 4) return false;
  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t rsq_op = swap == 0 ? 1 : 2;
    const uint8_t v_op = swap == 0 ? 2 : 1;
    uint32_t rsq_idx = 0, dp_idx = 0;
    if (!SameSingleLaneProd(ctx, idx, rsq_op, 1, false, rsq_idx)) continue;
    const auto& rsq_i = ctx.phase.insts[rsq_idx];
    if (rsq_i.opcode != dxbc::Opcode::RSQ || rsq_i.saturate) continue;
    if (!SameSingleLaneProd(ctx, rsq_idx, 1, 1, false, dp_idx)) continue;
    const auto& dp_i = ctx.phase.insts[dp_idx];
    const uint8_t dim = DpDim(dp_i.opcode);
    if (dim != cnt || dp_i.saturate) continue;
    const uint8_t dp_mask = static_cast<uint8_t>((1u << dim) - 1u);
    if (!OperandsEqual(dp_i.operands[1], dp_i.operands[2], dp_mask)) continue;
    if (!SameBaseVecLanes(inst.operands[v_op], dp_i.operands[1], mask, dim)) {
      continue;
    }
    if (HasClobberBetween(ctx.phase, dp_idx, idx, inst, v_op)) continue;
    CollapsedOp cop;
    cop.kind = CollapseKind::NORMALIZE;
    cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
    cop.arg_count = 1;
    cop.args[0] = {idx, v_op, mask, false, false};
    cop.consumed_insts[0] = dp_idx;
    cop.consumed_insts[1] = rsq_idx;
    cop.consumed_count = 2;
    uint32_t mov_idx = 0;
    if (FindSingleProducer(ctx, idx, v_op, mask, 3, false, false, mov_idx)) {
      const auto& mov_i = ctx.phase.insts[mov_idx];
      const auto& mov_src = mov_i.operands[1];
      const bool ok_type =
          mov_src.type == dxbc::OperandType::CONSTANT_BUFFER || (mov_src.type == dxbc::OperandType::INPUT && mov_src.index_dims == 1 && (ctx.shader.stage == dxbc::ShaderStage::VERTEX || ctx.shader.stage == dxbc::ShaderStage::PIXEL)) || (mov_src.type == dxbc::OperandType::TEMP);
      bool ok_bank = true;
      if (mov_src.type == dxbc::OperandType::TEMP) {
        for (uint8_t c = 0; c < 4 && ok_bank; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint8_t sl = mov_src.SourceLane(c);
          for (uint32_t ui : ctx.ul.Uses(mov_idx)) {
            const auto& u = ctx.uses[ui];
            if (u.op_idx != 1 || u.lane != sl) continue;
            if (u.reaching_defs.empty()) {
              ok_bank = false;
              break;
            }
            for (uint32_t rd : u.reaching_defs) {
              if (ctx.def_banks[rd] != StorageBank::FLOAT32) {
                ok_bank = false;
                break;
              }
            }
            break;
          }
        }
      }
      const uint32_t skip3[3] = {mov_idx, dp_idx, rsq_idx};
      if (mov_i.opcode == dxbc::Opcode::MOV && !mov_i.saturate && mov_src.modifier == dxbc::OperandModifier::NONE && ok_type && ok_bank && !HasClobberBetween(ctx.phase, mov_idx, idx, mov_i, 1, skip3, 3, &ctx.shader.relative_operands)) {
        cop.args[0] = {mov_idx, 1, mask, false, false};
        cop.consumed_insts[2] = mov_idx;
        cop.consumed_count = 3;
      }
    }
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
  if (inst.opcode != dxbc::Opcode::SQRT) return false;
  uint32_t dp_idx = 0;
  if (!SameSingleLaneProd(ctx, idx, 1, 1, false, dp_idx)) return false;
  const auto& dp_i = ctx.phase.insts[dp_idx];
  const uint8_t dim = DpDim(dp_i.opcode);
  if (dim < 2 || dp_i.saturate) return false;
  const uint8_t dp_mask = static_cast<uint8_t>((1u << dim) - 1u);
  if (!OperandsEqual(dp_i.operands[1], dp_i.operands[2], dp_mask)) return false;

  uint32_t add_idx = 0;
  if (FindSingleProducer(ctx, dp_idx, 1, dp_mask, 2, false, false, add_idx)) {
    const auto& add_i = ctx.phase.insts[add_idx];
    uint8_t a_neg = 0, a_pos = 0;
    const uint32_t skip[2] = {add_idx, dp_idx};
    if (CheckAddSubOperands(add_i, a_neg, a_pos) && !HasClobberBetween(ctx.phase, add_idx, idx, add_i, a_neg, skip, 2) && !HasClobberBetween(ctx.phase, add_idx, idx, add_i, a_pos, skip, 2)) {
      CollapsedOp cop;
      cop.kind = CollapseKind::DISTANCE;
      cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
      cop.arg_count = 2;
      cop.args[0] = {add_idx, a_pos, dp_mask, false, false};
      cop.args[1] = {add_idx, a_neg, dp_mask, false, true};
      cop.consumed_insts[0] = add_idx;
      cop.consumed_insts[1] = dp_idx;
      cop.consumed_count = 2;
      ctx.Commit(idx, cop);
      return true;
    }
  }
  const uint32_t skip1[1] = {dp_idx};
  if (!HasClobberBetween(ctx.phase, dp_idx, idx, dp_i, 1, skip1, 1)) {
    CollapsedOp cop;
    cop.kind = CollapseKind::LENGTH;
    cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
    cop.arg_count = 1;
    cop.args[0] = {dp_idx, 1, dp_mask, false, false};
    cop.consumed_insts[0] = dp_idx;
    cop.consumed_count = 1;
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
  if (inst.opcode != dxbc::Opcode::MAD || ctx.feeds_precise[idx]) return false;

  // 5b. Reflect (3-op): dpN t.s, i, n; add t2.s, t.s, t.s; mad dst, n, -t2.s, i
  {
    uint8_t dummy_lane = 0;
    const uint32_t cnt = SingleMaskLane(mask, dummy_lane);
    if (cnt >= 2 && cnt <= 4) {
      for (int swap = 0; swap < 2; ++swap) {
        const uint8_t t_op = swap == 0 ? 2 : 1;
        const uint8_t n_op = swap == 0 ? 1 : 2;
        const bool t_neg = (inst.operands[t_op].modifier == dxbc::OperandModifier::NEG);
        const bool n_neg = (inst.operands[n_op].modifier == dxbc::OperandModifier::NEG);
        uint32_t add_idx = 0, dp_idx = 0;
        if (!SameSingleLaneProd(ctx, idx, t_op, 1, t_neg, add_idx)) continue;
        const auto& add_i = ctx.phase.insts[add_idx];
        const uint8_t add_wm = MaskForOperandWrite(add_i.operands[0]);
        const bool is_add_double =
            add_i.opcode == dxbc::Opcode::ADD && !add_i.saturate && OperandsEqual(add_i.operands[1], add_i.operands[2], add_wm);
        const bool is_add_pos =
            is_add_double && add_i.operands[1].modifier == dxbc::OperandModifier::NONE;
        const bool is_add_neg =
            is_add_double && add_i.operands[1].modifier == dxbc::OperandModifier::NEG;
        const bool is_mul_pos =
            add_i.opcode == dxbc::Opcode::MUL && !add_i.saturate && (IsImmScalarBits(add_i.operands[2], add_wm, 0x40000000u) || IsImmScalarBits(add_i.operands[1], add_wm, 0x40000000u));
        const bool is_mul_neg =
            add_i.opcode == dxbc::Opcode::MUL && !add_i.saturate && (IsImmScalarBits(add_i.operands[2], add_wm, 0xC0000000u) || IsImmScalarBits(add_i.operands[1], add_wm, 0xC0000000u));
        if (!is_add_pos && !is_add_neg && !is_mul_pos && !is_mul_neg) continue;
        const bool add_is_neg = (is_add_neg || is_mul_neg);
        if ((t_neg ^ n_neg ^ add_is_neg) != true) continue;
        const uint8_t d_op_in_add =
            (add_i.opcode == dxbc::Opcode::ADD)
                ? 1
                : ((IsImmScalarBits(add_i.operands[2], add_wm, 0x40000000u) || IsImmScalarBits(add_i.operands[2], add_wm, 0xC0000000u)) ? 1 : 2);
        if (!SameSingleLaneProd(ctx, add_idx, d_op_in_add,
                                add_i.opcode == dxbc::Opcode::ADD ? 2 : 1,
                                is_add_neg, dp_idx)) {
          continue;
        }
        const auto& dp_i = ctx.phase.insts[dp_idx];
        const uint8_t dim = DpDim(dp_i.opcode);
        if (dim != cnt || dp_i.saturate) continue;
        dxbc::Operand mad_n = inst.operands[n_op];
        if (n_neg) mad_n.modifier = dxbc::OperandModifier::NONE;
        const bool m1 = SameBaseVecLanes(inst.operands[3], dp_i.operands[1], mask, dim) && SameBaseVecLanes(mad_n, dp_i.operands[2], mask, dim);
        const bool m2 = SameBaseVecLanes(inst.operands[3], dp_i.operands[2], mask, dim) && SameBaseVecLanes(mad_n, dp_i.operands[1], mask, dim);
        if (!m1 && !m2) continue;
        if (HasClobberBetween(ctx.phase, dp_idx, idx, inst, n_op) || HasClobberBetween(ctx.phase, dp_idx, idx, inst, 3)) {
          continue;
        }
        CollapsedOp cop;
        cop.kind = CollapseKind::REFLECT;
        cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
        cop.arg_count = 2;
        cop.args[0] = {idx, 3, mask, false, false};     // i
        cop.args[1] = {idx, n_op, mask, false, n_neg};  // n (un-negated)
        cop.consumed_insts[0] = dp_idx;
        cop.consumed_insts[1] = add_idx;
        cop.consumed_count = 2;
        ctx.Commit(idx, cop);
        return true;
      }
    }
  }

  // 5c. Lerp (2-op): add t, -a, b; mad dst, w, t, a
  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t t_op = swap == 0 ? 2 : 1;
    const uint8_t w_op = swap == 0 ? 1 : 2;
    uint32_t add_idx = 0;
    if (!FindSingleProducer(ctx, idx, t_op, mask, 1, false, false, add_idx)) {
      continue;
    }
    const auto& add_i = ctx.phase.insts[add_idx];
    if (add_i.opcode != dxbc::Opcode::ADD || add_i.saturate) continue;
    uint8_t b_op = 0;
    if (OperandsOppositeSign(add_i.operands[1], inst.operands[3], mask,
                             &ctx.shader.relative_operands)) {
      b_op = 2;
    } else if (OperandsOppositeSign(add_i.operands[2], inst.operands[3], mask,
                                    &ctx.shader.relative_operands)) {
      b_op = 1;
    } else {
      continue;
    }
    const uint32_t skip[1] = {add_idx};
    if (HasClobberBetween(ctx.phase, add_idx, idx, add_i, b_op, skip, 1,
                          &ctx.shader.relative_operands)) {
      continue;
    }
    CollapsedOp cop;
    cop.kind = CollapseKind::LERP;
    cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
    cop.arg_count = 3;
    cop.args[0] = {idx, 3, mask, false, false};
    cop.args[1] = {add_idx, b_op, mask, false, false};
    cop.args[2] = {idx, w_op, mask, false, false};
    cop.consumed_insts[0] = add_idx;
    cop.consumed_count = 1;
    ctx.Commit(idx, cop);
    return true;
  }
  return false;
}

// 6. Sign (4-op): lt t0, 0.0, x; lt t1, x, 0.0; iadd t2, -t0, t1; itof dst, t2
bool TryMatchSign(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::ITO_F) return false;
  uint32_t iadd_idx = 0;
  if (!FindSingleProducer(ctx, idx, 1, mask, 1, false, false, iadd_idx)) {
    return false;
  }
  const auto& ia = ctx.phase.insts[iadd_idx];
  if (ia.opcode != dxbc::Opcode::I_ADD) return false;
  uint8_t neg_op = 0, pos_op = 0;
  if (ia.operands[1].modifier == dxbc::OperandModifier::NEG && ia.operands[2].modifier == dxbc::OperandModifier::NONE) {
    neg_op = 1;
    pos_op = 2;
  } else if (ia.operands[2].modifier == dxbc::OperandModifier::NEG && ia.operands[1].modifier == dxbc::OperandModifier::NONE) {
    neg_op = 2;
    pos_op = 1;
  }
  uint32_t lt_pos_idx = 0, lt_neg_idx = 0;
  if (neg_op == 0 || !FindSingleProducer(ctx, iadd_idx, neg_op, mask, 1, false, true, lt_pos_idx) || !FindSingleProducer(ctx, iadd_idx, pos_op, mask, 1, false, false, lt_neg_idx)) {
    return false;
  }
  const auto& lp = ctx.phase.insts[lt_pos_idx];
  const auto& ln = ctx.phase.insts[lt_neg_idx];
  if (lp.opcode != dxbc::Opcode::LT || ln.opcode != dxbc::Opcode::LT || !IsImmScalarBits(lp.operands[1], mask, 0u) || !IsImmScalarBits(ln.operands[2], mask, 0u) || !OperandsEqual(lp.operands[2], ln.operands[1], mask)) {
    return false;
  }
  const uint32_t skip[3] = {lt_pos_idx, lt_neg_idx, iadd_idx};
  if (HasClobberBetween(ctx.phase, lt_pos_idx, idx, lp, 2, skip, 3)) {
    return false;
  }
  CollapsedOp cop;
  cop.kind = CollapseKind::SIGN;
  cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
  cop.arg_count = 1;
  cop.args[0] = {lt_pos_idx, 2, mask, false, false};
  std::memcpy(cop.consumed_insts, skip, sizeof(skip));
  cop.consumed_count = 3;
  ctx.Commit(idx, cop);
  return true;
}

// 7. Faceforward (3-op): dpN t.s, i, ng; ge t2.s, t.s, 0.0; movc dst, t2.s, -n, n
bool TryMatchFaceforward(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::MOV_C) return false;
  uint8_t dummy_lane = 0;
  const uint32_t cnt = SingleMaskLane(mask, dummy_lane);
  if (cnt < 2 || cnt > 4 || !IsNegMod(inst.operands[2].modifier) || IsNegMod(inst.operands[3].modifier) || !OperandsOppositeSign(inst.operands[2], inst.operands[3], mask)) {
    return false;
  }
  uint32_t ge_idx = 0, dp_idx = 0;
  if (!SameSingleLaneProd(ctx, idx, 1, 1, false, ge_idx)) return false;
  const auto& ge_i = ctx.phase.insts[ge_idx];
  if (ge_i.opcode != dxbc::Opcode::GE || !IsImmScalarBits(ge_i.operands[2], MaskForOperandWrite(ge_i.operands[0]), 0u) || !SameSingleLaneProd(ctx, ge_idx, 1, 1, false, dp_idx)) {
    return false;
  }
  const auto& dp_i = ctx.phase.insts[dp_idx];
  const uint8_t dim = DpDim(dp_i.opcode);
  if (dim != cnt || dp_i.saturate) return false;
  const uint8_t dp_mask = static_cast<uint8_t>((1u << dim) - 1u);
  const uint32_t skip[2] = {dp_idx, ge_idx};
  if (HasClobberBetween(ctx.phase, dp_idx, idx, dp_i, 1, skip, 2) || HasClobberBetween(ctx.phase, dp_idx, idx, dp_i, 2, skip, 2)) {
    return false;
  }
  CollapsedOp cop;
  cop.kind = CollapseKind::FACEFORWARD;
  cop.value_type = static_cast<uint8_t>(ValueType::FLOAT32);
  cop.arg_count = 3;
  cop.args[0] = {idx, 3, mask, false, false};        // n
  cop.args[1] = {dp_idx, 1, dp_mask, false, false};  // i
  cop.args[2] = {dp_idx, 2, dp_mask, false, false};  // ng
  cop.consumed_insts[0] = dp_idx;
  cop.consumed_insts[1] = ge_idx;
  cop.consumed_count = 2;
  ctx.Commit(idx, cop);
  return true;
}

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
        is_scalar ? SameSingleLaneProd(ctx, idx, val_op, 1, false, val_prod_idx)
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
        is_scalar ? SameSingleLaneProd(ctx, idx, cmp_op, 1, false, cmp_idx)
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
      if (!SameSingleLaneProd(ctx, idx, inner_op, 1, false, prod)) return false;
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

// 9. Saturate / Clamp (2-op, NaN-exact order!)
bool TryMatchSaturateClamp(const CollapseCtx& ctx, uint32_t idx, uint8_t mask) {
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::MIN && inst.opcode != dxbc::Opcode::I_MIN && inst.opcode != dxbc::Opcode::U_MIN) {
    return false;
  }
  const dxbc::Opcode want_max =
      inst.opcode == dxbc::Opcode::MIN     ? dxbc::Opcode::MAX
      : inst.opcode == dxbc::Opcode::I_MIN ? dxbc::Opcode::I_MAX
                                           : dxbc::Opcode::U_MAX;
  const ValueType vt =
      inst.opcode == dxbc::Opcode::MIN     ? ValueType::FLOAT32
      : inst.opcode == dxbc::Opcode::I_MIN ? ValueType::SINT32
                                           : ValueType::UINT32;
  for (int swap = 0; swap < 2; ++swap) {
    const uint8_t m_op = swap == 0 ? 1 : 2;
    const uint8_t hi_op = swap == 0 ? 2 : 1;
    uint32_t mx_idx = 0;
    uint8_t mx_mask = 0;
    if (!FindProducerMatch(ctx, idx, m_op, mask, 1, false, mx_idx, mx_mask)) {
      continue;
    }
    const auto& mx_i = ctx.phase.insts[mx_idx];
    if (mx_i.opcode != want_max || mx_i.saturate) continue;
    uint8_t lo_op = 2, x_op = 1;
    const bool is_hi_one = (vt == ValueType::FLOAT32 && IsImmScalarBits(inst.operands[hi_op], mask, 0x3F800000u));
    bool is_sat = false;
    if (is_hi_one && IsImmScalarBits(mx_i.operands[2], mx_mask, 0u)) {
      is_sat = true;
      x_op = 1;
      lo_op = 2;
    } else if (is_hi_one && IsImmScalarBits(mx_i.operands[1], mx_mask, 0u)) {
      is_sat = true;
      x_op = 2;
      lo_op = 1;
    }
    const uint32_t skip[1] = {mx_idx};
    if (HasClobberBetween(ctx.phase, mx_idx, idx, mx_i, x_op, skip, 1) || (!is_sat && HasClobberBetween(ctx.phase, mx_idx, idx, mx_i, lo_op, skip, 1))) {
      continue;
    }
    CollapsedOp cop;
    cop.kind = is_sat ? CollapseKind::SATURATE : CollapseKind::CLAMP;
    cop.value_type = static_cast<uint8_t>(vt);
    if (is_sat) {
      cop.arg_count = 1;
      cop.args[0] = {mx_idx, x_op, mx_mask, false, false};
    } else {
      cop.arg_count = 3;
      cop.args[0] = {mx_idx, x_op, mx_mask, false, false};
      cop.args[1] = {mx_idx, lo_op, mx_mask, false, false};
      cop.args[2] = {idx, hi_op, mask, false, false};
    }
    cop.consumed_insts[0] = mx_idx;
    cop.consumed_count = 1;
    ctx.Commit(idx, cop);
    return true;
  }
  return false;
}

}  // namespace dxbc2hlsl::analysis
