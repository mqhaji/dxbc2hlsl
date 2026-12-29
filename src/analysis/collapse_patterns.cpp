// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/collapse_internal.h"

#include <cmath>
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

namespace {

// FXC lowers pow(x, k) for k in {-4..-1, -0.5, 0, 0.5, 1..6, 8} to mul chains,
// rsq/div, or mov/1.0 instead of log; mul; exp, which changes negative-base NaN
// behavior and rounding. Guard constant bases and those exponents so pow()
// collapse stays bit-exact.
bool IsUnsafePowConstantExp(const dxbc::Operand& op, uint8_t mask) {
  if (op.type != dxbc::OperandType::IMMEDIATE32) return false;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const uint32_t bits = op.imm32[op.SourceLane(c)];
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    switch (op.modifier) {
      case dxbc::OperandModifier::ABS:
        v = std::fabs(v);
        break;
      case dxbc::OperandModifier::NEG:
        v = -v;
        break;
      case dxbc::OperandModifier::ABS_NEG:
        v = -std::fabs(v);
        break;
      default:
        break;
    }
    if (!std::isfinite(v)) return true;
    const float av = std::fabs(v);
    if (av == 0.5f || (av <= 8.0f && std::floor(av) == av)) return true;
  }
  return false;
}

}  // namespace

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
          if (log_i.operands[1].type == dxbc::OperandType::IMMEDIATE32 || IsUnsafePowConstantExp(mul_i.operands[b_op], mul_mask)) {
            continue;
          }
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
    if (!SameSingleLaneProd(ctx, idx, rsq_op, mask, 1, false, rsq_idx)) continue;
    const auto& rsq_i = ctx.phase.insts[rsq_idx];
    if (rsq_i.opcode != dxbc::Opcode::RSQ || rsq_i.saturate) continue;
    if (!SameSingleLaneProd(ctx, rsq_idx, 1, MaskForOperandWrite(rsq_i.operands[0]), 1, false, dp_idx)) continue;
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
  const auto& inst = ctx.phase.insts[idx];
  if (inst.opcode != dxbc::Opcode::SQRT) return false;
  uint32_t dp_idx = 0;
  if (!SameSingleLaneProd(ctx, idx, 1, mask, 1, false, dp_idx)) return false;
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
        if (!SameSingleLaneProd(ctx, idx, t_op, mask, 1, t_neg, add_idx)) continue;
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
        if (!SameSingleLaneProd(ctx, add_idx, d_op_in_add, add_wm,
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
  if (!SameSingleLaneProd(ctx, idx, 1, mask, 1, false, ge_idx)) return false;
  const auto& ge_i = ctx.phase.insts[ge_idx];
  const uint8_t ge_wm = MaskForOperandWrite(ge_i.operands[0]);
  if (ge_i.opcode != dxbc::Opcode::GE || !IsImmScalarBits(ge_i.operands[2], ge_wm, 0u) || !SameSingleLaneProd(ctx, ge_idx, 1, ge_wm, 1, false, dp_idx)) {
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
