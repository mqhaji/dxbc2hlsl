// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include "analysis/collapse.h"

namespace dxbc2hlsl::emit {

TypedExpr FormatCollapsedBoolOp(uint32_t inst_idx, EmitContext& ctx) {
  const auto& pt = ctx.PhaseTypes();
  const auto it = pt.collapsed_ops.find(inst_idx);
  if (it == pt.collapsed_ops.end()) {
    return {"false", ValueType::BOOL, 1, true, false, {}, ExprPrec::ATOMIC};
  }
  const auto& cop = it->second;
  const auto& phase = ctx.shader.phases[ctx.phase_idx];
  const char* op_str = "==";
  ValueType cmp_type = ValueType::FLOAT32;
  CompareOpInfo(static_cast<dxbc::Opcode>(cop.cmp_opcode), op_str, cmp_type);

  if (cop.kind == analysis::CollapseKind::BOOL_AND || cop.kind == analysis::CollapseKind::BOOL_OR) {
    std::string c1;
    if (cop.cmp_opcode != 0) {
      const auto& l1 = cop.args[0];
      const auto& r1 = cop.args[1];
      const auto& l1_op = phase.insts[l1.inst_idx].operands[l1.op_idx];
      const auto& r1_op = phase.insts[r1.inst_idx].operands[r1.op_idx];
      if (l1.inst_idx == r1.inst_idx && ShouldUseUnsignedIntCompare(phase.insts[l1.inst_idx], l1.inst_idx, l1.op_idx, r1.op_idx, l1.read_mask, ctx)) {
        cmp_type = ValueType::UINT32;
      }
      const auto lhs1 = ReadOperand(l1_op, l1.read_mask, cmp_type, l1.inst_idx,
                                    l1.op_idx, ctx, false);
      const auto rhs1 = ReadOperand(r1_op, r1.read_mask, cmp_type, r1.inst_idx,
                                    r1.op_idx, ctx, false);
      c1 = FormatComparisonPair(l1_op, r1_op, lhs1, rhs1, op_str, cmp_type,
                                l1.read_mask, ctx);
    } else {
      const auto& a1 = cop.args[0];
      const auto b1 = ReadOperand(phase.insts[a1.inst_idx].operands[a1.op_idx],
                                  a1.read_mask, ValueType::BOOL, a1.inst_idx,
                                  a1.op_idx, ctx, false);
      c1 = StripOuterBalancedParens(b1.code, ctx.mode);
    }
    std::string c2;
    if (cop.cmp_opcode2 != 0) {
      const char* op2_str = "==";
      ValueType cmp2_type = ValueType::FLOAT32;
      CompareOpInfo(static_cast<dxbc::Opcode>(cop.cmp_opcode2), op2_str, cmp2_type);
      const auto& l2 = cop.args[2];
      const auto& r2 = cop.args[3];
      const auto& l2_op = phase.insts[l2.inst_idx].operands[l2.op_idx];
      const auto& r2_op = phase.insts[r2.inst_idx].operands[r2.op_idx];
      if (l2.inst_idx == r2.inst_idx && ShouldUseUnsignedIntCompare(phase.insts[l2.inst_idx], l2.inst_idx, l2.op_idx, r2.op_idx, l2.read_mask, ctx)) {
        cmp2_type = ValueType::UINT32;
      }
      const auto lhs2 = ReadOperand(l2_op, l2.read_mask, cmp2_type, l2.inst_idx,
                                    l2.op_idx, ctx, false);
      const auto rhs2 = ReadOperand(r2_op, r2.read_mask, cmp2_type, r2.inst_idx,
                                    r2.op_idx, ctx, false);
      c2 = FormatComparisonPair(l2_op, r2_op, lhs2, rhs2, op2_str, cmp2_type,
                                l2.read_mask, ctx);
    } else {
      const auto& a2 = cop.args[2];
      const auto b2 = ReadOperand(phase.insts[a2.inst_idx].operands[a2.op_idx],
                                  a2.read_mask, ValueType::BOOL, a2.inst_idx,
                                  a2.op_idx, ctx, false);
      c2 = StripOuterBalancedParens(b2.code, ctx.mode);
    }
    const char* logic = (cop.kind == analysis::CollapseKind::BOOL_AND) ? " && " : " || ";
    return {c1 + logic + c2, ValueType::BOOL, 1, false, false, {}, ExprPrec::LOWEST};
  }

  const auto& l_ref = cop.args[0];
  const auto& r_ref = cop.args[1];
  const auto& l_op = phase.insts[l_ref.inst_idx].operands[l_ref.op_idx];
  const auto& r_op = phase.insts[r_ref.inst_idx].operands[r_ref.op_idx];
  if (l_ref.inst_idx == r_ref.inst_idx && ShouldUseUnsignedIntCompare(phase.insts[l_ref.inst_idx], l_ref.inst_idx, l_ref.op_idx, r_ref.op_idx, l_ref.read_mask, ctx)) {
    cmp_type = ValueType::UINT32;
  }
  const auto lhs = ReadOperand(l_op, l_ref.read_mask, cmp_type, l_ref.inst_idx,
                               l_ref.op_idx, ctx, false);
  const auto rhs = ReadOperand(r_op, r_ref.read_mask, cmp_type, r_ref.inst_idx,
                               r_ref.op_idx, ctx, false);
  const char* fn = (cop.kind == analysis::CollapseKind::ANY_CMP) ? "any" : "all";
  return {std::string(fn) + "(" + FormatComparisonPair(l_op, r_op, lhs, rhs, op_str, cmp_type, l_ref.read_mask, ctx) + ")",
          ValueType::BOOL,
          1,
          true,
          false,
          {},
          ExprPrec::ATOMIC};
}

bool EmitCollapsedInst(uint32_t inst_idx, EmitContext& ctx) {
  const auto& pt = ctx.PhaseTypes();
  if (inst_idx >= pt.has_collapse.size() || pt.has_collapse[inst_idx] == 0) {
    return false;
  }
  const auto it = pt.collapsed_ops.find(inst_idx);
  if (it == pt.collapsed_ops.end()) return false;
  const auto& cop = it->second;
  const auto& phase = ctx.shader.phases[ctx.phase_idx];
  const auto& sink_inst = phase.insts[inst_idx];
  const auto& dst = sink_inst.operands[0];
  const uint8_t dst_mask = dst.write_mask & 0xFu;
  const uint8_t dst_count = MaskLaneCount(dst_mask);
  const ValueType vt = static_cast<ValueType>(cop.value_type);

  auto read_arg = [&](uint8_t i) -> std::string {
    const auto& ref = cop.args[i];
    const auto& src_inst = phase.insts[ref.inst_idx];
    dxbc::Operand op = src_inst.operands[ref.op_idx];
    if (ref.force_neg) {
      if (op.type == dxbc::OperandType::IMMEDIATE32) {
        for (int k = 0; k < 4; ++k) op.imm32[k] ^= 0x80000000u;
      } else {
        switch (op.modifier) {
          case dxbc::OperandModifier::NONE:    op.modifier = dxbc::OperandModifier::NEG; break;
          case dxbc::OperandModifier::NEG:     op.modifier = dxbc::OperandModifier::NONE; break;
          case dxbc::OperandModifier::ABS:     op.modifier = dxbc::OperandModifier::ABS_NEG; break;
          case dxbc::OperandModifier::ABS_NEG: op.modifier = dxbc::OperandModifier::ABS; break;
          default:                             break;
        }
      }
    }
    const auto expr = ReadOperand(op, ref.read_mask, vt, ref.inst_idx,
                                  ref.op_idx, ctx, ref.is_scalar);
    return StripTopLevelNegParens(expr.code, ctx.mode);
  };

  using CK = analysis::CollapseKind;
  std::string code;
  switch (cop.kind) {
    case CK::SATURATE:
      code = "saturate(" + read_arg(0) + ")";
      break;
    case CK::CLAMP:
      code = "clamp(" + read_arg(0) + ", " + read_arg(1) + ", " + read_arg(2) + ")";
      break;
    case CK::POW:
      code = "pow(" + read_arg(0) + ", " + read_arg(1) + ")";
      break;
    case CK::LERP: {
      const auto& w_ref = cop.args[2];
      const auto& w_inst = phase.insts[w_ref.inst_idx];
      uint8_t dummy_lane = 0;
      std::string w_str;
      if (dst_count > 1 && IsSplattedScalarOperand(w_inst.operands[w_ref.op_idx], w_ref.read_mask, dummy_lane)) {
        const auto w_expr = ReadOperandLane(
            w_inst.operands[w_ref.op_idx], FirstMaskLane(w_ref.read_mask), vt,
            w_ref.inst_idx, w_ref.op_idx, ctx);
        w_str = StripTopLevelNegParens(w_expr.code, ctx.mode);
      } else {
        w_str = read_arg(2);
      }
      code = "lerp(" + read_arg(0) + ", " + read_arg(1) + ", " + w_str + ")";
      break;
    }
    case CK::LENGTH:
      code = "length(" + read_arg(0) + ")";
      break;
    case CK::DISTANCE:
      code = "distance(" + read_arg(0) + ", " + read_arg(1) + ")";
      break;
    case CK::NORMALIZE:
      code = "normalize(" + read_arg(0) + ")";
      break;
    case CK::STEP:
      code = "step(" + read_arg(0) + ", " + read_arg(1) + ")";
      break;
    case CK::SMOOTHSTEP:
      code = "smoothstep(" + read_arg(0) + ", " + read_arg(1) + ", " + read_arg(2) + ")";
      break;
    case CK::REFLECT:
      code = "reflect(" + read_arg(0) + ", " + read_arg(1) + ")";
      break;
    case CK::SIGN:
      code = "sign(" + read_arg(0) + ")";
      break;
    case CK::EXP:
      code = "exp(" + read_arg(0) + ")";
      break;
    case CK::LOG:
      code = "log(" + read_arg(0) + ")";
      break;
    case CK::FACEFORWARD:
      code = "faceforward(" + read_arg(0) + ", " + read_arg(1) + ", " + read_arg(2) + ")";
      break;
    case CK::FIRST_BIT_HIGH: {
      const auto& ref = cop.args[0];
      const ValueType arg_vt =
          (static_cast<dxbc::Opcode>(cop.val_opcode) == dxbc::Opcode::FIRST_BIT_S_HI)
              ? ValueType::SINT32
              : ValueType::UINT32;
      const auto arg = ReadOperand(phase.insts[ref.inst_idx].operands[ref.op_idx],
                                   ref.read_mask, arg_vt, ref.inst_idx,
                                   ref.op_idx, ctx, false);
      code = "firstbithigh(" + StripTopLevelNegParens(arg.code, ctx.mode) + ")";
      break;
    }
    case CK::ANY_CMP:
    case CK::ALL_CMP:
    case CK::BOOL_AND:
    case CK::BOOL_OR:  {
      const auto expr = FormatCollapsedBoolOp(inst_idx, ctx);
      if (cop.select_one_float) {
        TypedExpr res{"(" + expr.code + ") ? 1.0 : 0.0", vt, dst_count, false, false, {}};
        WriteOperand(dst, res, inst_idx, 0, sink_inst.saturate, sink_inst.precise_mask, ctx);
      } else {
        WriteOperand(dst, expr, inst_idx, 0, false, sink_inst.precise_mask, ctx);
      }
      return true;
    }
    case CK::SELECT_ZERO: {
      if (cop.cmp_opcode == 0 && cop.select_one_float) {
        const auto& ff_ref = cop.args[0];
        const auto ff = ReadOperand(phase.insts[ff_ref.inst_idx].operands[ff_ref.op_idx],
                                    ff_ref.read_mask, ValueType::BOOL,
                                    ff_ref.inst_idx, ff_ref.op_idx, ctx, false);
        code = ff.code + " ? 1.0 : 0.0";
        TypedExpr res{std::move(code), vt, dst_count, false, false, {}};
        WriteOperand(dst, res, inst_idx, 0, sink_inst.saturate, sink_inst.precise_mask, ctx);
        return true;
      }
      std::string cond_str;
      if (cop.cmp_opcode != 0) {
        const char* op_str = "==";
        ValueType cmp_type = ValueType::FLOAT32;
        CompareOpInfo(static_cast<dxbc::Opcode>(cop.cmp_opcode), op_str, cmp_type);
        const auto& l_ref = cop.args[0];
        const auto& r_ref = cop.args[1];
        const auto& l_op = phase.insts[l_ref.inst_idx].operands[l_ref.op_idx];
        const auto& r_op = phase.insts[r_ref.inst_idx].operands[r_ref.op_idx];
        if (l_ref.inst_idx == r_ref.inst_idx && ShouldUseUnsignedIntCompare(phase.insts[l_ref.inst_idx], l_ref.inst_idx, l_ref.op_idx, r_ref.op_idx, l_ref.read_mask, ctx)) {
          cmp_type = ValueType::UINT32;
        }
        const auto lhs = ReadOperand(l_op, l_ref.read_mask, cmp_type, l_ref.inst_idx,
                                     l_ref.op_idx, ctx, l_ref.is_scalar);
        const auto rhs = ReadOperand(r_op, r_ref.read_mask, cmp_type, r_ref.inst_idx,
                                     r_ref.op_idx, ctx, r_ref.is_scalar);
        cond_str = "(" + FormatComparisonPair(l_op, r_op, lhs, rhs, op_str, cmp_type, l_ref.read_mask, ctx) + ")";
      } else {
        const auto& c_ref = cop.args[0];
        const auto c_expr = ReadOperand(phase.insts[c_ref.inst_idx].operands[c_ref.op_idx],
                                        c_ref.read_mask, ValueType::BOOL,
                                        c_ref.inst_idx, c_ref.op_idx, ctx, c_ref.is_scalar);
        cond_str = c_expr.is_atomic ? StripOuterBalancedParens(c_expr.code, ctx.mode)
                                    : WrapParens(c_expr);
      }
      std::string val_str;
      if (cop.arg_count == 4 && (cop.val_opcode == static_cast<uint16_t>(dxbc::Opcode::MUL) || cop.val_opcode == static_cast<uint16_t>(dxbc::Opcode::DIV) || cop.val_opcode == static_cast<uint16_t>(dxbc::Opcode::ADD))) {
        const auto& va_ref = cop.args[2];
        const char* bop = (cop.val_opcode == static_cast<uint16_t>(dxbc::Opcode::MUL))   ? "*"
                          : (cop.val_opcode == static_cast<uint16_t>(dxbc::Opcode::DIV)) ? "/"
                                                                                         : "+";
        val_str = EmitAluBinaryOp(phase.insts[va_ref.inst_idx], va_ref.inst_idx, bop, vt, ctx);
      } else {
        val_str = read_arg(2);
        if (cop.val_opcode != 0 && cop.val_opcode != static_cast<uint16_t>(dxbc::Opcode::NOP)) {
          const char* fn = nullptr;
          switch (static_cast<dxbc::Opcode>(cop.val_opcode)) {
            case dxbc::Opcode::SQRT:     fn = "sqrt"; break;
            case dxbc::Opcode::RSQ:      fn = "rsqrt"; break;
            case dxbc::Opcode::RCP:      fn = "rcp"; break;
            case dxbc::Opcode::EXP:      fn = "exp2"; break;
            case dxbc::Opcode::LOG:      fn = "log2"; break;
            case dxbc::Opcode::FRC:      fn = "frac"; break;
            case dxbc::Opcode::ROUND_NE: fn = "round"; break;
            case dxbc::Opcode::ROUND_NI: fn = "floor"; break;
            case dxbc::Opcode::ROUND_PI: fn = "ceil"; break;
            case dxbc::Opcode::ROUND_Z:  fn = "trunc"; break;
            default:                     return false;
          }
          val_str = std::string(fn) + "(" + val_str + ")";
          if (cop.val_saturate) val_str = "saturate(" + val_str + ")";
        }
      }
      code = cond_str + " ? " + val_str + " : 0.0";
      const bool sat = sink_inst.saturate;
      TypedExpr res{std::move(code), vt, dst_count, false, false, {}};
      WriteOperand(dst, res, inst_idx, 0, sat, sink_inst.precise_mask, ctx);
      return true;
    }
    default:
      return false;
  }

  const bool sat = (cop.kind == CK::SATURATE) ? false : sink_inst.saturate;
  TypedExpr res{std::move(code), vt, dst_count, true, false, {}};
  WriteOperand(dst, res, inst_idx, 0, sat, sink_inst.precise_mask, ctx);
  return true;
}

}  // namespace dxbc2hlsl::emit
