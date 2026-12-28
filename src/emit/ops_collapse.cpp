// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include "analysis/collapse.h"

namespace dxbc2hlsl::emit {

TypedExpr FormatCollapsedAnyAllCmp(uint32_t inst_idx, EmitContext& ctx) {
  const auto& pt = ctx.PhaseTypes();
  const auto it = pt.collapsed_ops.find(inst_idx);
  if (it == pt.collapsed_ops.end()) {
    return {"false", ValueType::BOOL, 1, true, false, {}, false, ExprPrec::ATOMIC};
  }
  const auto& cop = it->second;
  const auto& phase = ctx.shader.phases[ctx.phase_idx];
  const char* op_str = "==";
  ValueType cmp_type = ValueType::FLOAT32;
  switch (static_cast<dxbc::Opcode>(cop.cmp_opcode)) {
    case dxbc::Opcode::EQ:
      op_str = "==";
      cmp_type = ValueType::FLOAT32;
      break;
    case dxbc::Opcode::NE:
      op_str = "!=";
      cmp_type = ValueType::FLOAT32;
      break;
    case dxbc::Opcode::GE:
      op_str = ">=";
      cmp_type = ValueType::FLOAT32;
      break;
    case dxbc::Opcode::LT:
      op_str = "<";
      cmp_type = ValueType::FLOAT32;
      break;
    case dxbc::Opcode::I_EQ:
      op_str = "==";
      cmp_type = ValueType::SINT32;
      break;
    case dxbc::Opcode::I_NE:
      op_str = "!=";
      cmp_type = ValueType::SINT32;
      break;
    case dxbc::Opcode::I_GE:
      op_str = ">=";
      cmp_type = ValueType::SINT32;
      break;
    case dxbc::Opcode::I_LT:
      op_str = "<";
      cmp_type = ValueType::SINT32;
      break;
    case dxbc::Opcode::U_GE:
      op_str = ">=";
      cmp_type = ValueType::UINT32;
      break;
    case dxbc::Opcode::U_LT:
      op_str = "<";
      cmp_type = ValueType::UINT32;
      break;
    default: break;
  }
  const auto& l_ref = cop.args[0];
  const auto& r_ref = cop.args[1];
  const auto lhs = ReadOperand(phase.insts[l_ref.inst_idx].operands[l_ref.op_idx],
                               l_ref.read_mask, cmp_type, l_ref.inst_idx,
                               l_ref.op_idx, ctx, false);
  const auto rhs = ReadOperand(phase.insts[r_ref.inst_idx].operands[r_ref.op_idx],
                               r_ref.read_mask, cmp_type, r_ref.inst_idx,
                               r_ref.op_idx, ctx, false);
  const char* fn = (cop.kind == analysis::CollapseKind::ANY_CMP) ? "any" : "all";
  return {std::string(fn) + "(" + WrapForPrec(lhs, ExprPrec::ADD_SUB, ctx.mode) + " " + op_str + " " + WrapForPrec(rhs, ExprPrec::ADD_SUB, ctx.mode) + ")",
          ValueType::BOOL,
          1,
          true,
          false,
          {},
          false,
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
    case CK::ANY_CMP:
    case CK::ALL_CMP: {
      const auto expr = FormatCollapsedAnyAllCmp(inst_idx, ctx);
      WriteOperand(dst, expr, inst_idx, 0, false, sink_inst.precise_mask, ctx);
      return true;
    }
    case CK::SELECT_ZERO: {
      const char* op_str = "==";
      ValueType cmp_type = ValueType::FLOAT32;
      switch (static_cast<dxbc::Opcode>(cop.cmp_opcode)) {
        case dxbc::Opcode::EQ:
          op_str = "==";
          cmp_type = ValueType::FLOAT32;
          break;
        case dxbc::Opcode::NE:
          op_str = "!=";
          cmp_type = ValueType::FLOAT32;
          break;
        case dxbc::Opcode::GE:
          op_str = ">=";
          cmp_type = ValueType::FLOAT32;
          break;
        case dxbc::Opcode::LT:
          op_str = "<";
          cmp_type = ValueType::FLOAT32;
          break;
        case dxbc::Opcode::I_EQ:
          op_str = "==";
          cmp_type = ValueType::SINT32;
          break;
        case dxbc::Opcode::I_NE:
          op_str = "!=";
          cmp_type = ValueType::SINT32;
          break;
        case dxbc::Opcode::I_GE:
          op_str = ">=";
          cmp_type = ValueType::SINT32;
          break;
        case dxbc::Opcode::I_LT:
          op_str = "<";
          cmp_type = ValueType::SINT32;
          break;
        case dxbc::Opcode::U_GE:
          op_str = ">=";
          cmp_type = ValueType::UINT32;
          break;
        case dxbc::Opcode::U_LT:
          op_str = "<";
          cmp_type = ValueType::UINT32;
          break;
        default: return false;
      }
      const auto& l_ref = cop.args[0];
      const auto& r_ref = cop.args[1];
      const auto lhs = ReadOperand(phase.insts[l_ref.inst_idx].operands[l_ref.op_idx],
                                   l_ref.read_mask, cmp_type, l_ref.inst_idx,
                                   l_ref.op_idx, ctx, l_ref.is_scalar);
      const auto rhs = ReadOperand(phase.insts[r_ref.inst_idx].operands[r_ref.op_idx],
                                   r_ref.read_mask, cmp_type, r_ref.inst_idx,
                                   r_ref.op_idx, ctx, r_ref.is_scalar);
      std::string val_str = read_arg(2);
      if (cop.val_opcode != 0) {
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
      code = "(" + WrapForPrec(lhs, ExprPrec::ADD_SUB, ctx.mode) + " " + op_str + " " + WrapForPrec(rhs, ExprPrec::ADD_SUB, ctx.mode) + ") ? " + val_str + " : 0.0";
      const bool sat = sink_inst.saturate;
      TypedExpr res{std::move(code), vt, dst_count, false, false, {}, false};
      WriteOperand(dst, res, inst_idx, 0, sat, sink_inst.precise_mask, ctx);
      return true;
    }
    default:
      return false;
  }

  const bool sat = (cop.kind == CK::SATURATE) ? false : sink_inst.saturate;
  TypedExpr res{std::move(code), vt, dst_count, true, false, {}, false};
  WriteOperand(dst, res, inst_idx, 0, sat, sink_inst.precise_mask, ctx);
  return true;
}

}  // namespace dxbc2hlsl::emit
