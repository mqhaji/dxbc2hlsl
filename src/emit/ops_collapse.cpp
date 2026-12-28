// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include "analysis/collapse.h"

namespace dxbc2hlsl::emit {

bool EmitCollapsedInst(uint32_t inst_idx, EmitContext& ctx) {
  const auto& pt = ctx.PhaseTypes();
  if (inst_idx >= pt.hasCollapse.size() || pt.hasCollapse[inst_idx] == 0) {
    return false;
  }
  const auto it = pt.collapsedOps.find(inst_idx);
  if (it == pt.collapsedOps.end()) return false;
  const auto& cop = it->second;
  const auto& phase = ctx.shader.phases[ctx.phaseIdx];
  const auto& sink_inst = phase.insts[inst_idx];
  const auto& dst = sink_inst.operands[0];
  const uint8_t dst_mask = dst.writeMask & 0xFu;
  const uint8_t dst_count = MaskLaneCount(dst_mask);
  const ValueType vt = static_cast<ValueType>(cop.valueType);

  auto read_arg = [&](uint8_t i) -> std::string {
    const auto& ref = cop.args[i];
    const auto& src_inst = phase.insts[ref.instIdx];
    dxbc::Operand op = src_inst.operands[ref.opIdx];
    if (ref.forceNeg) {
      if (op.type == dxbc::OperandType::Immediate32) {
        for (int k = 0; k < 4; ++k) op.imm32[k] ^= 0x80000000u;
      } else {
        switch (op.modifier) {
          case dxbc::OperandModifier::None:   op.modifier = dxbc::OperandModifier::Neg; break;
          case dxbc::OperandModifier::Neg:    op.modifier = dxbc::OperandModifier::None; break;
          case dxbc::OperandModifier::Abs:    op.modifier = dxbc::OperandModifier::AbsNeg; break;
          case dxbc::OperandModifier::AbsNeg: op.modifier = dxbc::OperandModifier::Abs; break;
          default:                            break;
        }
      }
    }
    const auto expr = ReadOperand(op, ref.readMask, vt, ref.instIdx,
                                  ref.opIdx, ctx, ref.isScalar);
    return StripTopLevelNegParens(expr.code, ctx.mode);
  };

  using CK = analysis::CollapseKind;
  std::string code;
  switch (cop.kind) {
    case CK::Saturate:
      code = "saturate(" + read_arg(0) + ")";
      break;
    case CK::Clamp:
      code = "clamp(" + read_arg(0) + ", " + read_arg(1) + ", " + read_arg(2) + ")";
      break;
    case CK::Pow:
      code = "pow(" + read_arg(0) + ", " + read_arg(1) + ")";
      break;
    case CK::Lerp: {
      const auto& w_ref = cop.args[2];
      const auto& w_inst = phase.insts[w_ref.instIdx];
      uint8_t dummy_lane = 0;
      std::string w_str;
      if (dst_count > 1 && IsSplattedScalarOperand(w_inst.operands[w_ref.opIdx], w_ref.readMask, dummy_lane)) {
        const auto w_expr = ReadOperandLane(
            w_inst.operands[w_ref.opIdx], FirstMaskLane(w_ref.readMask), vt,
            w_ref.instIdx, w_ref.opIdx, ctx);
        w_str = StripTopLevelNegParens(w_expr.code, ctx.mode);
      } else {
        w_str = read_arg(2);
      }
      code = "lerp(" + read_arg(0) + ", " + read_arg(1) + ", " + w_str + ")";
      break;
    }
    case CK::Length:
      code = "length(" + read_arg(0) + ")";
      break;
    case CK::Distance:
      code = "distance(" + read_arg(0) + ", " + read_arg(1) + ")";
      break;
    case CK::Normalize:
      code = "normalize(" + read_arg(0) + ")";
      break;
    case CK::Step:
      code = "step(" + read_arg(0) + ", " + read_arg(1) + ")";
      break;
    case CK::Smoothstep:
      code = "smoothstep(" + read_arg(0) + ", " + read_arg(1) + ", " + read_arg(2) + ")";
      break;
    case CK::Reflect:
      code = "reflect(" + read_arg(0) + ", " + read_arg(1) + ")";
      break;
    case CK::Sign:
      code = "sign(" + read_arg(0) + ")";
      break;
    case CK::Exp:
      code = "exp(" + read_arg(0) + ")";
      break;
    case CK::Log:
      code = "log(" + read_arg(0) + ")";
      break;
    case CK::Faceforward:
      code = "faceforward(" + read_arg(0) + ", " + read_arg(1) + ", " + read_arg(2) + ")";
      break;
    case CK::SelectZero: {
      const char* op_str = "==";
      ValueType cmp_type = ValueType::Float32;
      switch (static_cast<dxbc::Opcode>(cop.cmpOpcode)) {
        case dxbc::Opcode::Eq:
          op_str = "==";
          cmp_type = ValueType::Float32;
          break;
        case dxbc::Opcode::Ne:
          op_str = "!=";
          cmp_type = ValueType::Float32;
          break;
        case dxbc::Opcode::Ge:
          op_str = ">=";
          cmp_type = ValueType::Float32;
          break;
        case dxbc::Opcode::Lt:
          op_str = "<";
          cmp_type = ValueType::Float32;
          break;
        case dxbc::Opcode::IEq:
          op_str = "==";
          cmp_type = ValueType::Sint32;
          break;
        case dxbc::Opcode::INe:
          op_str = "!=";
          cmp_type = ValueType::Sint32;
          break;
        case dxbc::Opcode::IGe:
          op_str = ">=";
          cmp_type = ValueType::Sint32;
          break;
        case dxbc::Opcode::ILt:
          op_str = "<";
          cmp_type = ValueType::Sint32;
          break;
        case dxbc::Opcode::UGe:
          op_str = ">=";
          cmp_type = ValueType::Uint32;
          break;
        case dxbc::Opcode::ULt:
          op_str = "<";
          cmp_type = ValueType::Uint32;
          break;
        default: return false;
      }
      const auto& l_ref = cop.args[0];
      const auto& r_ref = cop.args[1];
      const auto lhs = ReadOperand(phase.insts[l_ref.instIdx].operands[l_ref.opIdx],
                                   l_ref.readMask, cmp_type, l_ref.instIdx,
                                   l_ref.opIdx, ctx, l_ref.isScalar);
      const auto rhs = ReadOperand(phase.insts[r_ref.instIdx].operands[r_ref.opIdx],
                                   r_ref.readMask, cmp_type, r_ref.instIdx,
                                   r_ref.opIdx, ctx, r_ref.isScalar);
      std::string val_str = read_arg(2);
      if (cop.valOpcode != 0) {
        const char* fn = nullptr;
        switch (static_cast<dxbc::Opcode>(cop.valOpcode)) {
          case dxbc::Opcode::Sqrt:    fn = "sqrt"; break;
          case dxbc::Opcode::Rsq:     fn = "rsqrt"; break;
          case dxbc::Opcode::Rcp:     fn = "rcp"; break;
          case dxbc::Opcode::Exp:     fn = "exp2"; break;
          case dxbc::Opcode::Log:     fn = "log2"; break;
          case dxbc::Opcode::Frc:     fn = "frac"; break;
          case dxbc::Opcode::RoundNe: fn = "round"; break;
          case dxbc::Opcode::RoundNi: fn = "floor"; break;
          case dxbc::Opcode::RoundPi: fn = "ceil"; break;
          case dxbc::Opcode::RoundZ:  fn = "trunc"; break;
          default:                    return false;
        }
        val_str = std::string(fn) + "(" + val_str + ")";
        if (cop.valSaturate) val_str = "saturate(" + val_str + ")";
      }
      code = "(" + WrapForPrec(lhs, ExprPrec::AddSub, ctx.mode) + " " + op_str + " " + WrapForPrec(rhs, ExprPrec::AddSub, ctx.mode) + ") ? " + val_str + " : 0.0";
      const bool sat = sink_inst.saturate;
      TypedExpr res{std::move(code), vt, dst_count, false, false, {}, false};
      WriteOperand(dst, res, inst_idx, 0, sat, sink_inst.preciseMask, ctx);
      return true;
    }
    default:
      return false;
  }

  const bool sat = (cop.kind == CK::Saturate) ? false : sink_inst.saturate;
  TypedExpr res{std::move(code), vt, dst_count, true, false, {}, false};
  WriteOperand(dst, res, inst_idx, 0, sat, sink_inst.preciseMask, ctx);
  return true;
}

}  // namespace dxbc2hlsl::emit
