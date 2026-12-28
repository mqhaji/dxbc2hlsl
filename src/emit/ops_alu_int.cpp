// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

bool EmitIntAluInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                    EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const ValueType s_type = MinPrecToValueType(dst.minPrecision, ValueType::Sint32);
  const ValueType u_type = MinPrecToValueType(dst.minPrecision, ValueType::Uint32);

  switch (inst.opcode) {
    case Op::IAdd: {
      const ValueType add_t =
          ShouldUseUnsignedIntArith(inst, inst_idx, 0, 1, 2, mask, ctx)
              ? ValueType::Uint32
              : s_type;
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "+=", "+", add_t, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "+", add_t, ctx), add_t, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    }
    case Op::IMad: {
      const auto a = ReadOperand(inst.operands[1], mask, s_type, inst_idx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, s_type, inst_idx, 2, ctx);
      const auto c = ReadOperand(inst.operands[3], mask, s_type, inst_idx, 3, ctx);
      TypedExpr res{WrapParens(a) + " * " + WrapParens(b) + " + " + WrapParens(c), s_type, count, false, false, {}, false};
      WriteOperand(dst, res, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::UMad: {
      const auto a = ReadOperand(inst.operands[1], mask, u_type, inst_idx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, u_type, inst_idx, 2, ctx);
      const auto c = ReadOperand(inst.operands[3], mask, u_type, inst_idx, 3, ctx);
      TypedExpr res{WrapParens(a) + " * " + WrapParens(b) + " + " + WrapParens(c), u_type, count, false, false, {}, false};
      WriteOperand(dst, res, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IMin: return EmitAluCall2(inst, inst_idx, "min", s_type, ctx);
    case Op::IMax: return EmitAluCall2(inst, inst_idx, "max", s_type, ctx);
    case Op::UMin: return EmitAluCall2(inst, inst_idx, "min", u_type, ctx);
    case Op::UMax: return EmitAluCall2(inst, inst_idx, "max", u_type, ctx);
    case Op::INeg: {
      const auto a = ReadOperand(inst.operands[1], mask, s_type, inst_idx, 1, ctx);
      WriteOperand(dst, {"-" + WrapParens(a), s_type, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::And:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "&=", "&", u_type, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "&", u_type, ctx), u_type, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Or:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "|=", "|", u_type, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "|", u_type, ctx), u_type, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Xor:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "^=", "^", u_type, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "^", u_type, ctx), u_type, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Not: {
      const auto a = ReadOperand(inst.operands[1], mask, u_type, inst_idx, 1, ctx);
      WriteOperand(dst, {"~" + WrapParens(a), u_type, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IShl:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "<<=", "<<", u_type, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "<<", u_type, ctx, true), u_type, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::UShr:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, ">>=", ">>", u_type, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, ">>", u_type, ctx, true), u_type, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::IShr:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, ">>=", ">>", s_type, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, ">>", s_type, ctx, true), s_type, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      return true;

    case Op::IMul:
    case Op::UMul: {
      const bool is_signed = (inst.opcode == Op::IMul);
      const ValueType t = is_signed ? ValueType::Sint32 : ValueType::Uint32;
      const auto& d_hi = inst.operands[0];
      const auto& d_lo = inst.operands[1];
      const uint8_t m = d_hi.type != dxbc::OperandType::Null ? (d_hi.writeMask & 0xFu) : (d_lo.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, t, inst_idx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, t, inst_idx, 3, ctx);
      if (d_hi.type != dxbc::OperandType::Null && d_lo.type != dxbc::OperandType::Null) {
        if (is_signed)
          ctx.needImulHi = true;
        else
          ctx.needUmulHi = true;
        const std::string vt = VectorTypeName(t, cnt);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _ma = " + StripTopLevelNegParens(a.code, ctx.mode) + ";");
        ctx.Line(vt + " _mb = " + StripTopLevelNegParens(b.code, ctx.mode) + ";");
        std::string hi_expr = is_signed ? "dxbc_imul_hi(_ma, _mb)" : "dxbc_umul_hi(_ma, _mb)";
        if (cnt > 1) {
          hi_expr = vt + "(";
          uint8_t k = 0;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((m & (1u << c)) == 0) continue;
            if (k > 0) hi_expr += ", ";
            hi_expr += std::string(is_signed ? "dxbc_imul_hi" : "dxbc_umul_hi") + "(_ma." + LaneChar(k) + ", _mb." + LaneChar(k) + ")";
            ++k;
          }
          hi_expr += ")";
        }
        WriteOperand(d_hi, {hi_expr, t, cnt, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
        WriteOperand(d_lo, {"_ma * _mb", t, cnt, false, false, {}, false}, inst_idx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (d_lo.type != dxbc::OperandType::Null) {
        const ValueType mul_t =
            (is_signed && ShouldUseUnsignedIntArith(inst, inst_idx, 1, 2, 3, m, ctx))
                ? ValueType::Uint32
                : t;
        const auto ma = (mul_t != t) ? ReadOperand(inst.operands[2], m, mul_t, inst_idx, 2, ctx) : a;
        const auto mb = (mul_t != t) ? ReadOperand(inst.operands[3], m, mul_t, inst_idx, 3, ctx) : b;
        WriteOperand(d_lo, {WrapForPrec(ma, ExprPrec::Unary, ctx.mode) + " * " + WrapForPrec(mb, ExprPrec::Unary, ctx.mode), mul_t, cnt, false, false, {}, false},
                     inst_idx, 1, false, inst.preciseMask, ctx);
      } else if (d_hi.type != dxbc::OperandType::Null) {
        if (is_signed)
          ctx.needImulHi = true;
        else
          ctx.needUmulHi = true;
        std::string hi_expr = std::string(is_signed ? "dxbc_imul_hi(" : "dxbc_umul_hi(") + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")";
        WriteOperand(d_hi, {hi_expr, t, cnt, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::UDiv: {
      const auto& d_q = inst.operands[0];
      const auto& d_r = inst.operands[1];
      const uint8_t m = d_q.type != dxbc::OperandType::Null ? (d_q.writeMask & 0xFu) : (d_r.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, ValueType::Uint32, inst_idx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, ValueType::Uint32, inst_idx, 3, ctx);
      if (d_q.type != dxbc::OperandType::Null && d_r.type != dxbc::OperandType::Null) {
        const std::string vt = VectorTypeName(ValueType::Uint32, cnt);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _da = " + a.code + ";");
        ctx.Line(vt + " _db = " + b.code + ";");
        WriteOperand(d_q, {"_da / _db", ValueType::Uint32, cnt, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
        WriteOperand(d_r, {"_da % _db", ValueType::Uint32, cnt, false, false, {}, false}, inst_idx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (d_q.type != dxbc::OperandType::Null) {
        WriteOperand(d_q, {WrapParens(a) + " / " + WrapParens(b), ValueType::Uint32, cnt, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      } else if (d_r.type != dxbc::OperandType::Null) {
        WriteOperand(d_r, {WrapParens(a) + " % " + WrapParens(b), ValueType::Uint32, cnt, false, false, {}, false}, inst_idx, 1, false, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::UAddC:
    case Op::USubB: {
      const bool is_add = (inst.opcode == Op::UAddC);
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const uint8_t m = d0.type != dxbc::OperandType::Null ? (d0.writeMask & 0xFu) : (d1.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, ValueType::Uint32, inst_idx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, ValueType::Uint32, inst_idx, 3, ctx);
      const std::string vt = VectorTypeName(ValueType::Uint32, cnt);
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(vt + " _ua = " + a.code + ";");
      ctx.Line(vt + " _ub = " + b.code + ";");
      ctx.Line(vt + " _ur = _ua " + (is_add ? "+" : "-") + " _ub;");
      if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"_ur", ValueType::Uint32, cnt, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      if (d1.type != dxbc::OperandType::Null) {
        const std::string cb = is_add ? "(_ur < _ua ? 1u : 0u)" : "(_ua < _ub ? 1u : 0u)";
        WriteOperand(d1, {cb, ValueType::Uint32, cnt, false, false, {}, false}, inst_idx, 1, false, inst.preciseMask, ctx);
      }
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::CountBits:
      return EmitAluCall1(inst, inst_idx, "countbits", ValueType::Uint32, ValueType::Uint32, ctx);
    case Op::BfRev:
      return EmitAluCall1(inst, inst_idx, "reversebits", ValueType::Uint32, ValueType::Uint32, ctx);
    case Op::FirstBitHi: {
      ctx.needFirstBitHi = true;
      std::string expr;
      if (count == 1) {
        const auto a = ReadOperand(inst.operands[1], mask, ValueType::Uint32, inst_idx, 1, ctx);
        expr = "dxbc_firstbit_hi(" + a.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto a = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, inst_idx, 1, ctx);
          expr += "dxbc_firstbit_hi(" + a.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::FirstBitSHi: {
      ctx.needFirstBitSHi = true;
      std::string expr;
      if (count == 1) {
        const auto a = ReadOperand(inst.operands[1], mask, ValueType::Sint32, inst_idx, 1, ctx);
        expr = "dxbc_firstbit_shi(" + StripTopLevelNegParens(a.code, ctx.mode) + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto a = ReadOperandLane(inst.operands[1], c, ValueType::Sint32, inst_idx, 1, ctx);
          expr += "dxbc_firstbit_shi(" + StripTopLevelNegParens(a.code, ctx.mode) + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::FirstBitLo:
      return EmitAluCall1(inst, inst_idx, "firstbitlow", ValueType::Uint32, ValueType::Sint32, ctx);

    case Op::Bfi: {
      ctx.needBfi = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, inst_idx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, inst_idx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Uint32, inst_idx, 3, ctx);
        const auto d = ReadOperand(inst.operands[4], mask, ValueType::Uint32, inst_idx, 4, ctx);
        expr = "dxbc_bfi(" + w.code + ", " + o.code + ", " + s.code + ", " + d.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Uint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, inst_idx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, inst_idx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Uint32, inst_idx, 3, ctx);
          const auto d = ReadOperandLane(inst.operands[4], c, ValueType::Uint32, inst_idx, 4, ctx);
          expr += "dxbc_bfi(" + w.code + ", " + o.code + ", " + s.code + ", " + d.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::UBfe: {
      ctx.needUbfe = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, inst_idx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, inst_idx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Uint32, inst_idx, 3, ctx);
        expr = "dxbc_ubfe(" + w.code + ", " + o.code + ", " + s.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Uint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, inst_idx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, inst_idx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Uint32, inst_idx, 3, ctx);
          expr += "dxbc_ubfe(" + w.code + ", " + o.code + ", " + s.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IBfe: {
      ctx.needIbfe = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, inst_idx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, inst_idx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Sint32, inst_idx, 3, ctx);
        expr = "dxbc_ibfe(" + w.code + ", " + o.code + ", " + StripTopLevelNegParens(s.code, ctx.mode) + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, inst_idx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, inst_idx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Sint32, inst_idx, 3, ctx);
          expr += "dxbc_ibfe(" + w.code + ", " + o.code + ", " + StripTopLevelNegParens(s.code, ctx.mode) + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::Msad: {
      const auto ref = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, inst_idx, 1, ctx);
      const auto src = ReadOperand(inst.operands[2], 0x3u, ValueType::Uint32, inst_idx, 2, ctx);
      const auto acc = ReadOperand(inst.operands[3], 0xFu, ValueType::Uint32, inst_idx, 3, ctx);
      std::string expr = "msad4(" + ref.code + ", " + src.code + ", " + acc.code + ")";
      if (mask != 0xFu) expr += "." + MaskSuffix(mask);
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit
