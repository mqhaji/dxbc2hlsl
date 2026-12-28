// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

bool EmitIntAluInst(const dxbc::Instruction& inst, uint32_t instIdx,
                    EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const ValueType sType = MinPrecToValueType(dst.minPrecision, ValueType::Sint32);
  const ValueType uType = MinPrecToValueType(dst.minPrecision, ValueType::Uint32);

  switch (inst.opcode) {
    case Op::IAdd: {
      const ValueType addT =
          ShouldUseUnsignedIntArith(inst, instIdx, 0, 1, 2, mask, ctx)
              ? ValueType::Uint32
              : sType;
      if (!TryEmitAluCompoundBinary(inst, instIdx, "+=", "+", addT, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, "+", addT, ctx), addT, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    }
    case Op::IMad: {
      const auto a = ReadOperand(inst.operands[1], mask, sType, instIdx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, sType, instIdx, 2, ctx);
      const auto c = ReadOperand(inst.operands[3], mask, sType, instIdx, 3, ctx);
      TypedExpr res{WrapParens(a) + " * " + WrapParens(b) + " + " + WrapParens(c), sType, count, false, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::UMad: {
      const auto a = ReadOperand(inst.operands[1], mask, uType, instIdx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, uType, instIdx, 2, ctx);
      const auto c = ReadOperand(inst.operands[3], mask, uType, instIdx, 3, ctx);
      TypedExpr res{WrapParens(a) + " * " + WrapParens(b) + " + " + WrapParens(c), uType, count, false, false, {}, false};
      WriteOperand(dst, res, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IMin: return EmitAluCall2(inst, instIdx, "min", sType, ctx);
    case Op::IMax: return EmitAluCall2(inst, instIdx, "max", sType, ctx);
    case Op::UMin: return EmitAluCall2(inst, instIdx, "min", uType, ctx);
    case Op::UMax: return EmitAluCall2(inst, instIdx, "max", uType, ctx);
    case Op::INeg: {
      const auto a = ReadOperand(inst.operands[1], mask, sType, instIdx, 1, ctx);
      WriteOperand(dst, {"-" + WrapParens(a), sType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::And:
      if (!TryEmitAluCompoundBinary(inst, instIdx, "&=", "&", uType, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, "&", uType, ctx), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Or:
      if (!TryEmitAluCompoundBinary(inst, instIdx, "|=", "|", uType, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, "|", uType, ctx), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Xor:
      if (!TryEmitAluCompoundBinary(inst, instIdx, "^=", "^", uType, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, "^", uType, ctx), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::Not: {
      const auto a = ReadOperand(inst.operands[1], mask, uType, instIdx, 1, ctx);
      WriteOperand(dst, {"~" + WrapParens(a), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IShl:
      if (!TryEmitAluCompoundBinary(inst, instIdx, "<<=", "<<", uType, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, "<<", uType, ctx, true), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::UShr:
      if (!TryEmitAluCompoundBinary(inst, instIdx, ">>=", ">>", uType, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, ">>", uType, ctx, true), uType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    case Op::IShr:
      if (!TryEmitAluCompoundBinary(inst, instIdx, ">>=", ">>", sType, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, instIdx, ">>", sType, ctx, true), sType, count, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;

    case Op::IMul:
    case Op::UMul: {
      const bool isSigned = (inst.opcode == Op::IMul);
      const ValueType t = isSigned ? ValueType::Sint32 : ValueType::Uint32;
      const auto& dHi = inst.operands[0];
      const auto& dLo = inst.operands[1];
      const uint8_t m = dHi.type != dxbc::OperandType::Null ? (dHi.writeMask & 0xFu) : (dLo.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, t, instIdx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, t, instIdx, 3, ctx);
      if (dHi.type != dxbc::OperandType::Null && dLo.type != dxbc::OperandType::Null) {
        if (isSigned) ctx.needImulHi = true; else ctx.needUmulHi = true;
        const std::string vt = VectorTypeName(t, cnt);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _ma = " + StripTopLevelNegParens(a.code, ctx.mode) + ";");
        ctx.Line(vt + " _mb = " + StripTopLevelNegParens(b.code, ctx.mode) + ";");
        std::string hiExpr = isSigned ? "dxbc_imul_hi(_ma, _mb)" : "dxbc_umul_hi(_ma, _mb)";
        if (cnt > 1) {
          hiExpr = vt + "(";
          uint8_t k = 0;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((m & (1u << c)) == 0) continue;
            if (k > 0) hiExpr += ", ";
            hiExpr += std::string(isSigned ? "dxbc_imul_hi" : "dxbc_umul_hi") +
                      "(_ma." + LaneChar(k) + ", _mb." + LaneChar(k) + ")";
            ++k;
          }
          hiExpr += ")";
        }
        WriteOperand(dHi, {hiExpr, t, cnt, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
        WriteOperand(dLo, {"_ma * _mb", t, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (dLo.type != dxbc::OperandType::Null) {
        const ValueType mulT =
            (isSigned && ShouldUseUnsignedIntArith(inst, instIdx, 1, 2, 3, m, ctx))
                ? ValueType::Uint32
                : t;
        const auto ma = (mulT != t) ? ReadOperand(inst.operands[2], m, mulT, instIdx, 2, ctx) : a;
        const auto mb = (mulT != t) ? ReadOperand(inst.operands[3], m, mulT, instIdx, 3, ctx) : b;
        WriteOperand(dLo, {WrapForPrec(ma, ExprPrec::Unary, ctx.mode) + " * " +
                               WrapForPrec(mb, ExprPrec::Unary, ctx.mode),
                           mulT, cnt, false, false, {}, false},
                     instIdx, 1, false, inst.preciseMask, ctx);
      } else if (dHi.type != dxbc::OperandType::Null) {
        if (isSigned) ctx.needImulHi = true; else ctx.needUmulHi = true;
        std::string hiExpr = std::string(isSigned ? "dxbc_imul_hi(" : "dxbc_umul_hi(") +
                             StripTopLevelNegParens(a.code, ctx.mode) + ", " +
                             StripTopLevelNegParens(b.code, ctx.mode) + ")";
        WriteOperand(dHi, {hiExpr, t, cnt, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::UDiv: {
      const auto& dQ = inst.operands[0];
      const auto& dR = inst.operands[1];
      const uint8_t m = dQ.type != dxbc::OperandType::Null ? (dQ.writeMask & 0xFu) : (dR.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, ValueType::Uint32, instIdx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, ValueType::Uint32, instIdx, 3, ctx);
      if (dQ.type != dxbc::OperandType::Null && dR.type != dxbc::OperandType::Null) {
        const std::string vt = VectorTypeName(ValueType::Uint32, cnt);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _da = " + a.code + ";");
        ctx.Line(vt + " _db = " + b.code + ";");
        WriteOperand(dQ, {"_da / _db", ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
        WriteOperand(dR, {"_da % _db", ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (dQ.type != dxbc::OperandType::Null) {
        WriteOperand(dQ, {WrapParens(a) + " / " + WrapParens(b), ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      } else if (dR.type != dxbc::OperandType::Null) {
        WriteOperand(dR, {WrapParens(a) + " % " + WrapParens(b), ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::UAddC:
    case Op::USubB: {
      const bool isAdd = (inst.opcode == Op::UAddC);
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const uint8_t m = d0.type != dxbc::OperandType::Null ? (d0.writeMask & 0xFu) : (d1.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, ValueType::Uint32, instIdx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, ValueType::Uint32, instIdx, 3, ctx);
      const std::string vt = VectorTypeName(ValueType::Uint32, cnt);
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(vt + " _ua = " + a.code + ";");
      ctx.Line(vt + " _ub = " + b.code + ";");
      ctx.Line(vt + " _ur = _ua " + (isAdd ? "+" : "-") + " _ub;");
      if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"_ur", ValueType::Uint32, cnt, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      }
      if (d1.type != dxbc::OperandType::Null) {
        const std::string cb = isAdd ? "(_ur < _ua ? 1u : 0u)" : "(_ua < _ub ? 1u : 0u)";
        WriteOperand(d1, {cb, ValueType::Uint32, cnt, false, false, {}, false}, instIdx, 1, false, inst.preciseMask, ctx);
      }
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::CountBits:
      return EmitAluCall1(inst, instIdx, "countbits", ValueType::Uint32, ValueType::Uint32, ctx);
    case Op::BfRev:
      return EmitAluCall1(inst, instIdx, "reversebits", ValueType::Uint32, ValueType::Uint32, ctx);
    case Op::FirstBitHi: {
      ctx.needFirstBitHi = true;
      std::string expr;
      if (count == 1) {
        const auto a = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
        expr = "dxbc_firstbit_hi(" + a.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto a = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, instIdx, 1, ctx);
          expr += "dxbc_firstbit_hi(" + a.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::FirstBitSHi: {
      ctx.needFirstBitSHi = true;
      std::string expr;
      if (count == 1) {
        const auto a = ReadOperand(inst.operands[1], mask, ValueType::Sint32, instIdx, 1, ctx);
        expr = "dxbc_firstbit_shi(" + StripTopLevelNegParens(a.code, ctx.mode) + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto a = ReadOperandLane(inst.operands[1], c, ValueType::Sint32, instIdx, 1, ctx);
          expr += "dxbc_firstbit_shi(" + StripTopLevelNegParens(a.code, ctx.mode) + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::FirstBitLo:
      return EmitAluCall1(inst, instIdx, "firstbitlow", ValueType::Uint32, ValueType::Sint32, ctx);

    case Op::Bfi: {
      ctx.needBfi = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, instIdx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Uint32, instIdx, 3, ctx);
        const auto d = ReadOperand(inst.operands[4], mask, ValueType::Uint32, instIdx, 4, ctx);
        expr = "dxbc_bfi(" + w.code + ", " + o.code + ", " + s.code + ", " + d.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Uint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, instIdx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, instIdx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Uint32, instIdx, 3, ctx);
          const auto d = ReadOperandLane(inst.operands[4], c, ValueType::Uint32, instIdx, 4, ctx);
          expr += "dxbc_bfi(" + w.code + ", " + o.code + ", " + s.code + ", " + d.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::UBfe: {
      ctx.needUbfe = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, instIdx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Uint32, instIdx, 3, ctx);
        expr = "dxbc_ubfe(" + w.code + ", " + o.code + ", " + s.code + ")";
      } else {
        expr = VectorTypeName(ValueType::Uint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, instIdx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, instIdx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Uint32, instIdx, 3, ctx);
          expr += "dxbc_ubfe(" + w.code + ", " + o.code + ", " + s.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::IBfe: {
      ctx.needIbfe = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::Uint32, instIdx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::Uint32, instIdx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::Sint32, instIdx, 3, ctx);
        expr = "dxbc_ibfe(" + w.code + ", " + o.code + ", " + StripTopLevelNegParens(s.code, ctx.mode) + ")";
      } else {
        expr = VectorTypeName(ValueType::Sint32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::Uint32, instIdx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::Uint32, instIdx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::Sint32, instIdx, 3, ctx);
          expr += "dxbc_ibfe(" + w.code + ", " + o.code + ", " + StripTopLevelNegParens(s.code, ctx.mode) + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::Sint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::Msad: {
      const auto ref = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, instIdx, 1, ctx);
      const auto src = ReadOperand(inst.operands[2], 0x3u, ValueType::Uint32, instIdx, 2, ctx);
      const auto acc = ReadOperand(inst.operands[3], 0xFu, ValueType::Uint32, instIdx, 3, ctx);
      std::string expr = "msad4(" + ref.code + ", " + src.code + ", " + acc.code + ")";
      if (mask != 0xFu) expr += "." + MaskSuffix(mask);
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false}, instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit
