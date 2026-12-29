// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

bool IsConstImm(const dxbc::Operand& op) {
  return op.type == dxbc::OperandType::IMMEDIATE32 && op.modifier == dxbc::OperandModifier::NONE;
}

std::string FormatBitMask(uint32_t m) {
  return m <= 15u ? (std::to_string(m) + "u") : HexU32(m);
}

bool HasUniformConstWidthOffset(const dxbc::Operand& w_op,
                                const dxbc::Operand& o_op,
                                uint8_t mask, uint32_t& out_wm,
                                uint32_t& out_om) {
  bool first = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const uint32_t wm = w_op.imm32[w_op.SourceLane(c)] & 31u;
    const uint32_t om = o_op.imm32[o_op.SourceLane(c)] & 31u;
    if (first) {
      out_wm = wm;
      out_om = om;
      first = false;
    } else if (wm != out_wm || om != out_om) {
      return false;
    }
  }
  return !first;
}

bool IsAllZeroImm(const TypedExpr& e) {
  if (!e.is_immediate) return false;
  for (uint8_t i = 0; i < e.lanes; ++i) {
    if (e.imm_bits[i] != 0u) return false;
  }
  return true;
}

bool IsAllOneImm(const TypedExpr& e) {
  if (!e.is_immediate) return false;
  for (uint8_t i = 0; i < e.lanes; ++i) {
    if (e.imm_bits[i] != 1u) return false;
  }
  return true;
}

bool IsZeroOrThisPtr(const dxbc::Operand& op, uint8_t mask) {
  return IsUniformImmBits(op, mask, 0u) || op.type == dxbc::OperandType::THIS_POINTER;
}

bool IsUniformZeroShift(const dxbc::Operand& op, uint8_t mask) {
  if (mask == 0 || op.type != dxbc::OperandType::IMMEDIATE32 || op.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0 && (op.imm32[op.SourceLane(c)] & 31u) != 0u) {
      return false;
    }
  }
  return true;
}

std::string FormatIntAddPair(const dxbc::Instruction& inst, uint32_t inst_idx,
                             uint32_t a_slot, uint32_t b_slot,
                             const TypedExpr& a, const TypedExpr& b,
                             ValueType t, uint8_t mask, EmitContext& ctx) {
  const bool use_u = (t == ValueType::UINT32);
  if (ctx.mode == Mode::READABLE && use_u && inst.operands[b_slot].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[b_slot].modifier == dxbc::OperandModifier::NONE) {
    bool ok_neg = true;
    const uint32_t ref = inst.operands[b_slot].imm32[inst.operands[b_slot].SourceLane(FirstMaskLane(mask))];
    if (ref >= 0xFFFF0001u) {
      for (uint8_t k = 0; k < 4; ++k) {
        if ((mask & (1u << k)) != 0 && inst.operands[b_slot].imm32[inst.operands[b_slot].SourceLane(k)] != ref) {
          ok_neg = false;
          break;
        }
      }
      if (ok_neg) {
        return WrapForPrec(a, ExprPrec::MUL_DIV, ctx.mode) + " - " + FormatUint32(0u - ref);
      }
    }
  }
  if (ctx.mode == Mode::READABLE && !use_u && b.is_immediate && b.code.size() > 1 && b.code[0] == '-' && b.code != "-2147483648" && b.code.find(',') == std::string::npos) {
    return WrapForPrec(a, ExprPrec::MUL_DIV, ctx.mode) + " - " + b.code.substr(1);
  }
  (void)inst_idx;
  (void)a_slot;
  const bool b_is_neg = (b.code.size() > 1 && b.code[0] == '-') || (b.code.size() > 2 && b.code[0] == '(' && b.code[1] == '-');
  return WrapForPrec(a, ExprPrec::MUL_DIV, ctx.mode) + " + " + (b_is_neg ? WrapParens(b) : WrapForPrec(b, ExprPrec::MUL_DIV, ctx.mode));
}

std::string FormatConstUbfe(uint32_t wm, uint32_t om, const TypedExpr& s,
                            bool& out_is_atomic) {
  if (wm == 0u) {
    out_is_atomic = true;
    return "0u";
  }
  out_is_atomic = false;
  if (wm + om >= 32u) {
    return WrapParens(s) + " >> " + std::to_string(om) + "u";
  }
  const std::string bmask = FormatBitMask((1u << wm) - 1u);
  if (om == 0u) {
    return WrapParens(s) + " & " + bmask;
  }
  return "(" + WrapParens(s) + " >> " + std::to_string(om) + "u) & " + bmask;
}

std::string FormatConstIbfe(uint32_t wm, uint32_t om, const TypedExpr& s,
                            bool& out_is_atomic) {
  if (wm == 0u) {
    out_is_atomic = true;
    return "0";
  }
  out_is_atomic = false;
  if (wm + om >= 32u) {
    return WrapParens(s) + " >> " + std::to_string(om) + "u";
  }
  return "(" + WrapParens(s) + " << " + std::to_string(32u - wm - om) + "u) >> " + std::to_string(32u - wm) + "u";
}

std::string FormatConstBfi(uint32_t wm, uint32_t om, const TypedExpr& s,
                           const TypedExpr& d, Mode mode,
                           bool& out_is_atomic) {
  if (wm == 0u) {
    out_is_atomic = d.is_atomic;
    return d.code;
  }
  const uint32_t bitmask = (0xFFFFFFFFu >> (32u - wm)) << om;
  const bool zero_dst = IsAllZeroImm(d);
  std::string ins;
  if (om == 0u) {
    ins = WrapParens(s) + " & " + FormatBitMask(bitmask);
  } else if (wm + om >= 32u) {
    ins = WrapParens(s) + " << " + std::to_string(om) + "u";
  } else {
    ins = "(" + WrapParens(s) + " << " + std::to_string(om) + "u) & " + FormatBitMask(bitmask);
  }
  out_is_atomic = false;
  if (zero_dst) {
    return StripOuterBalancedParens(ins, mode);
  }
  return "(" + ins + ") | (" + WrapParens(d) + " & " + FormatBitMask(~bitmask) + ")";
}

}  // namespace

bool EmitIntAluInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                    EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.write_mask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const ValueType s_type = MinPrecToValueType(dst.min_precision, ValueType::SINT32);
  const ValueType u_type = MinPrecToValueType(dst.min_precision, ValueType::UINT32);

  switch (inst.opcode) {
    case Op::I_ADD: {
      const ValueType add_t =
          ShouldUseUnsignedIntArith(inst, inst_idx, 0, 1, 2, mask, ctx)
              ? ValueType::UINT32
              : s_type;
      if (ctx.mode == Mode::READABLE && (add_t == ValueType::UINT32 || add_t == ValueType::SINT32)) {
        if (IsZeroOrThisPtr(inst.operands[2], mask)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 1, ctx.PhaseTypes())) {
            WriteOperand(dst, ReadOperand(inst.operands[1], mask, add_t, inst_idx, 1, ctx),
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
        if (IsZeroOrThisPtr(inst.operands[1], mask)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 2, ctx.PhaseTypes())) {
            WriteOperand(dst, ReadOperand(inst.operands[2], mask, add_t, inst_idx, 2, ctx),
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "+=", "+", add_t, ctx, false, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "+", add_t, ctx), add_t, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      return true;
    }
    case Op::I_MAD:
    case Op::U_MAD: {
      const bool is_u_mad = (inst.opcode == Op::U_MAD);
      const bool use_u = is_u_mad || ShouldUseUnsignedIntArith(inst, inst_idx, 0, 1, 2, mask, ctx, 3);
      const ValueType mad_t = is_u_mad ? u_type : (use_u ? ValueType::UINT32 : s_type);
      const bool is_32bit_int = (mad_t == ValueType::UINT32 || mad_t == ValueType::SINT32);
      const auto a = ReadOperand(inst.operands[1], mask, mad_t, inst_idx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, mad_t, inst_idx, 2, ctx);
      if (ctx.mode == Mode::READABLE && is_32bit_int) {
        if (IsAllZeroImm(a) || IsAllZeroImm(b)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 3, ctx.PhaseTypes())) {
            const auto c = ReadOperand(inst.operands[3], mask, mad_t, inst_idx, 3, ctx);
            WriteOperand(dst, c, inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
        const uint32_t other_slot = IsAllOneImm(a) ? 2u : (IsAllOneImm(b) ? 1u : 0u);
        if (other_slot != 0u) {
          const auto& other_expr = (other_slot == 1u) ? a : b;
          const auto c = ReadOperand(inst.operands[3], mask, mad_t, inst_idx, 3, ctx);
          if (IsAllZeroImm(c)) {
            if (!IsNoOpSelfCopy(inst, inst_idx, other_slot, ctx.PhaseTypes())) {
              WriteOperand(dst, other_expr, inst_idx, 0, false, inst.precise_mask, ctx);
            }
            return true;
          }
          if (!TryEmitAluCompoundBinary(inst, inst_idx, "+=", "+", mad_t, ctx, false, true, 0, other_slot, 3)) {
            WriteOperand(dst,
                         {FormatIntAddPair(inst, inst_idx, other_slot, 3, other_expr, c, mad_t, mask, ctx),
                          mad_t,
                          count,
                          false,
                          false,
                          {},
                          ExprPrec::ADD_SUB},
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
      }
      const std::string ab = StripTopLevelNegParens(WrapForPrec(a, ExprPrec::UNARY, ctx.mode), ctx.mode) + " * " + StripTopLevelNegParens(WrapForPrec(b, ExprPrec::UNARY, ctx.mode), ctx.mode);
      if (ctx.mode == Mode::READABLE && is_32bit_int) {
        const auto c = ReadOperand(inst.operands[3], mask, mad_t, inst_idx, 3, ctx);
        if (IsAllZeroImm(c)) {
          if (!TryEmitAluCompoundBinary(inst, inst_idx, "*=", "*", mad_t, ctx, false, true, 0, 1, 2)) {
            WriteOperand(dst, {ab, mad_t, count, false, false, {}, ExprPrec::MUL_DIV},
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
      }
      if (ctx.mode == Mode::READABLE && !inst.saturate && dst.type == dxbc::OperandType::TEMP && inst.operands[3].type == dxbc::OperandType::TEMP && dst.Reg() == inst.operands[3].Reg() && inst.operands[3].modifier == dxbc::OperandModifier::NONE && count > 0) {
        const auto& pt = ctx.PhaseTypes();
        StorageBank first_bank = StorageBank::FLOAT32;
        bool ok = true;
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (inst.operands[3].SourceLane(c) != c || pt.GetFusedDefInst(inst_idx, 3, c) >= 0) {
            ok = false;
            break;
          }
          const StorageBank db = pt.GetDefBank(inst_idx, 0, c);
          const StorageBank ub = pt.GetUseBank(inst_idx, 3, c);
          if (db != ub || BankToValueType(db) != mad_t) {
            ok = false;
            break;
          }
          if (first) {
            first_bank = db;
            first = false;
          } else if (db != first_bank) {
            ok = false;
            break;
          }
        }
        if (ok) {
          const std::string lhs = (mask == 0xFu)
                                      ? TempName(dst.Reg(), first_bank)
                                      : (TempName(dst.Reg(), first_bank) + "." + MaskSuffix(mask));
          ctx.Line(lhs + " += " + ab + ";");
          return true;
        }
      }
      const auto c = ReadOperand(inst.operands[3], mask, mad_t, inst_idx, 3, ctx);
      std::string tail;
      if (ctx.mode == Mode::READABLE && use_u && inst.operands[3].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[3].modifier == dxbc::OperandModifier::NONE) {
        bool ok_neg = true;
        const uint32_t ref = inst.operands[3].imm32[inst.operands[3].SourceLane(FirstMaskLane(mask))];
        if (ref >= 0xFFFF0001u) {
          for (uint8_t k = 0; k < 4; ++k) {
            if ((mask & (1u << k)) != 0 && inst.operands[3].imm32[inst.operands[3].SourceLane(k)] != ref) {
              ok_neg = false;
              break;
            }
          }
          if (ok_neg) tail = " - " + FormatUint32(0u - ref);
        }
      }
      if (tail.empty()) {
        if (ctx.mode == Mode::READABLE && !use_u && c.is_immediate && c.code.size() > 1 && c.code[0] == '-' && c.code != "-2147483648" && c.code.find(',') == std::string::npos) {
          tail = " - " + c.code.substr(1);
        } else {
          tail = " + " + WrapParens(c);
        }
      }
      TypedExpr res{ab + tail, mad_t, count, false, false, {}};
      WriteOperand(dst, res, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::I_MIN: return EmitAluCall2(inst, inst_idx, "min", s_type, ctx);
    case Op::I_MAX: return EmitAluCall2(inst, inst_idx, "max", s_type, ctx);
    case Op::U_MIN: return EmitAluCall2(inst, inst_idx, "min", u_type, ctx);
    case Op::U_MAX: return EmitAluCall2(inst, inst_idx, "max", u_type, ctx);
    case Op::I_NEG: {
      const auto a = ReadOperand(inst.operands[1], mask, s_type, inst_idx, 1, ctx);
      WriteOperand(dst, {"-" + WrapParens(a), s_type, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::AND:
      if (ctx.mode == Mode::READABLE && u_type == ValueType::UINT32) {
        if (IsUniformImmBits(inst.operands[2], mask, 0xFFFFFFFFu)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 1, ctx.PhaseTypes())) {
            WriteOperand(dst, ReadOperand(inst.operands[1], mask, u_type, inst_idx, 1, ctx),
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
        if (IsUniformImmBits(inst.operands[1], mask, 0xFFFFFFFFu)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 2, ctx.PhaseTypes())) {
            WriteOperand(dst, ReadOperand(inst.operands[2], mask, u_type, inst_idx, 2, ctx),
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "&=", "&", u_type, ctx, false, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "&", u_type, ctx), u_type, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      return true;
    case Op::OR:
      if (ctx.mode == Mode::READABLE && u_type == ValueType::UINT32) {
        if (IsUniformImmBits(inst.operands[2], mask, 0u)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 1, ctx.PhaseTypes())) {
            WriteOperand(dst, ReadOperand(inst.operands[1], mask, u_type, inst_idx, 1, ctx),
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
        if (IsUniformImmBits(inst.operands[1], mask, 0u)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 2, ctx.PhaseTypes())) {
            WriteOperand(dst, ReadOperand(inst.operands[2], mask, u_type, inst_idx, 2, ctx),
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "|=", "|", u_type, ctx, false, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "|", u_type, ctx), u_type, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      return true;
    case Op::XOR:
      if (ctx.mode == Mode::READABLE && u_type == ValueType::UINT32) {
        if (IsUniformImmBits(inst.operands[2], mask, 0u)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 1, ctx.PhaseTypes())) {
            WriteOperand(dst, ReadOperand(inst.operands[1], mask, u_type, inst_idx, 1, ctx),
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
        if (IsUniformImmBits(inst.operands[1], mask, 0u)) {
          if (!IsNoOpSelfCopy(inst, inst_idx, 2, ctx.PhaseTypes())) {
            WriteOperand(dst, ReadOperand(inst.operands[2], mask, u_type, inst_idx, 2, ctx),
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          return true;
        }
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "^=", "^", u_type, ctx, false, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "^", u_type, ctx), u_type, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      return true;
    case Op::NOT: {
      const auto a = ReadOperand(inst.operands[1], mask, u_type, inst_idx, 1, ctx);
      WriteOperand(dst, {"~" + WrapParens(a), u_type, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::I_SHL:
      if (ctx.mode == Mode::READABLE && u_type == ValueType::UINT32 && IsUniformZeroShift(inst.operands[2], mask)) {
        if (!IsNoOpSelfCopy(inst, inst_idx, 1, ctx.PhaseTypes())) {
          WriteOperand(dst, ReadOperand(inst.operands[1], mask, u_type, inst_idx, 1, ctx),
                       inst_idx, 0, false, inst.precise_mask, ctx);
        }
        return true;
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "<<=", "<<", u_type, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "<<", u_type, ctx, true), u_type, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      return true;
    case Op::U_SHR:
      if (ctx.mode == Mode::READABLE && u_type == ValueType::UINT32 && IsUniformZeroShift(inst.operands[2], mask)) {
        if (!IsNoOpSelfCopy(inst, inst_idx, 1, ctx.PhaseTypes())) {
          WriteOperand(dst, ReadOperand(inst.operands[1], mask, u_type, inst_idx, 1, ctx),
                       inst_idx, 0, false, inst.precise_mask, ctx);
        }
        return true;
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, ">>=", ">>", u_type, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, ">>", u_type, ctx, true), u_type, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      return true;
    case Op::I_SHR:
      if (ctx.mode == Mode::READABLE && s_type == ValueType::SINT32 && IsUniformZeroShift(inst.operands[2], mask)) {
        if (!IsNoOpSelfCopy(inst, inst_idx, 1, ctx.PhaseTypes())) {
          WriteOperand(dst, ReadOperand(inst.operands[1], mask, s_type, inst_idx, 1, ctx),
                       inst_idx, 0, false, inst.precise_mask, ctx);
        }
        return true;
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, ">>=", ">>", s_type, ctx, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, ">>", s_type, ctx, true), s_type, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      return true;

    case Op::I_MUL:
    case Op::U_MUL: {
      const bool is_signed = (inst.opcode == Op::I_MUL);
      const ValueType t = is_signed ? ValueType::SINT32 : ValueType::UINT32;
      const auto& d_hi = inst.operands[0];
      const auto& d_lo = inst.operands[1];
      const uint8_t m = d_hi.type != dxbc::OperandType::Null ? (d_hi.write_mask & 0xFu) : (d_lo.write_mask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, t, inst_idx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, t, inst_idx, 3, ctx);
      if (d_hi.type != dxbc::OperandType::Null && d_lo.type != dxbc::OperandType::Null) {
        if (is_signed)
          ctx.need_imul_hi = true;
        else
          ctx.need_umul_hi = true;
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
        WriteOperand(d_hi, {hi_expr, t, cnt, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
        WriteOperand(d_lo, {"_ma * _mb", t, cnt, false, false, {}}, inst_idx, 1, false, inst.precise_mask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (d_lo.type != dxbc::OperandType::Null) {
        const ValueType mul_t =
            (is_signed && ShouldUseUnsignedIntArith(inst, inst_idx, 1, 2, 3, m, ctx))
                ? ValueType::UINT32
                : t;
        const auto ma = (mul_t != t) ? ReadOperand(inst.operands[2], m, mul_t, inst_idx, 2, ctx) : a;
        const auto mb = (mul_t != t) ? ReadOperand(inst.operands[3], m, mul_t, inst_idx, 3, ctx) : b;
        if (ctx.mode == Mode::READABLE) {
          if (IsAllZeroImm(ma) || IsAllZeroImm(mb)) {
            TypedExpr z;
            z.type = mul_t;
            z.lanes = cnt;
            z.is_atomic = true;
            z.is_immediate = true;
            z.code = (mul_t == ValueType::UINT32) ? "0u" : "0";
            WriteOperand(d_lo, z, inst_idx, 1, false, inst.precise_mask, ctx);
            return true;
          }
          if (IsAllOneImm(mb)) {
            if (!IsNoOpSelfCopy(inst, inst_idx, 2, ctx.PhaseTypes(), 1)) {
              WriteOperand(d_lo, ma, inst_idx, 1, false, inst.precise_mask, ctx);
            }
            return true;
          }
          if (IsAllOneImm(ma)) {
            if (!IsNoOpSelfCopy(inst, inst_idx, 3, ctx.PhaseTypes(), 1)) {
              WriteOperand(d_lo, mb, inst_idx, 1, false, inst.precise_mask, ctx);
            }
            return true;
          }
        }
        if (!TryEmitAluCompoundBinary(inst, inst_idx, "*=", "*", mul_t, ctx, false, true, 1, 2, 3)) {
          WriteOperand(d_lo, {WrapForPrec(ma, ExprPrec::UNARY, ctx.mode) + " * " + WrapForPrec(mb, ExprPrec::UNARY, ctx.mode), mul_t, cnt, false, false, {}},
                       inst_idx, 1, false, inst.precise_mask, ctx);
        }
      } else if (d_hi.type != dxbc::OperandType::Null) {
        if (is_signed)
          ctx.need_imul_hi = true;
        else
          ctx.need_umul_hi = true;
        if (cnt > 1) {
          const std::string vt = VectorTypeName(t, cnt);
          const char* fn = is_signed ? "dxbc_imul_hi" : "dxbc_umul_hi";
          ctx.Line("{");
          ctx.indent++;
          ctx.Line(vt + " _ma = " + StripTopLevelNegParens(a.code, ctx.mode) + ";");
          ctx.Line(vt + " _mb = " + StripTopLevelNegParens(b.code, ctx.mode) + ";");
          std::string hi_expr = vt + "(";
          uint8_t k = 0;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((m & (1u << c)) == 0) continue;
            if (k > 0) hi_expr += ", ";
            hi_expr += std::string(fn) + "(_ma." + LaneChar(k) + ", _mb." + LaneChar(k) + ")";
            ++k;
          }
          hi_expr += ")";
          WriteOperand(d_hi, {hi_expr, t, cnt, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
          ctx.indent--;
          ctx.Line("}");
        } else {
          std::string hi_expr = std::string(is_signed ? "dxbc_imul_hi(" : "dxbc_umul_hi(") + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")";
          WriteOperand(d_hi, {hi_expr, t, cnt, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
        }
      }
      return true;
    }

    case Op::U_DIV: {
      const auto& d_q = inst.operands[0];
      const auto& d_r = inst.operands[1];
      const uint8_t m = d_q.type != dxbc::OperandType::Null ? (d_q.write_mask & 0xFu) : (d_r.write_mask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, ValueType::UINT32, inst_idx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, ValueType::UINT32, inst_idx, 3, ctx);
      if (d_q.type != dxbc::OperandType::Null && d_r.type != dxbc::OperandType::Null) {
        const std::string vt = VectorTypeName(ValueType::UINT32, cnt);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _da = " + a.code + ";");
        ctx.Line(vt + " _db = " + b.code + ";");
        WriteOperand(d_q, {"_da / _db", ValueType::UINT32, cnt, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
        WriteOperand(d_r, {"_da % _db", ValueType::UINT32, cnt, false, false, {}}, inst_idx, 1, false, inst.precise_mask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (d_q.type != dxbc::OperandType::Null) {
        if (!TryEmitAluCompoundBinary(inst, inst_idx, "/=", "/", ValueType::UINT32, ctx, false, false, 0, 2, 3)) {
          WriteOperand(d_q, {WrapParens(a) + " / " + WrapParens(b), ValueType::UINT32, cnt, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
        }
      } else if (d_r.type != dxbc::OperandType::Null) {
        if (!TryEmitAluCompoundBinary(inst, inst_idx, "%=", "%", ValueType::UINT32, ctx, false, false, 1, 2, 3)) {
          WriteOperand(d_r, {WrapParens(a) + " % " + WrapParens(b), ValueType::UINT32, cnt, false, false, {}}, inst_idx, 1, false, inst.precise_mask, ctx);
        }
      }
      return true;
    }

    case Op::U_ADD_C:
    case Op::U_SUB_B: {
      const bool is_add = (inst.opcode == Op::U_ADD_C);
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const uint8_t m = d0.type != dxbc::OperandType::Null ? (d0.write_mask & 0xFu) : (d1.write_mask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto a = ReadOperand(inst.operands[2], m, ValueType::UINT32, inst_idx, 2, ctx);
      const auto b = ReadOperand(inst.operands[3], m, ValueType::UINT32, inst_idx, 3, ctx);
      const std::string vt = VectorTypeName(ValueType::UINT32, cnt);
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(vt + " _ua = " + a.code + ";");
      ctx.Line(vt + " _ub = " + b.code + ";");
      ctx.Line(vt + " _ur = _ua " + (is_add ? "+" : "-") + " _ub;");
      if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"_ur", ValueType::UINT32, cnt, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      if (d1.type != dxbc::OperandType::Null) {
        const std::string cb = is_add ? "(_ur < _ua ? 1u : 0u)" : "(_ua < _ub ? 1u : 0u)";
        WriteOperand(d1, {cb, ValueType::UINT32, cnt, false, false, {}}, inst_idx, 1, false, inst.precise_mask, ctx);
      }
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::COUNT_BITS:
      return EmitAluCall1(inst, inst_idx, "countbits", ValueType::UINT32, ValueType::UINT32, ctx);
    case Op::BF_REV:
      return EmitAluCall1(inst, inst_idx, "reversebits", ValueType::UINT32, ValueType::UINT32, ctx);
    case Op::FIRST_BIT_HI: {
      std::string expr;
      bool is_atomic = true;
      if (count == 1) {
        const auto a = ReadOperand(inst.operands[1], mask, ValueType::UINT32, inst_idx, 1, ctx);
        if (ctx.mode == Mode::READABLE && a.is_atomic) {
          expr = a.code + " == 0u ? -1 : 31 - firstbithigh(" + a.code + ")";
          is_atomic = false;
        } else {
          ctx.need_first_bit_hi = true;
          expr = "dxbc_firstbit_hi(" + a.code + ")";
        }
      } else {
        std::vector<TypedExpr> args;
        bool all_atomic = (ctx.mode == Mode::READABLE);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const auto a = ReadOperandLane(inst.operands[1], c, ValueType::UINT32, inst_idx, 1, ctx);
          if (!a.is_atomic) all_atomic = false;
          args.push_back(a);
        }
        if (!all_atomic) ctx.need_first_bit_hi = true;
        expr = VectorTypeName(ValueType::SINT32, count) + "(";
        for (size_t i = 0; i < args.size(); ++i) {
          if (i > 0) expr += ", ";
          if (all_atomic) {
            expr += args[i].code + " == 0u ? -1 : 31 - firstbithigh(" + args[i].code + ")";
          } else {
            expr += "dxbc_firstbit_hi(" + args[i].code + ")";
          }
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::SINT32, count, is_atomic, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::FIRST_BIT_S_HI: {
      std::string expr;
      bool is_atomic = true;
      if (count == 1) {
        const auto a = ReadOperand(inst.operands[1], mask, ValueType::SINT32, inst_idx, 1, ctx);
        const std::string ac = StripTopLevelNegParens(a.code, ctx.mode);
        if (ctx.mode == Mode::READABLE && a.is_atomic) {
          expr = "(" + ac + " == 0 || " + ac + " == -1) ? -1 : 31 - firstbithigh(" + ac + ")";
          is_atomic = false;
        } else {
          ctx.need_first_bit_s_hi = true;
          expr = "dxbc_firstbit_shi(" + ac + ")";
        }
      } else {
        std::vector<TypedExpr> args;
        bool all_atomic = (ctx.mode == Mode::READABLE);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const auto a = ReadOperandLane(inst.operands[1], c, ValueType::SINT32, inst_idx, 1, ctx);
          if (!a.is_atomic) all_atomic = false;
          args.push_back(a);
        }
        if (!all_atomic) ctx.need_first_bit_s_hi = true;
        expr = VectorTypeName(ValueType::SINT32, count) + "(";
        for (size_t i = 0; i < args.size(); ++i) {
          if (i > 0) expr += ", ";
          const std::string ac = StripTopLevelNegParens(args[i].code, ctx.mode);
          if (all_atomic) {
            expr.push_back('(');
            expr += ac;
            expr += " == 0 || ";
            expr += ac;
            expr += " == -1) ? -1 : 31 - firstbithigh(";
            expr += ac;
            expr.push_back(')');
          } else {
            expr += "dxbc_firstbit_shi(";
            expr += ac;
            expr.push_back(')');
          }
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::SINT32, count, is_atomic, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::FIRST_BIT_LO:
      return EmitAluCall1(inst, inst_idx, "firstbitlow", ValueType::UINT32, ValueType::SINT32, ctx);

    case Op::BFI: {
      if (ctx.mode == Mode::READABLE && IsConstImm(inst.operands[1]) && IsConstImm(inst.operands[2])) {
        uint32_t wm = 0, om = 0;
        if (HasUniformConstWidthOffset(inst.operands[1], inst.operands[2], mask, wm, om)) {
          const auto s = ReadOperand(inst.operands[3], mask, ValueType::UINT32, inst_idx, 3, ctx);
          const auto d = ReadOperand(inst.operands[4], mask, ValueType::UINT32, inst_idx, 4, ctx);
          bool is_atomic = false;
          const std::string expr = FormatConstBfi(wm, om, s, d, ctx.mode, is_atomic);
          WriteOperand(dst, {expr, ValueType::UINT32, count, is_atomic, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
          return true;
        }
        std::string expr = VectorTypeName(ValueType::UINT32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const uint32_t lw = inst.operands[1].imm32[inst.operands[1].SourceLane(c)] & 31u;
          const uint32_t lo = inst.operands[2].imm32[inst.operands[2].SourceLane(c)] & 31u;
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::UINT32, inst_idx, 3, ctx);
          const auto d = ReadOperandLane(inst.operands[4], c, ValueType::UINT32, inst_idx, 4, ctx);
          bool lane_atomic = false;
          expr += FormatConstBfi(lw, lo, s, d, ctx.mode, lane_atomic);
        }
        expr.push_back(')');
        WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
        return true;
      }
      ctx.need_bfi = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::UINT32, inst_idx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::UINT32, inst_idx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::UINT32, inst_idx, 3, ctx);
        const auto d = ReadOperand(inst.operands[4], mask, ValueType::UINT32, inst_idx, 4, ctx);
        expr = "dxbc_bfi(" + w.code + ", " + o.code + ", " + s.code + ", " + d.code + ")";
      } else {
        expr = VectorTypeName(ValueType::UINT32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::UINT32, inst_idx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::UINT32, inst_idx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::UINT32, inst_idx, 3, ctx);
          const auto d = ReadOperandLane(inst.operands[4], c, ValueType::UINT32, inst_idx, 4, ctx);
          expr += "dxbc_bfi(" + w.code + ", " + o.code + ", " + s.code + ", " + d.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::U_BFE: {
      if (ctx.mode == Mode::READABLE && IsConstImm(inst.operands[1]) && IsConstImm(inst.operands[2])) {
        uint32_t wm = 0, om = 0;
        if (HasUniformConstWidthOffset(inst.operands[1], inst.operands[2], mask, wm, om)) {
          const auto s = ReadOperand(inst.operands[3], mask, ValueType::UINT32, inst_idx, 3, ctx);
          bool is_atomic = false;
          const std::string expr = FormatConstUbfe(wm, om, s, is_atomic);
          WriteOperand(dst, {expr, ValueType::UINT32, count, is_atomic, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
          return true;
        }
        std::string expr = VectorTypeName(ValueType::UINT32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const uint32_t lw = inst.operands[1].imm32[inst.operands[1].SourceLane(c)] & 31u;
          const uint32_t lo = inst.operands[2].imm32[inst.operands[2].SourceLane(c)] & 31u;
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::UINT32, inst_idx, 3, ctx);
          bool lane_atomic = false;
          expr += FormatConstUbfe(lw, lo, s, lane_atomic);
        }
        expr.push_back(')');
        WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
        return true;
      }
      ctx.need_ubfe = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::UINT32, inst_idx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::UINT32, inst_idx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::UINT32, inst_idx, 3, ctx);
        expr = "dxbc_ubfe(" + w.code + ", " + o.code + ", " + s.code + ")";
      } else {
        expr = VectorTypeName(ValueType::UINT32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::UINT32, inst_idx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::UINT32, inst_idx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::UINT32, inst_idx, 3, ctx);
          expr += "dxbc_ubfe(" + w.code + ", " + o.code + ", " + s.code + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::I_BFE: {
      if (ctx.mode == Mode::READABLE && IsConstImm(inst.operands[1]) && IsConstImm(inst.operands[2])) {
        uint32_t wm = 0, om = 0;
        if (HasUniformConstWidthOffset(inst.operands[1], inst.operands[2], mask, wm, om)) {
          const auto s = ReadOperand(inst.operands[3], mask, ValueType::SINT32, inst_idx, 3, ctx);
          bool is_atomic = false;
          const std::string expr = FormatConstIbfe(wm, om, s, is_atomic);
          WriteOperand(dst, {expr, ValueType::SINT32, count, is_atomic, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
          return true;
        }
        std::string expr = VectorTypeName(ValueType::SINT32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const uint32_t lw = inst.operands[1].imm32[inst.operands[1].SourceLane(c)] & 31u;
          const uint32_t lo = inst.operands[2].imm32[inst.operands[2].SourceLane(c)] & 31u;
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::SINT32, inst_idx, 3, ctx);
          bool lane_atomic = false;
          expr += FormatConstIbfe(lw, lo, s, lane_atomic);
        }
        expr.push_back(')');
        WriteOperand(dst, {expr, ValueType::SINT32, count, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
        return true;
      }
      ctx.need_ibfe = true;
      std::string expr;
      if (count == 1) {
        const auto w = ReadOperand(inst.operands[1], mask, ValueType::UINT32, inst_idx, 1, ctx);
        const auto o = ReadOperand(inst.operands[2], mask, ValueType::UINT32, inst_idx, 2, ctx);
        const auto s = ReadOperand(inst.operands[3], mask, ValueType::SINT32, inst_idx, 3, ctx);
        expr = "dxbc_ibfe(" + w.code + ", " + o.code + ", " + StripTopLevelNegParens(s.code, ctx.mode) + ")";
      } else {
        expr = VectorTypeName(ValueType::SINT32, count) + "(";
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const auto w = ReadOperandLane(inst.operands[1], c, ValueType::UINT32, inst_idx, 1, ctx);
          const auto o = ReadOperandLane(inst.operands[2], c, ValueType::UINT32, inst_idx, 2, ctx);
          const auto s = ReadOperandLane(inst.operands[3], c, ValueType::SINT32, inst_idx, 3, ctx);
          expr += "dxbc_ibfe(" + w.code + ", " + o.code + ", " + StripTopLevelNegParens(s.code, ctx.mode) + ")";
        }
        expr.push_back(')');
      }
      WriteOperand(dst, {expr, ValueType::SINT32, count, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::MSAD: {
      const auto ref = ReadOperandLane(inst.operands[1], 0, ValueType::UINT32, inst_idx, 1, ctx);
      const auto src = ReadOperand(inst.operands[2], 0x3u, ValueType::UINT32, inst_idx, 2, ctx);
      const auto acc = ReadOperand(inst.operands[3], 0xFu, ValueType::UINT32, inst_idx, 3, ctx);
      std::string expr = "msad4(" + ref.code + ", " + src.code + ", " + acc.code + ")";
      if (mask != 0xFu) expr += "." + MaskSuffix(mask);
      WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit
