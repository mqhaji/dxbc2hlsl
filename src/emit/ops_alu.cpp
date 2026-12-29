// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string FormatShiftAmount(const TypedExpr& b, ValueType type,
                              bool wrap_outer) {
  if (b.is_immediate) {
    bool all_same = true;
    for (uint8_t k = 1; k < b.lanes; ++k) {
      if (b.imm_bits[k] != b.imm_bits[0]) {
        all_same = false;
        break;
      }
    }
    if (all_same) {
      return std::to_string(b.imm_bits[0] & 31u) + "u";
    }
    std::string v = VectorTypeName(ValueType::UINT32, b.lanes) + "(";
    for (uint8_t k = 0; k < b.lanes; ++k) {
      if (k > 0) v += ", ";
      v += std::to_string(b.imm_bits[k] & 31u) + "u";
    }
    v.push_back(')');
    return v;
  }
  const std::string inner =
      (type == ValueType::SINT32)
          ? ("(" + VectorTypeName(ValueType::UINT32, b.lanes) + ")" + WrapParens(b) + " & 31u")
          : (WrapParens(b) + " & 31u");
  return wrap_outer ? ("(" + inner + ")") : inner;
}

}  // namespace

std::string EmitAluBinaryOp(const dxbc::Instruction& inst, uint32_t inst_idx,
                            const char* op_str, ValueType type, EmitContext& ctx,
                            bool mask_shift) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.type == dxbc::OperandType::TEMP || dst.type == dxbc::OperandType::OUTPUT || dst.type == dxbc::OperandType::INDEXABLE_TEMP
                           ? (dst.write_mask & 0xFu)
                           : 1u;
  const bool is_mul_div = (op_str[0] == '*' || op_str[0] == '/') && op_str[1] == '\0';
  const bool is_add = op_str[0] == '+' && op_str[1] == '\0';
  const uint8_t first_lane = FirstMaskLane(mask);
  uint8_t dummy_lane = 0;
  const bool allow_splat = (ctx.mode == Mode::READABLE && !mask_shift && (is_mul_div || is_add) && MaskLaneCount(mask) > 1);
  const bool a_splat = allow_splat && IsEffectiveSplattedScalar(inst, inst_idx, 1, mask, ctx, dummy_lane);
  const bool b_splat = allow_splat && IsEffectiveSplattedScalar(inst, inst_idx, 2, mask, ctx, dummy_lane);
  const bool b_uniform_imm = [&]() {
    if (inst.operands[2].type != dxbc::OperandType::IMMEDIATE32) return false;
    const uint32_t ref_bits = inst.operands[2].imm32[inst.operands[2].SourceLane(first_lane)];
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) != 0 && inst.operands[2].imm32[inst.operands[2].SourceLane(c)] != ref_bits) {
        return false;
      }
    }
    return true;
  }();
  const bool collapse_a_only = a_splat && (!b_splat || (b_uniform_imm && inst.operands[1].type == dxbc::OperandType::TEMP));
  const auto a = collapse_a_only
                     ? ReadOperandLane(inst.operands[1], first_lane, type, inst_idx, 1, ctx)
                     : ReadOperand(inst.operands[1], mask, type, inst_idx, 1, ctx);
  const auto b = (b_splat && !a_splat)
                     ? ReadOperandLane(inst.operands[2], first_lane, type, inst_idx, 2, ctx)
                     : ReadOperand(inst.operands[2], mask, type, inst_idx, 2, ctx);
  const ExprPrec op_min = is_mul_div ? ExprPrec::UNARY
                          : is_add   ? ExprPrec::MUL_DIV
                                     : ExprPrec::ATOMIC;
  std::string b_code;
  if (mask_shift) {
    b_code = FormatShiftAmount(b, type, true);
  } else if (is_mul_div || is_add) {
    const bool b_is_neg = (b.code.size() > 1 && b.code[0] == '-') || (b.code.size() > 2 && b.code[0] == '(' && b.code[1] == '-');
    b_code = (is_add && b_is_neg) ? WrapParens(b)
                                  : WrapForPrec(b, op_min, ctx.mode);
  } else {
    b_code = WrapParens(b);
  }
  if (is_add) {
    if (ctx.mode == Mode::READABLE && type == ValueType::UINT32) {
      auto match_small_neg = [&](const dxbc::Operand& op, uint32_t& out_bits) -> bool {
        if (op.type != dxbc::OperandType::IMMEDIATE32 || op.modifier != dxbc::OperandModifier::NONE) {
          return false;
        }
        bool first = true;
        uint32_t ref = 0;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint32_t bits = op.imm32[op.SourceLane(c)];
          if (bits < 0xFFFF0001u) return false;
          if (first) {
            ref = bits;
            first = false;
          } else if (bits != ref) {
            return false;
          }
        }
        if (first) return false;
        out_bits = ref;
        return true;
      };
      uint32_t neg_bits = 0;
      if (match_small_neg(inst.operands[2], neg_bits)) {
        return WrapForPrec(a, ExprPrec::MUL_DIV, ctx.mode) + " - " + FormatUint32(0u - neg_bits);
      }
      if (match_small_neg(inst.operands[1], neg_bits)) {
        return WrapForPrec(b, ExprPrec::MUL_DIV, ctx.mode) + " - " + FormatUint32(0u - neg_bits);
      }
    }
    std::string inner;
    const auto is_neg_or_abs_neg = [](dxbc::OperandModifier m) {
      return m == dxbc::OperandModifier::NEG || m == dxbc::OperandModifier::ABS_NEG;
    };
    const auto a_mod = EffectiveOperandModifier(inst, inst_idx, 1, mask, ctx);
    const auto b_mod = EffectiveOperandModifier(inst, inst_idx, 2, mask, ctx);
    if (is_neg_or_abs_neg(b_mod) && UnwrapNegParen(b.code, inner)) {
      if (b_mod == dxbc::OperandModifier::NEG && b.prec >= ExprPrec::MUL_DIV) {
        inner = StripOuterBalancedParens(inner, ctx.mode);
      }
      return WrapForPrec(a, ExprPrec::MUL_DIV, ctx.mode) + " - " + inner;
    }
    if (ctx.mode == Mode::READABLE && is_neg_or_abs_neg(a_mod) && b_mod == dxbc::OperandModifier::NONE && UnwrapNegParen(a.code, inner)) {
      if (a_mod == dxbc::OperandModifier::NEG && a.prec >= ExprPrec::MUL_DIV) {
        inner = StripOuterBalancedParens(inner, ctx.mode);
      }
      return WrapForPrec(b, ExprPrec::MUL_DIV, ctx.mode) + " - " + inner;
    }
    if (ctx.mode == Mode::READABLE && b.is_immediate && b.code.size() > 1 && b.code[0] == '-' && b.code[1] != '(' && b.code != "-0.0" && b.code != "-2147483648" && b.code.find(',') == std::string::npos) {
      return WrapForPrec(a, ExprPrec::MUL_DIV, ctx.mode) + " - " + b.code.substr(1);
    }
    if (type == ValueType::FLOAT32) {
      std::string pos_vec;
      if (TryFormatNegatedFloatImmVec(inst.operands[2], mask, ctx, pos_vec)) {
        return WrapForPrec(a, ExprPrec::MUL_DIV, ctx.mode) + " - " + pos_vec;
      }
    }
  }
  std::string a_str = WrapForPrec(a, op_min, ctx.mode);
  if (is_mul_div && ctx.mode == Mode::READABLE) {
    a_str = StripTopLevelNegParens(a_str, ctx.mode);
    b_code = StripTopLevelNegParens(b_code, ctx.mode);
  }
  return a_str + " " + op_str + " " + b_code;
}

bool TryEmitAluCompoundBinary(const dxbc::Instruction& inst, uint32_t inst_idx,
                              const char* compound_op, const char* plain_op,
                              ValueType type, EmitContext& ctx,
                              bool mask_shift, bool commutative,
                              uint32_t dst_slot, uint32_t src_a_slot,
                              uint32_t src_b_slot) {
  if (ctx.mode != Mode::READABLE || inst.saturate) return false;
  const auto& dst = inst.operands[dst_slot];
  if (dst.type != dxbc::OperandType::TEMP) return false;
  const uint8_t mask = dst.write_mask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  if (count == 0) return false;
  const auto& pt = ctx.PhaseTypes();

  auto matches_self = [&](uint32_t src_slot, StorageBank& out_bank) -> bool {
    const auto& src = inst.operands[src_slot];
    if (src.type != dxbc::OperandType::TEMP || dst.Reg() != src.Reg() || src.modifier != dxbc::OperandModifier::NONE) {
      return false;
    }
    StorageBank first_bank = StorageBank::FLOAT32;
    bool first = true;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      if (src.SourceLane(c) != c) return false;
      const int32_t fd = pt.GetFusedDefInst(inst_idx, src_slot, c);
      if (fd >= 0) {
        const auto& fi = ctx.shader.phases[ctx.phase_idx].insts[fd];
        if (fi.opcode != dxbc::Opcode::MOV || fi.num_operands < 2 || fi.saturate || fi.operands[1].type != dxbc::OperandType::TEMP || fi.operands[1].Reg() != dst.Reg() || fi.operands[1].modifier != dxbc::OperandModifier::NONE || fi.operands[1].SourceLane(c) != c || pt.GetUseBank(static_cast<uint32_t>(fd), 1, c) != pt.GetDefBank(inst_idx, dst_slot, c)) {
          return false;
        }
      }
      const StorageBank db = pt.GetDefBank(inst_idx, dst_slot, c);
      const StorageBank ub = pt.GetUseBank(inst_idx, src_slot, c);
      if (db != ub) return false;
      if (first) {
        first_bank = db;
        first = false;
      } else if (db != first_bank) {
        return false;
      }
    }
    if (BankToValueType(first_bank) != type) return false;
    out_bank = first_bank;
    return true;
  };

  StorageBank first_bank = StorageBank::FLOAT32;
  uint32_t other_slot = src_b_slot;
  if (matches_self(src_a_slot, first_bank)) {
    other_slot = src_b_slot;
  } else if (commutative && matches_self(src_b_slot, first_bank)) {
    other_slot = src_a_slot;
  } else {
    return false;
  }

  const std::string lhs = (mask == 0xFu)
                              ? TempName(dst.Reg(), first_bank)
                              : (TempName(dst.Reg(), first_bank) + "." + MaskSuffix(mask));
  uint8_t dummy_lane = 0;
  const bool b_splat = (ctx.mode == Mode::READABLE && !mask_shift && count > 1 && IsEffectiveSplattedScalar(inst, inst_idx, other_slot, mask, ctx, dummy_lane));
  const auto b = b_splat
                     ? ReadOperandLane(inst.operands[other_slot], FirstMaskLane(mask), type, inst_idx, other_slot, ctx)
                     : ReadOperand(inst.operands[other_slot], mask, type, inst_idx, other_slot, ctx);
  std::string b_code;
  if (mask_shift) {
    b_code = FormatShiftAmount(b, type, false);
  } else {
    b_code = b.code;
  }
  if (plain_op[0] == '+' && plain_op[1] == '\0') {
    if (ctx.mode == Mode::READABLE && type == ValueType::UINT32 && inst.operands[other_slot].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[other_slot].modifier == dxbc::OperandModifier::NONE) {
      bool ok_neg = true;
      uint32_t ref_bits = inst.operands[other_slot].imm32[inst.operands[other_slot].SourceLane(FirstMaskLane(mask))];
      if (ref_bits >= 0xFFFF0001u) {
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) != 0 && inst.operands[other_slot].imm32[inst.operands[other_slot].SourceLane(c)] != ref_bits) {
            ok_neg = false;
            break;
          }
        }
        if (ok_neg) {
          ctx.Line(lhs + " -= " + FormatUint32(0u - ref_bits) + ";");
          return true;
        }
      }
    }
    std::string inner;
    const auto b_mod = EffectiveOperandModifier(inst, inst_idx, other_slot, mask, ctx);
    if ((b_mod == dxbc::OperandModifier::NEG || b_mod == dxbc::OperandModifier::ABS_NEG) && UnwrapNegParen(b.code, inner)) {
      if (b_mod == dxbc::OperandModifier::NEG && b.prec >= ExprPrec::MUL_DIV) {
        inner = StripOuterBalancedParens(inner, ctx.mode);
      }
      ctx.Line(lhs + " -= " + inner + ";");
      return true;
    }
    if (b.is_immediate && b.code.size() > 1 && b.code[0] == '-' && b.code[1] != '(' && b.code != "-0.0" && b.code != "-2147483648" && b.code.find(',') == std::string::npos) {
      ctx.Line(lhs + " -= " + b.code.substr(1) + ";");
      return true;
    }
    if (type == ValueType::FLOAT32) {
      std::string pos_vec;
      if (TryFormatNegatedFloatImmVec(inst.operands[other_slot], mask, ctx, pos_vec)) {
        ctx.Line(lhs + " -= " + pos_vec + ";");
        return true;
      }
    }
  }
  ctx.Line(lhs + " " + compound_op + " " + StripOuterBalancedParens(StripTopLevelNegParens(b_code, ctx.mode), ctx.mode) + ";");
  return true;
}

bool EmitAluCall1(const dxbc::Instruction& inst, uint32_t inst_idx,
                  const char* fn, ValueType src_type, ValueType dst_type,
                  EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.write_mask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, src_type, inst_idx, 1, ctx);
  TypedExpr res;
  res.type = dst_type;
  res.lanes = MaskLaneCount(mask);
  res.is_atomic = true;
  res.code = std::string(fn) + "(" + StripTopLevelNegParens(a.code, ctx.mode) + ")";
  WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
  return true;
}

std::string FormatMinMaxExpr(const char* fn, const TypedExpr& a,
                             const TypedExpr& b, ValueType type, Mode mode,
                             bool& out_is_atomic) {
  out_is_atomic = true;
  const std::string a_s = StripTopLevelNegParens(a.code, mode);
  const std::string b_s = StripTopLevelNegParens(b.code, mode);
  const std::string fn_s(fn);
  if (mode == Mode::READABLE) {
    if (a_s == b_s) {
      out_is_atomic = a.is_atomic;
      return a.code;
    }
    if (fn_s == "max" && type == ValueType::FLOAT32) {
      std::string inner;
      if ((UnwrapNegParen(b.code, inner) && StripOuterBalancedParens(inner, mode) == a_s) || (b_s.size() > 1 && b_s[0] == '-' && StripOuterBalancedParens(b_s.substr(1), mode) == a_s)) {
        return "abs(" + a_s + ")";
      }
      if ((UnwrapNegParen(a.code, inner) && StripOuterBalancedParens(inner, mode) == b_s) || (a_s.size() > 1 && a_s[0] == '-' && StripOuterBalancedParens(a_s.substr(1), mode) == b_s)) {
        return "abs(" + b_s + ")";
      }
    }
    auto contains_arg = [&](const std::string& call, const std::string& needle) -> bool {
      const std::string pfx = fn_s + "(";
      if (call.size() <= pfx.size() + 2 || !call.starts_with(pfx) || call.back() != ')') {
        return false;
      }
      const std::string body = call.substr(pfx.size(), call.size() - pfx.size() - 1);
      int depth = 0;
      size_t comma = std::string::npos;
      for (size_t i = 0; i < body.size(); ++i) {
        if (body[i] == '(')
          ++depth;
        else if (body[i] == ')')
          --depth;
        else if (body[i] == ',' && depth == 0) {
          comma = i;
          break;
        }
      }
      if (comma == std::string::npos) return false;
      const std::string l = body.substr(0, comma);
      size_t rs = comma + 1;
      while (rs < body.size() && body[rs] == ' ') ++rs;
      const std::string r = body.substr(rs);
      return l == needle || r == needle;
    };
    if (contains_arg(b_s, a_s)) return std::string(b_s);
    if (contains_arg(a_s, b_s)) return std::string(a_s);
  }
  return fn_s + "(" + a_s + ", " + b_s + ")";
}

bool EmitAluCall2(const dxbc::Instruction& inst, uint32_t inst_idx,
                  const char* fn, ValueType type, EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.write_mask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, type, inst_idx, 1, ctx);
  const auto b = ReadOperand(inst.operands[2], mask, type, inst_idx, 2, ctx);
  TypedExpr res;
  res.type = type;
  res.lanes = MaskLaneCount(mask);
  const std::string_view fn_sv(fn);
  if (fn_sv == "min" || fn_sv == "max") {
    res.code = FormatMinMaxExpr(fn, a, b, type, ctx.mode, res.is_atomic);
  } else {
    res.is_atomic = true;
    res.code = std::string(fn) + "(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")";
  }
  WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
  return true;
}

ValueType MinPrecToValueType(dxbc::MinPrecision mp, ValueType fallback) {
  switch (mp) {
    case dxbc::MinPrecision::FLOAT16:
    case dxbc::MinPrecision::FLOAT2_8:
      return ValueType::MIN16_FLOAT;
    case dxbc::MinPrecision::SINT16:
      return ValueType::MIN16_INT;
    case dxbc::MinPrecision::UINT16:
      return ValueType::MIN16_UINT;
    default:
      return fallback;
  }
}

namespace {

bool EmitMinCall(const dxbc::Instruction& inst, uint32_t inst_idx,
                 ValueType type, EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.write_mask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, type, inst_idx, 1, ctx);
  const auto b = ReadOperand(inst.operands[2], mask, type, inst_idx, 2, ctx);
  if (ctx.mode == Mode::READABLE && type == ValueType::FLOAT32) {
    auto try_saturate = [](const TypedExpr& one, const TypedExpr& mx,
                           std::string& out_inner) -> bool {
      if (!one.is_immediate || one.lanes != 1 || one.imm_bits[0] != 0x3F800000u) {
        return false;
      }
      if (mx.code.size() < 10 || !mx.code.starts_with("max(") || mx.code.back() != ')') {
        return false;
      }
      const std::string body = mx.code.substr(4, mx.code.size() - 5);
      int depth = 0;
      size_t comma = std::string::npos;
      for (size_t i = 0; i < body.size(); ++i) {
        if (body[i] == '(')
          ++depth;
        else if (body[i] == ')')
          --depth;
        else if (body[i] == ',' && depth == 0) {
          comma = i;
          break;
        }
      }
      if (comma == std::string::npos) return false;
      const std::string l = body.substr(0, comma);
      size_t rs = comma + 1;
      while (rs < body.size() && body[rs] == ' ') ++rs;
      const std::string r = body.substr(rs);
      if (r == "0.0") {
        out_inner = l;
        return true;
      }
      if (l == "0.0") {
        out_inner = r;
        return true;
      }
      return false;
    };
    std::string inner;
    if (try_saturate(b, a, inner) || try_saturate(a, b, inner)) {
      TypedExpr res{"saturate(" + StripTopLevelNegParens(inner, ctx.mode) + ")",
                    type,
                    MaskLaneCount(mask),
                    true,
                    false,
                    {}};
      WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      return true;
    }
  }
  bool is_atomic = true;
  TypedExpr res{FormatMinMaxExpr("min", a, b, type, ctx.mode, is_atomic),
                type,
                MaskLaneCount(mask),
                is_atomic,
                false,
                {}};
  WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
  return true;
}

bool EmitDot(const dxbc::Instruction& inst, uint32_t inst_idx, uint8_t dim,
             EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t read_mask = static_cast<uint8_t>((1u << dim) - 1u);
  const auto a =
      ReadOperand(inst.operands[1], read_mask, ValueType::FLOAT32, inst_idx, 1, ctx);
  const auto b =
      ReadOperand(inst.operands[2], read_mask, ValueType::FLOAT32, inst_idx, 2, ctx);
  TypedExpr res{"dot(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")",
                ValueType::FLOAT32,
                MaskLaneCount(dst.write_mask & 0xFu),
                true,
                false,
                {}};
  WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
  return true;
}

}  // namespace

bool EmitAluInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                 EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.write_mask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const ValueType f_type = MinPrecToValueType(dst.min_precision, ValueType::FLOAT32);

  switch (inst.opcode) {
    case Op::MOV: {
      if (ctx.mode == Mode::READABLE && !inst.saturate && inst.precise_mask == 0 && dst.type == dxbc::OperandType::TEMP && inst.operands[1].type == dxbc::OperandType::TEMP && dst.Reg() == inst.operands[1].Reg() && inst.operands[1].modifier == dxbc::OperandModifier::NONE && dst.min_precision == dxbc::MinPrecision::DEFAULT && inst.operands[1].min_precision == dxbc::MinPrecision::DEFAULT && count > 0) {
        const auto& pt = ctx.PhaseTypes();
        bool all_no_op = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (inst.operands[1].SourceLane(c) != c || pt.GetFusedDefInst(inst_idx, 1, c) >= 0 || pt.GetDefBank(inst_idx, 0, c) != pt.GetUseBank(inst_idx, 1, c)) {
            all_no_op = false;
            break;
          }
        }
        if (all_no_op) return true;
      }
      if (dst.min_precision != dxbc::MinPrecision::DEFAULT || inst.operands[1].min_precision != dxbc::MinPrecision::DEFAULT) {
        const ValueType src_t =
            MinPrecToValueType(inst.operands[1].min_precision,
                               dst.min_precision == dxbc::MinPrecision::SINT16
                                   ? ValueType::SINT32
                               : dst.min_precision == dxbc::MinPrecision::UINT16
                                   ? ValueType::UINT32
                                   : ValueType::FLOAT32);
        const ValueType dst_t = MinPrecToValueType(dst.min_precision, src_t);
        auto src = ReadOperand(inst.operands[1], mask, src_t, inst_idx, 1, ctx);
        if (dst.min_precision == dxbc::MinPrecision::DEFAULT) {
          const ValueType wide_t =
              src_t == ValueType::MIN16_INT    ? ValueType::SINT32
              : src_t == ValueType::MIN16_UINT ? ValueType::UINT32
                                               : ValueType::FLOAT32;
          src = Coerce(src, wide_t, ctx);
        } else {
          src = Coerce(src, dst_t, ctx);
        }
        WriteOperand(dst, src, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
        return true;
      }
      ValueType read_type = ValueType::UNKNOWN;
      bool mixed_temp_banks = false;
      if (dst.type == dxbc::OperandType::TEMP && count > 0) {
        const auto& pt = ctx.PhaseTypes();
        StorageBank first_bank = StorageBank::FLOAT32;
        bool same = true;
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const StorageBank b = pt.GetDefBank(inst_idx, 0, c);
          if (first) {
            first_bank = b;
            first = false;
          } else if (b != first_bank)
            same = false;
        }
        if (same) {
          read_type = BankToValueType(first_bank);
        } else {
          mixed_temp_banks = true;
          if (!inst.saturate && inst.operands[1].modifier == dxbc::OperandModifier::NONE) {
            read_type = ValueType::UINT32;
          }
        }
      } else if (dst.type == dxbc::OperandType::OUTPUT) {
        if (ctx.use_raw_reg_arrays && !inst.saturate && inst.operands[1].modifier == dxbc::OperandModifier::NONE) {
          const uint32_t reg =
              (dst.index_dims > 0 && dst.indices[0].rep == dxbc::IndexRep::IMM32)
                  ? static_cast<uint32_t>(dst.indices[0].imm)
                  : 0u;
          const auto& tbl =
              ctx.in_hull_patch_func ? ctx.patch_reg_types : ctx.output_reg_types;
          read_type = reg < tbl.size() ? tbl[reg] : ValueType::FLOAT32;
        } else {
          bool first_out = true;
          bool mixed_out_types = false;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
              if (first_out) {
                read_type = f->type;
                first_out = false;
              } else if (f->type != read_type) {
                mixed_out_types = true;
              }
            }
          }
          if (mixed_out_types && !inst.saturate && inst.operands[1].modifier == dxbc::OperandModifier::NONE) {
            read_type = ValueType::UINT32;
          }
        }
      } else if (dst.type == dxbc::OperandType::OUTPUT_DEPTH || dst.type == dxbc::OperandType::OUTPUT_DEPTH_GREATER_EQUAL || dst.type == dxbc::OperandType::OUTPUT_DEPTH_LESS_EQUAL) {
        read_type = ValueType::FLOAT32;
      } else if (dst.type == dxbc::OperandType::OUTPUT_COVERAGE_MASK || dst.type == dxbc::OperandType::OUTPUT_STENCIL_REF) {
        read_type = ValueType::UINT32;
      } else if (dst.type == dxbc::OperandType::INDEXABLE_TEMP) {
        if (const auto* xt = ctx.layout.FindIndexableTemp(dst.Reg(), ctx.phase_idx)) {
          read_type = xt->storage_type;
        }
      }
      if (read_type == ValueType::UNKNOWN) read_type = ValueType::FLOAT32;
      if (inst.operands[1].modifier == dxbc::OperandModifier::ABS || inst.operands[1].modifier == dxbc::OperandModifier::ABS_NEG) {
        read_type = ValueType::FLOAT32;
      }
      if (mixed_temp_banks && !inst.saturate && inst.operands[1].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[1].modifier == dxbc::OperandModifier::NONE) {
        const auto& pt = ctx.PhaseTypes();
        const auto& src_op = inst.operands[1];
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const StorageBank b = pt.GetDefBank(inst_idx, 0, c);
          const ValueType lane_t = BankToValueType(b);
          const uint32_t lane_bits = src_op.imm32[src_op.SourceLane(c)];
          const std::string lit = FormatImmediateVec(&lane_bits, 1, lane_t, ctx);
          ctx.Line(TempName(dst.Reg(), b) + "." + LaneChar(c) + " = " + StripTopLevelNegParens(lit, ctx.mode) + ";");
        }
        return true;
      }
      const auto src = ReadOperand(inst.operands[1], mask, read_type, inst_idx, 1, ctx);
      WriteOperand(dst, src, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      return true;
    }

    case Op::MOV_C: {
      const auto& pt = ctx.PhaseTypes();
      ValueType data_type = MinPrecToValueType(dst.min_precision, ValueType::FLOAT32);
      const bool a_is_float_mod =
          inst.operands[2].modifier == dxbc::OperandModifier::ABS || inst.operands[2].modifier == dxbc::OperandModifier::ABS_NEG;
      const bool b_is_float_mod =
          inst.operands[3].modifier == dxbc::OperandModifier::ABS || inst.operands[3].modifier == dxbc::OperandModifier::ABS_NEG;
      if (dst.min_precision == dxbc::MinPrecision::DEFAULT && count > 0) {
        bool first = true;
        bool mixed_dst_types = false;
        if (dst.type == dxbc::OperandType::TEMP) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const ValueType lt = BankToValueType(pt.GetDefBank(inst_idx, 0, c));
            if (first) {
              data_type = lt;
              first = false;
            } else if (lt != data_type)
              mixed_dst_types = true;
          }
        } else if (dst.type == dxbc::OperandType::OUTPUT) {
          if (ctx.use_raw_reg_arrays && !inst.saturate && inst.operands[2].modifier == dxbc::OperandModifier::NONE && inst.operands[3].modifier == dxbc::OperandModifier::NONE) {
            const uint32_t reg =
                (dst.index_dims > 0 && dst.indices[0].rep == dxbc::IndexRep::IMM32)
                    ? static_cast<uint32_t>(dst.indices[0].imm)
                    : 0u;
            const auto& tbl =
                ctx.in_hull_patch_func ? ctx.patch_reg_types : ctx.output_reg_types;
            data_type = reg < tbl.size() ? tbl[reg] : ValueType::FLOAT32;
          } else {
            for (uint8_t c = 0; c < 4; ++c) {
              if ((mask & (1u << c)) == 0) continue;
              if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
                if (first) {
                  data_type = f->type;
                  first = false;
                } else if (f->type != data_type)
                  mixed_dst_types = true;
              }
            }
          }
        }
        if (mixed_dst_types && !inst.saturate && !a_is_float_mod && !b_is_float_mod && inst.operands[2].modifier == dxbc::OperandModifier::NONE && inst.operands[3].modifier == dxbc::OperandModifier::NONE) {
          data_type = ValueType::UINT32;
        }
      }
      const ValueType a_read_t = a_is_float_mod ? ValueType::FLOAT32 : data_type;
      const ValueType b_read_t = b_is_float_mod ? ValueType::FLOAT32 : data_type;
      const bool coerce_to_f = (a_is_float_mod || b_is_float_mod);
      const ValueType arm_type = coerce_to_f ? ValueType::FLOAT32 : data_type;
      if (ctx.mode == Mode::READABLE && inst.operands[1].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[1].modifier == dxbc::OperandModifier::NONE && count > 0) {
        bool all_true = true;
        bool all_false = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint32_t bits = inst.operands[1].imm32[inst.operands[1].SourceLane(c)];
          if (bits == 0u)
            all_true = false;
          else
            all_false = false;
        }
        if (all_true || all_false) {
          const uint32_t chosen_slot = all_true ? 2u : 3u;
          const ValueType chosen_read_t = all_true ? a_read_t : b_read_t;
          if (!IsNoOpSelfCopy(inst, inst_idx, chosen_slot, pt)) {
            const auto chosen = Coerce(ReadOperand(inst.operands[chosen_slot], mask, chosen_read_t, inst_idx, chosen_slot, ctx),
                                       arm_type, ctx);
            WriteOperand(dst, chosen, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
          }
          return true;
        }
      }
      const auto cond = ReadOperand(inst.operands[1], mask, ValueType::BOOL,
                                    inst_idx, 1, ctx,
                                    inst.operands[1].sel_mode == dxbc::OperandSelectionMode::SELECT1);
      const auto a = Coerce(ReadOperand(inst.operands[2], mask, a_read_t, inst_idx, 2, ctx),
                            arm_type, ctx);
      const auto b = Coerce(ReadOperand(inst.operands[3], mask, b_read_t, inst_idx, 3, ctx),
                            arm_type, ctx);
      auto wrap_arm = [&](const TypedExpr& e) -> std::string {
        if (ctx.mode == Mode::READABLE) {
          std::string s = WrapForPrec(e, ExprPrec::UNARY, ctx.mode);
          if (s.find('?') == std::string::npos) {
            s = StripTopLevelNegParens(s, ctx.mode);
          }
          return s;
        }
        return WrapParens(e);
      };
      TypedExpr res{WrapParens(cond) + " ? " + wrap_arm(a) + " : " + wrap_arm(b),
                    arm_type,
                    count,
                    false,
                    false,
                    {}};
      WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      return true;
    }

    case Op::SWAP_C: {
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const auto cond = ReadOperand(inst.operands[2], mask, ValueType::BOOL,
                                    inst_idx, 2, ctx);
      const auto a = ReadOperand(inst.operands[3], mask, ValueType::UINT32, inst_idx, 3, ctx);
      const auto b = ReadOperand(inst.operands[4], mask, ValueType::UINT32, inst_idx, 4, ctx);
      const std::string vt = VectorTypeName(ValueType::UINT32, count);
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(vt + " _sa = " + StripTopLevelNegParens(a.code, ctx.mode) + ";");
      ctx.Line(vt + " _sb = " + StripTopLevelNegParens(b.code, ctx.mode) + ";");
      ctx.Line(VectorTypeName(ValueType::BOOL, count) + " _sc = " + StripOuterBalancedParens(cond.code, ctx.mode) + ";");
      if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"_sc ? _sb : _sa", ValueType::UINT32, count, false, false, {}}, inst_idx, 0, false, inst.precise_mask, ctx);
      }
      if (d1.type != dxbc::OperandType::Null) {
        WriteOperand(d1, {"_sc ? _sa : _sb", ValueType::UINT32, count, false, false, {}}, inst_idx, 1, false, inst.precise_mask, ctx);
      }
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::ADD:
      if (ctx.mode == Mode::READABLE && f_type == ValueType::FLOAT32 && inst.precise_mask == 0) {
        const uint32_t other =
            IsUniformImmBits(inst.operands[2], mask, 0x80000000u)   ? 1u
            : IsUniformImmBits(inst.operands[1], mask, 0x80000000u) ? 2u
                                                                    : 0u;
        if (other != 0u) {
          const auto x = ReadOperand(inst.operands[other], mask, f_type, inst_idx, other, ctx);
          if (x.code.find("asfloat") == std::string::npos) {
            if (!inst.saturate && IsNoOpSelfCopy(inst, inst_idx, other, ctx.PhaseTypes())) {
              return true;
            }
            WriteOperand(dst, x, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
            return true;
          }
        }
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "+=", "+", f_type, ctx, false, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "+", f_type, ctx), f_type, count, false, false, {}}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      }
      return true;
    case Op::MUL:
      if (ctx.mode == Mode::READABLE && f_type == ValueType::FLOAT32 && inst.precise_mask == 0) {
        const uint32_t other =
            IsUniformImmBits(inst.operands[2], mask, 0x3F800000u)   ? 1u
            : IsUniformImmBits(inst.operands[1], mask, 0x3F800000u) ? 2u
                                                                    : 0u;
        if (other != 0u) {
          const auto x = ReadOperand(inst.operands[other], mask, f_type, inst_idx, other, ctx);
          if (x.code.find("asfloat") == std::string::npos) {
            if (!inst.saturate && IsNoOpSelfCopy(inst, inst_idx, other, ctx.PhaseTypes())) {
              return true;
            }
            WriteOperand(dst, x, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
            return true;
          }
        }
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "*=", "*", f_type, ctx, false, true)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "*", f_type, ctx), f_type, count, false, false, {}}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      }
      return true;
    case Op::DIV:
      if (ctx.mode == Mode::READABLE && f_type == ValueType::FLOAT32 && inst.precise_mask == 0 && IsUniformImmBits(inst.operands[2], mask, 0x3F800000u)) {
        const auto x = ReadOperand(inst.operands[1], mask, f_type, inst_idx, 1, ctx);
        if (x.code.find("asfloat") == std::string::npos) {
          if (!inst.saturate && IsNoOpSelfCopy(inst, inst_idx, 1, ctx.PhaseTypes())) {
            return true;
          }
          WriteOperand(dst, x, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
          return true;
        }
      }
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "/=", "/", f_type, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "/", f_type, ctx), f_type, count, false, false, {}}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      }
      return true;
    case Op::MAD: {
      if (ctx.mode == Mode::READABLE && f_type == ValueType::FLOAT32 && inst.precise_mask == 0 && !ctx.PhaseTypes().MadNeedsPrecise(inst_idx)) {
        const uint32_t other_mul =
            IsUniformImmBits(inst.operands[2], mask, 0x3F800000u)   ? 1u
            : IsUniformImmBits(inst.operands[1], mask, 0x3F800000u) ? 2u
                                                                    : 0u;
        if (other_mul != 0u) {
          const auto check_a = ReadOperand(inst.operands[other_mul], mask, f_type, inst_idx, other_mul, ctx);
          if (check_a.code.find("asfloat") == std::string::npos) {
            if (TryEmitAluCompoundBinary(inst, inst_idx, "+=", "+", f_type, ctx, false, true, 0, other_mul, 3)) {
              return true;
            }
            const uint8_t fl = FirstMaskLane(mask);
            uint8_t dl = 0;
            const bool a_sp = count > 1 && IsEffectiveSplattedScalar(inst, inst_idx, other_mul, mask, ctx, dl);
            const bool c_sp = count > 1 && IsEffectiveSplattedScalar(inst, inst_idx, 3, mask, ctx, dl);
            const auto a_e = (a_sp && !c_sp) ? ReadOperandLane(inst.operands[other_mul], fl, f_type, inst_idx, other_mul, ctx) : check_a;
            const auto c_e = (c_sp && !a_sp) ? ReadOperandLane(inst.operands[3], fl, f_type, inst_idx, 3, ctx) : ReadOperand(inst.operands[3], mask, f_type, inst_idx, 3, ctx);
            const bool c_neg = (c_e.code.size() > 1 && c_e.code[0] == '-') || (c_e.code.size() > 2 && c_e.code[0] == '(' && c_e.code[1] == '-');
            std::string add_code;
            if (c_e.is_immediate && c_e.code.size() > 1 && c_e.code[0] == '-' && c_e.code[1] != '(' && c_e.code != "-0.0" && c_e.code.find(',') == std::string::npos) {
              add_code = WrapForPrec(a_e, ExprPrec::MUL_DIV, ctx.mode) + " - " + c_e.code.substr(1);
            } else {
              add_code = WrapForPrec(a_e, ExprPrec::MUL_DIV, ctx.mode) + " + " + (c_neg ? WrapParens(c_e) : WrapForPrec(c_e, ExprPrec::MUL_DIV, ctx.mode));
            }
            WriteOperand(dst, {add_code, f_type, count, false, false, {}, ExprPrec::ADD_SUB}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
            return true;
          }
        }
      }
      const uint8_t first_lane = FirstMaskLane(mask);
      uint8_t dummy_lane = 0;
      const bool a_splat = ctx.mode == Mode::READABLE && count > 1 && IsEffectiveSplattedScalar(inst, inst_idx, 1, mask, ctx, dummy_lane);
      const bool b_splat = ctx.mode == Mode::READABLE && count > 1 && IsEffectiveSplattedScalar(inst, inst_idx, 2, mask, ctx, dummy_lane);
      const bool c_splat = ctx.mode == Mode::READABLE && count > 1 && IsEffectiveSplattedScalar(inst, inst_idx, 3, mask, ctx, dummy_lane);
      const bool keep_vec = !(a_splat && b_splat && c_splat);
      const auto a = (keep_vec && a_splat)
                         ? ReadOperandLane(inst.operands[1], first_lane, f_type, inst_idx, 1, ctx)
                         : ReadOperand(inst.operands[1], mask, f_type, inst_idx, 1, ctx);
      const auto b = (keep_vec && b_splat)
                         ? ReadOperandLane(inst.operands[2], first_lane, f_type, inst_idx, 2, ctx)
                         : ReadOperand(inst.operands[2], mask, f_type, inst_idx, 2, ctx);
      const auto c = (keep_vec && c_splat)
                         ? ReadOperandLane(inst.operands[3], first_lane, f_type, inst_idx, 3, ctx)
                         : ReadOperand(inst.operands[3], mask, f_type, inst_idx, 3, ctx);
      const std::string call =
          "mad(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ", " + StripTopLevelNegParens(c.code, ctx.mode) + ")";
      if (f_type == ValueType::FLOAT32 && dst.type != dxbc::OperandType::Null && ctx.PhaseTypes().MadNeedsPrecise(inst_idx)) {
        bool dst_is_precise_float_temp =
            (dst.type == dxbc::OperandType::TEMP && mask != 0 && ctx.PhaseTypes().IsTempBankPrecise(dst.Reg(), StorageBank::FLOAT32));
        if (dst_is_precise_float_temp) {
          for (uint8_t lane = 0; lane < 4; ++lane) {
            if ((mask & (1u << lane)) != 0 && ctx.PhaseTypes().GetDefBank(inst_idx, 0, lane) != StorageBank::FLOAT32) {
              dst_is_precise_float_temp = false;
              break;
            }
          }
        }
        if (dst_is_precise_float_temp) {
          WriteOperand(dst, {call, f_type, count, true, false, {}},
                       inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
        } else {
          const std::string vt = VectorTypeName(f_type, count);
          const std::string tmp = "_m" + std::to_string(ctx.precise_mad_counter++);
          ctx.Line("precise " + vt + " " + tmp + " = " + call + ";");
          WriteOperand(dst, {tmp, f_type, count, true, false, {}},
                       inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
        }
      } else {
        WriteOperand(dst, {call, f_type, count, true, false, {}},
                     inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      }
      return true;
    }
    case Op::DP2:      return EmitDot(inst, inst_idx, 2, ctx);
    case Op::DP3:      return EmitDot(inst, inst_idx, 3, ctx);
    case Op::DP4:      return EmitDot(inst, inst_idx, 4, ctx);
    case Op::MIN:      return EmitMinCall(inst, inst_idx, f_type, ctx);
    case Op::MAX:      return EmitAluCall2(inst, inst_idx, "max", f_type, ctx);
    case Op::RCP:      return EmitAluCall1(inst, inst_idx, "rcp", f_type, f_type, ctx);
    case Op::RSQ:      return EmitAluCall1(inst, inst_idx, "rsqrt", f_type, f_type, ctx);
    case Op::SQRT:     return EmitAluCall1(inst, inst_idx, "sqrt", f_type, f_type, ctx);
    case Op::EXP:      return EmitAluCall1(inst, inst_idx, "exp2", f_type, f_type, ctx);
    case Op::LOG:      return EmitAluCall1(inst, inst_idx, "log2", f_type, f_type, ctx);
    case Op::FRC:      return EmitAluCall1(inst, inst_idx, "frac", f_type, f_type, ctx);
    case Op::ROUND_NE: return EmitAluCall1(inst, inst_idx, "round", f_type, f_type, ctx);
    case Op::ROUND_NI: return EmitAluCall1(inst, inst_idx, "floor", f_type, f_type, ctx);
    case Op::ROUND_PI: return EmitAluCall1(inst, inst_idx, "ceil", f_type, f_type, ctx);
    case Op::ROUND_Z:  return EmitAluCall1(inst, inst_idx, "trunc", f_type, f_type, ctx);
    case Op::DERIV_RTX:
      return EmitAluCall1(inst, inst_idx, ctx.shader.major < 5 ? "ddx" : "ddx_coarse", f_type, f_type, ctx);
    case Op::DERIV_RTX_COARSE:
      return EmitAluCall1(inst, inst_idx, "ddx_coarse", f_type, f_type, ctx);
    case Op::DERIV_RTX_FINE:
      return EmitAluCall1(inst, inst_idx, "ddx_fine", f_type, f_type, ctx);
    case Op::DERIV_RTY:
      return EmitAluCall1(inst, inst_idx, ctx.shader.major < 5 ? "ddy" : "ddy_coarse", f_type, f_type, ctx);
    case Op::DERIV_RTY_COARSE:
      return EmitAluCall1(inst, inst_idx, "ddy_coarse", f_type, f_type, ctx);
    case Op::DERIV_RTY_FINE:
      return EmitAluCall1(inst, inst_idx, "ddy_fine", f_type, f_type, ctx);

    case Op::SIN_COS: {
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const bool has_s = (d0.type != dxbc::OperandType::Null);
      const bool has_c = (d1.type != dxbc::OperandType::Null);
      if (has_s && has_c) {
        const uint8_t m0 = d0.write_mask & 0xFu;
        const uint8_t m1 = d1.write_mask & 0xFu;
        if (m0 == m1) {
          const uint8_t cnt = MaskLaneCount(m0);
          const auto x = ReadOperand(inst.operands[2], m0, ValueType::FLOAT32, inst_idx, 2, ctx);
          const std::string x_code = StripTopLevelNegParens(x.code, ctx.mode);
          const std::string vt = VectorTypeName(ValueType::FLOAT32, cnt);
          ctx.Line("{");
          ctx.indent++;
          ctx.Line(vt + " _sc_s, _sc_c;");
          ctx.Line("sincos(" + x_code + ", _sc_s, _sc_c);");
          WriteOperand(d0, {"_sc_s", ValueType::FLOAT32, cnt, true, false, {}}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
          WriteOperand(d1, {"_sc_c", ValueType::FLOAT32, cnt, true, false, {}}, inst_idx, 1, inst.saturate, inst.precise_mask, ctx);
          ctx.indent--;
          ctx.Line("}");
        } else {
          const uint8_t cnt0 = MaskLaneCount(m0);
          const uint8_t cnt1 = MaskLaneCount(m1);
          const auto x0 = ReadOperand(inst.operands[2], m0, ValueType::FLOAT32, inst_idx, 2, ctx);
          const auto x1 = ReadOperand(inst.operands[2], m1, ValueType::FLOAT32, inst_idx, 2, ctx);
          const std::string vt0 = VectorTypeName(ValueType::FLOAT32, cnt0);
          const std::string vt1 = VectorTypeName(ValueType::FLOAT32, cnt1);
          ctx.Line("{");
          ctx.indent++;
          ctx.Line(vt0 + " _sc_s = sin(" + StripTopLevelNegParens(x0.code, ctx.mode) + ");");
          ctx.Line(vt1 + " _sc_c = cos(" + StripTopLevelNegParens(x1.code, ctx.mode) + ");");
          WriteOperand(d0, {"_sc_s", ValueType::FLOAT32, cnt0, true, false, {}}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
          WriteOperand(d1, {"_sc_c", ValueType::FLOAT32, cnt1, true, false, {}}, inst_idx, 1, inst.saturate, inst.precise_mask, ctx);
          ctx.indent--;
          ctx.Line("}");
        }
      } else if (has_s) {
        const uint8_t m0 = d0.write_mask & 0xFu;
        const uint8_t cnt = MaskLaneCount(m0);
        const auto x = ReadOperand(inst.operands[2], m0, ValueType::FLOAT32, inst_idx, 2, ctx);
        WriteOperand(d0, {"sin(" + StripTopLevelNegParens(x.code, ctx.mode) + ")", ValueType::FLOAT32, cnt, true, false, {}}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      } else if (has_c) {
        const uint8_t m1 = d1.write_mask & 0xFu;
        const uint8_t cnt = MaskLaneCount(m1);
        const auto x = ReadOperand(inst.operands[2], m1, ValueType::FLOAT32, inst_idx, 2, ctx);
        WriteOperand(d1, {"cos(" + StripTopLevelNegParens(x.code, ctx.mode) + ")", ValueType::FLOAT32, cnt, true, false, {}}, inst_idx, 1, inst.saturate, inst.precise_mask, ctx);
      }
      return true;
    }

    case Op::F16TO_F32:
      return EmitAluCall1(inst, inst_idx, "f16tof32", ValueType::UINT32, ValueType::FLOAT32, ctx);
    case Op::F32TO_F16:
      return EmitAluCall1(inst, inst_idx, "f32tof16", ValueType::FLOAT32, ValueType::UINT32, ctx);
    case Op::ITO_F: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::SINT32, inst_idx, 1, ctx);
      WriteOperand(dst, {"(float" + (count > 1 ? std::to_string(count) : "") + ")" + WrapForPrec(a, ExprPrec::UNARY, ctx.mode), ValueType::FLOAT32, count, false, false, {}, ExprPrec::UNARY}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      return true;
    }
    case Op::UTO_F: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::UINT32, inst_idx, 1, ctx);
      WriteOperand(dst, {"(float" + (count > 1 ? std::to_string(count) : "") + ")" + WrapForPrec(a, ExprPrec::UNARY, ctx.mode), ValueType::FLOAT32, count, false, false, {}, ExprPrec::UNARY}, inst_idx, 0, inst.saturate, inst.precise_mask, ctx);
      return true;
    }
    case Op::FTO_I: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::FLOAT32, inst_idx, 1, ctx);
      WriteOperand(dst, {"(int" + (count > 1 ? std::to_string(count) : "") + ")" + WrapForPrec(a, ExprPrec::UNARY, ctx.mode), ValueType::SINT32, count, false, false, {}, ExprPrec::UNARY}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }
    case Op::FTO_U: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::FLOAT32, inst_idx, 1, ctx);
      WriteOperand(dst, {"(uint" + (count > 1 ? std::to_string(count) : "") + ")" + WrapForPrec(a, ExprPrec::UNARY, ctx.mode), ValueType::UINT32, count, false, false, {}, ExprPrec::UNARY}, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }

    case Op::EQ:
    case Op::NE:
    case Op::GE:
    case Op::LT:
    case Op::I_EQ:
    case Op::I_NE:
    case Op::I_GE:
    case Op::I_LT:
    case Op::U_GE:
    case Op::U_LT: {
      const char* op_str = "==";
      ValueType cmp_type = ValueType::FLOAT32;
      CompareOpInfo(inst.opcode, op_str, cmp_type);
      const auto cmp_mp = inst.operands[1].min_precision != dxbc::MinPrecision::DEFAULT
                              ? inst.operands[1].min_precision
                              : inst.operands[2].min_precision;
      cmp_type = MinPrecToValueType(cmp_mp, cmp_type);
      if (ShouldUseUnsignedIntCompare(inst, inst_idx, 1, 2, mask, ctx)) {
        cmp_type = ValueType::UINT32;
      }
      const auto a = ReadOperand(inst.operands[1], mask, cmp_type, inst_idx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, cmp_type, inst_idx, 2, ctx);
      TypedExpr res{FormatComparisonPair(inst.operands[1], inst.operands[2], a, b, op_str, cmp_type, mask, ctx),
                    ValueType::BOOL,
                    count,
                    false,
                    false,
                    {},
                    ExprPrec::COMPARE};
      WriteOperand(dst, res, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }

    case Op::CHECK_ACCESS_FULLY_MAPPED: {
      const auto st =
          ReadOperandLane(inst.operands[1], 0, ValueType::UINT32, inst_idx, 1, ctx);
      TypedExpr res{"CheckAccessFullyMapped(" + st.code + ")",
                    ValueType::BOOL,
                    count,
                    true,
                    false,
                    {}};
      WriteOperand(dst, res, inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }

    default:
      return EmitIntAluInst(inst, inst_idx, ctx);
  }
}

}  // namespace dxbc2hlsl::emit
