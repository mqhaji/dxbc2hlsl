// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

std::string EmitAluBinaryOp(const dxbc::Instruction& inst, uint32_t inst_idx,
                            const char* op_str, ValueType type, EmitContext& ctx,
                            bool mask_shift) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.type == dxbc::OperandType::Temp || dst.type == dxbc::OperandType::Output || dst.type == dxbc::OperandType::IndexableTemp
                           ? (dst.writeMask & 0xFu)
                           : 1u;
  const bool is_mul_div = (op_str[0] == '*' || op_str[0] == '/') && op_str[1] == '\0';
  const bool is_add = op_str[0] == '+' && op_str[1] == '\0';
  const uint8_t first_lane = FirstMaskLane(mask);
  uint8_t dummy_lane = 0;
  const bool allow_splat = (ctx.mode == Mode::Readable && !mask_shift && (is_mul_div || is_add) && MaskLaneCount(mask) > 1);
  const bool a_splat = allow_splat && IsSplattedScalarOperand(inst.operands[1], mask, dummy_lane);
  const bool b_splat = allow_splat && IsSplattedScalarOperand(inst.operands[2], mask, dummy_lane);
  const auto a = (a_splat && !b_splat)
                     ? ReadOperandLane(inst.operands[1], first_lane, type, inst_idx, 1, ctx)
                     : ReadOperand(inst.operands[1], mask, type, inst_idx, 1, ctx);
  const auto b = (b_splat && !a_splat)
                     ? ReadOperandLane(inst.operands[2], first_lane, type, inst_idx, 2, ctx)
                     : ReadOperand(inst.operands[2], mask, type, inst_idx, 2, ctx);
  const ExprPrec op_min = is_mul_div ? ExprPrec::Unary
                          : is_add   ? ExprPrec::MulDiv
                                     : ExprPrec::Atomic;
  std::string b_code;
  if (mask_shift) {
    bool all_same_imm = b.isImmediate;
    for (uint8_t k = 1; k < b.lanes && all_same_imm; ++k) {
      if (b.immBits[k] != b.immBits[0]) all_same_imm = false;
    }
    if (all_same_imm) {
      b_code = std::to_string(b.immBits[0] & 31u) + "u";
    } else if (type == ValueType::Sint32) {
      b_code = "((uint)" + WrapParens(b) + " & 31u)";
    } else {
      b_code = "(" + WrapParens(b) + " & 31u)";
    }
  } else if (is_mul_div || is_add) {
    const bool b_is_neg = (b.code.size() > 1 && b.code[0] == '-') || (b.code.size() > 2 && b.code[0] == '(' && b.code[1] == '-');
    b_code = (is_add && b_is_neg) ? WrapParens(b)
                                  : WrapForPrec(b, op_min, ctx.mode);
  } else {
    b_code = WrapParens(b);
  }
  if (is_add) {
    auto unwrap_neg_paren = [](const std::string& s, std::string& out) -> bool {
      if (s.size() <= 3 || s[0] != '(' || s[1] != '-' || s.back() != ')') {
        return false;
      }
      int depth = 0;
      for (size_t i = 0; i + 1 < s.size(); ++i) {
        if (s[i] == '(')
          ++depth;
        else if (s[i] == ')')
          --depth;
        if (depth == 0) return false;
      }
      out = s.substr(2, s.size() - 3);
      return true;
    };
    std::string inner;
    const auto is_neg_or_abs_neg = [](dxbc::OperandModifier m) {
      return m == dxbc::OperandModifier::Neg || m == dxbc::OperandModifier::AbsNeg;
    };
    if (is_neg_or_abs_neg(inst.operands[2].modifier) && unwrap_neg_paren(b.code, inner)) {
      if (inst.operands[2].modifier == dxbc::OperandModifier::Neg && b.prec >= ExprPrec::MulDiv) {
        inner = StripOuterBalancedParens(inner, ctx.mode);
      }
      return WrapForPrec(a, ExprPrec::MulDiv, ctx.mode) + " - " + inner;
    }
    if (ctx.mode == Mode::Readable && is_neg_or_abs_neg(inst.operands[1].modifier) && inst.operands[2].modifier == dxbc::OperandModifier::None && unwrap_neg_paren(a.code, inner)) {
      if (inst.operands[1].modifier == dxbc::OperandModifier::Neg && a.prec >= ExprPrec::MulDiv) {
        inner = StripOuterBalancedParens(inner, ctx.mode);
      }
      return WrapForPrec(b, ExprPrec::MulDiv, ctx.mode) + " - " + inner;
    }
    if (ctx.mode == Mode::Readable && b.isImmediate && b.code.size() > 1 && b.code[0] == '-' && b.code[1] != '(' && b.code != "-0.0" && b.code != "-2147483648" && b.code.find(',') == std::string::npos) {
      return WrapForPrec(a, ExprPrec::MulDiv, ctx.mode) + " - " + b.code.substr(1);
    }
  }
  return WrapForPrec(a, op_min, ctx.mode) + " " + op_str + " " + b_code;
}

bool TryEmitAluCompoundBinary(const dxbc::Instruction& inst, uint32_t inst_idx,
                              const char* compound_op, const char* plain_op,
                              ValueType type, EmitContext& ctx,
                              bool mask_shift) {
  if (ctx.mode != Mode::Readable || inst.saturate) return false;
  const auto& dst = inst.operands[0];
  const auto& src_a = inst.operands[1];
  if (dst.type != dxbc::OperandType::Temp || src_a.type != dxbc::OperandType::Temp || dst.Reg() != src_a.Reg() || src_a.modifier != dxbc::OperandModifier::None) {
    return false;
  }
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  if (count == 0) return false;
  const auto& pt = ctx.PhaseTypes();
  StorageBank first_bank = StorageBank::Float32;
  bool first = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    if (src_a.SourceLane(c) != c) return false;
    if (pt.GetFusedDefInst(inst_idx, 1, c) >= 0) return false;
    const StorageBank db = pt.GetDefBank(inst_idx, 0, c);
    const StorageBank ub = pt.GetUseBank(inst_idx, 1, c);
    if (db != ub) return false;
    if (first) {
      first_bank = db;
      first = false;
    } else if (db != first_bank) {
      return false;
    }
  }
  if (BankToValueType(first_bank) != type) return false;

  const std::string lhs = (mask == 0xFu)
                              ? TempName(dst.Reg(), first_bank)
                              : (TempName(dst.Reg(), first_bank) + "." + MaskSuffix(mask));
  uint8_t dummy_lane = 0;
  const bool b_splat = (ctx.mode == Mode::Readable && !mask_shift && count > 1 && IsSplattedScalarOperand(inst.operands[2], mask, dummy_lane));
  const auto b = b_splat
                     ? ReadOperandLane(inst.operands[2], FirstMaskLane(mask), type, inst_idx, 2, ctx)
                     : ReadOperand(inst.operands[2], mask, type, inst_idx, 2, ctx);
  std::string b_code;
  if (mask_shift) {
    bool all_same_imm = b.isImmediate;
    for (uint8_t k = 1; k < b.lanes && all_same_imm; ++k) {
      if (b.immBits[k] != b.immBits[0]) all_same_imm = false;
    }
    if (all_same_imm) {
      b_code = std::to_string(b.immBits[0] & 31u) + "u";
    } else if (type == ValueType::Sint32) {
      b_code = "(uint)" + WrapParens(b) + " & 31u";
    } else {
      b_code = WrapParens(b) + " & 31u";
    }
  } else {
    b_code = b.code;
  }
  if (plain_op[0] == '+' && plain_op[1] == '\0') {
    if (inst.operands[2].modifier == dxbc::OperandModifier::Neg && b.code.size() > 3 && b.code[0] == '(' && b.code[1] == '-' && b.code.back() == ')') {
      int depth = 0;
      bool wraps = true;
      for (size_t i = 0; i + 1 < b.code.size(); ++i) {
        if (b.code[i] == '(')
          ++depth;
        else if (b.code[i] == ')')
          --depth;
        if (depth == 0) {
          wraps = false;
          break;
        }
      }
      if (wraps) {
        ctx.Line(lhs + " -= " + b.code.substr(2, b.code.size() - 3) + ";");
        return true;
      }
    }
    if (b.isImmediate && b.code.size() > 1 && b.code[0] == '-' && b.code[1] != '(' && b.code != "-0.0" && b.code != "-2147483648" && b.code.find(',') == std::string::npos) {
      ctx.Line(lhs + " -= " + b.code.substr(1) + ";");
      return true;
    }
  }
  ctx.Line(lhs + " " + compound_op + " " + b_code + ";");
  return true;
}

bool EmitAluCall1(const dxbc::Instruction& inst, uint32_t inst_idx,
                  const char* fn, ValueType src_type, ValueType dst_type,
                  EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, src_type, inst_idx, 1, ctx);
  TypedExpr res;
  res.type = dst_type;
  res.lanes = MaskLaneCount(mask);
  res.isAtomic = true;
  res.code = std::string(fn) + "(" + StripTopLevelNegParens(a.code, ctx.mode) + ")";
  WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

bool EmitAluCall2(const dxbc::Instruction& inst, uint32_t inst_idx,
                  const char* fn, ValueType type, EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, type, inst_idx, 1, ctx);
  const auto b = ReadOperand(inst.operands[2], mask, type, inst_idx, 2, ctx);
  TypedExpr res;
  res.type = type;
  res.lanes = MaskLaneCount(mask);
  res.isAtomic = true;
  res.code = std::string(fn) + "(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")";
  WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

ValueType MinPrecToValueType(dxbc::MinPrecision mp, ValueType fallback) {
  switch (mp) {
    case dxbc::MinPrecision::Float16:
    case dxbc::MinPrecision::Float2_8:
      return ValueType::Min16Float;
    case dxbc::MinPrecision::Sint16:
      return ValueType::Min16Int;
    case dxbc::MinPrecision::Uint16:
      return ValueType::Min16Uint;
    default:
      return fallback;
  }
}

namespace {

bool EmitMinCall(const dxbc::Instruction& inst, uint32_t inst_idx,
                 ValueType type, EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const auto a = ReadOperand(inst.operands[1], mask, type, inst_idx, 1, ctx);
  const auto b = ReadOperand(inst.operands[2], mask, type, inst_idx, 2, ctx);
  if (ctx.mode == Mode::Readable && type == ValueType::Float32) {
    auto try_saturate = [](const TypedExpr& one, const TypedExpr& mx,
                           std::string& out_inner) -> bool {
      if (!one.isImmediate || one.lanes != 1 || one.immBits[0] != 0x3F800000u) {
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
                    {},
                    false};
      WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }
  }
  TypedExpr res{"min(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")",
                type,
                MaskLaneCount(mask),
                true,
                false,
                {},
                false};
  WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

bool EmitDot(const dxbc::Instruction& inst, uint32_t inst_idx, uint8_t dim,
             EmitContext& ctx) {
  const auto& dst = inst.operands[0];
  const uint8_t read_mask = static_cast<uint8_t>((1u << dim) - 1u);
  const auto a =
      ReadOperand(inst.operands[1], read_mask, ValueType::Float32, inst_idx, 1, ctx);
  const auto b =
      ReadOperand(inst.operands[2], read_mask, ValueType::Float32, inst_idx, 2, ctx);
  TypedExpr res{"dot(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")",
                ValueType::Float32,
                MaskLaneCount(dst.writeMask & 0xFu),
                true,
                false,
                {},
                false};
  WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
  return true;
}

}  // namespace

bool EmitAluInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                 EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const ValueType f_type = MinPrecToValueType(dst.minPrecision, ValueType::Float32);

  switch (inst.opcode) {
    case Op::Mov: {
      if (ctx.mode == Mode::Readable && !inst.saturate && inst.preciseMask == 0 && dst.type == dxbc::OperandType::Temp && inst.operands[1].type == dxbc::OperandType::Temp && dst.Reg() == inst.operands[1].Reg() && inst.operands[1].modifier == dxbc::OperandModifier::None && dst.minPrecision == dxbc::MinPrecision::Default && inst.operands[1].minPrecision == dxbc::MinPrecision::Default && count > 0) {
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
      if (dst.minPrecision != dxbc::MinPrecision::Default || inst.operands[1].minPrecision != dxbc::MinPrecision::Default) {
        const ValueType src_t =
            MinPrecToValueType(inst.operands[1].minPrecision,
                               dst.minPrecision == dxbc::MinPrecision::Sint16
                                   ? ValueType::Sint32
                               : dst.minPrecision == dxbc::MinPrecision::Uint16
                                   ? ValueType::Uint32
                                   : ValueType::Float32);
        const ValueType dst_t = MinPrecToValueType(dst.minPrecision, src_t);
        auto src = ReadOperand(inst.operands[1], mask, src_t, inst_idx, 1, ctx);
        if (dst.minPrecision == dxbc::MinPrecision::Default) {
          const ValueType wide_t =
              src_t == ValueType::Min16Int    ? ValueType::Sint32
              : src_t == ValueType::Min16Uint ? ValueType::Uint32
                                              : ValueType::Float32;
          src = Coerce(src, wide_t, ctx);
        } else {
          src = Coerce(src, dst_t, ctx);
        }
        WriteOperand(dst, src, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
        return true;
      }
      ValueType read_type = ValueType::Unknown;
      bool mixed_temp_banks = false;
      if (dst.type == dxbc::OperandType::Temp && count > 0) {
        const auto& pt = ctx.PhaseTypes();
        StorageBank first_bank = StorageBank::Float32;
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
          if (!inst.saturate && inst.operands[1].modifier == dxbc::OperandModifier::None) {
            read_type = ValueType::Uint32;
          }
        }
      } else if (dst.type == dxbc::OperandType::Output) {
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
        if (mixed_out_types && !inst.saturate && inst.operands[1].modifier == dxbc::OperandModifier::None) {
          read_type = ValueType::Uint32;
        }
      } else if (dst.type == dxbc::OperandType::OutputDepth || dst.type == dxbc::OperandType::OutputDepthGreaterEqual || dst.type == dxbc::OperandType::OutputDepthLessEqual) {
        read_type = ValueType::Float32;
      } else if (dst.type == dxbc::OperandType::OutputCoverageMask || dst.type == dxbc::OperandType::OutputStencilRef) {
        read_type = ValueType::Uint32;
      } else if (dst.type == dxbc::OperandType::IndexableTemp) {
        if (const auto* xt = ctx.layout.FindIndexableTemp(dst.Reg(), ctx.phaseIdx)) {
          read_type = xt->storageType;
        }
      }
      if (read_type == ValueType::Unknown) read_type = ValueType::Float32;
      if (inst.operands[1].modifier == dxbc::OperandModifier::Abs || inst.operands[1].modifier == dxbc::OperandModifier::AbsNeg) {
        read_type = ValueType::Float32;
      }
      if (mixed_temp_banks && !inst.saturate && inst.operands[1].type == dxbc::OperandType::Immediate32 && inst.operands[1].modifier == dxbc::OperandModifier::None) {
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
      WriteOperand(dst, src, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    case Op::MovC: {
      const auto& pt = ctx.PhaseTypes();
      ValueType data_type = MinPrecToValueType(dst.minPrecision, ValueType::Float32);
      const bool a_is_float_mod =
          inst.operands[2].modifier == dxbc::OperandModifier::Abs || inst.operands[2].modifier == dxbc::OperandModifier::AbsNeg;
      const bool b_is_float_mod =
          inst.operands[3].modifier == dxbc::OperandModifier::Abs || inst.operands[3].modifier == dxbc::OperandModifier::AbsNeg;
      if (dst.minPrecision == dxbc::MinPrecision::Default && count > 0) {
        bool first = true;
        bool mixed_dst_types = false;
        if (dst.type == dxbc::OperandType::Temp) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const ValueType lt = BankToValueType(pt.GetDefBank(inst_idx, 0, c));
            if (first) {
              data_type = lt;
              first = false;
            } else if (lt != data_type)
              mixed_dst_types = true;
          }
        } else if (dst.type == dxbc::OperandType::Output) {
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
        if (mixed_dst_types && !inst.saturate && !a_is_float_mod && !b_is_float_mod && inst.operands[2].modifier == dxbc::OperandModifier::None && inst.operands[3].modifier == dxbc::OperandModifier::None) {
          data_type = ValueType::Uint32;
        }
      }
      const auto cond = ReadOperand(inst.operands[1], mask, ValueType::Bool,
                                    inst_idx, 1, ctx,
                                    inst.operands[1].selMode == dxbc::OperandSelectionMode::Select1);
      const ValueType a_read_t = a_is_float_mod ? ValueType::Float32 : data_type;
      const ValueType b_read_t = b_is_float_mod ? ValueType::Float32 : data_type;
      const bool coerce_to_f = (a_is_float_mod || b_is_float_mod);
      const ValueType arm_type = coerce_to_f ? ValueType::Float32 : data_type;
      const auto a = Coerce(ReadOperand(inst.operands[2], mask, a_read_t, inst_idx, 2, ctx),
                            arm_type, ctx);
      const auto b = Coerce(ReadOperand(inst.operands[3], mask, b_read_t, inst_idx, 3, ctx),
                            arm_type, ctx);
      auto wrap_arm = [&](const TypedExpr& e) -> std::string {
        if (ctx.mode == Mode::Readable) {
          std::string s = WrapForPrec(e, ExprPrec::Unary, ctx.mode);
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
                    {},
                    false};
      WriteOperand(dst, res, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }

    case Op::SwapC: {
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const auto cond = ReadOperand(inst.operands[2], mask, ValueType::Bool,
                                    inst_idx, 2, ctx);
      const auto a = ReadOperand(inst.operands[3], mask, ValueType::Uint32, inst_idx, 3, ctx);
      const auto b = ReadOperand(inst.operands[4], mask, ValueType::Uint32, inst_idx, 4, ctx);
      const std::string vt = VectorTypeName(ValueType::Uint32, count);
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(vt + " _sa = " + StripTopLevelNegParens(a.code, ctx.mode) + ";");
      ctx.Line(vt + " _sb = " + StripTopLevelNegParens(b.code, ctx.mode) + ";");
      ctx.Line(VectorTypeName(ValueType::Bool, count) + " _sc = " + cond.code + ";");
      if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"_sc ? _sb : _sa", ValueType::Uint32, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      }
      if (d1.type != dxbc::OperandType::Null) {
        WriteOperand(d1, {"_sc ? _sa : _sb", ValueType::Uint32, count, false, false, {}, false}, inst_idx, 1, false, inst.preciseMask, ctx);
      }
      ctx.indent--;
      ctx.Line("}");
      return true;
    }

    case Op::Add:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "+=", "+", f_type, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "+", f_type, ctx), f_type, count, false, false, {}, false}, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Mul:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "*=", "*", f_type, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "*", f_type, ctx), f_type, count, false, false, {}, false}, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Div:
      if (!TryEmitAluCompoundBinary(inst, inst_idx, "/=", "/", f_type, ctx)) {
        WriteOperand(dst, {EmitAluBinaryOp(inst, inst_idx, "/", f_type, ctx), f_type, count, false, false, {}, false}, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    case Op::Mad: {
      const uint8_t first_lane = FirstMaskLane(mask);
      uint8_t dummy_lane = 0;
      const bool a_splat = ctx.mode == Mode::Readable && count > 1 && IsSplattedScalarOperand(inst.operands[1], mask, dummy_lane);
      const bool b_splat = ctx.mode == Mode::Readable && count > 1 && IsSplattedScalarOperand(inst.operands[2], mask, dummy_lane);
      const bool c_splat = ctx.mode == Mode::Readable && count > 1 && IsSplattedScalarOperand(inst.operands[3], mask, dummy_lane);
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
      if (f_type == ValueType::Float32 && dst.type != dxbc::OperandType::Null && ctx.PhaseTypes().MadNeedsPrecise(inst_idx)) {
        const std::string vt = VectorTypeName(f_type, count);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("precise " + vt + " _m = " + call + ";");
        WriteOperand(dst, {"_m", f_type, count, true, false, {}, false},
                     inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else {
        WriteOperand(dst, {call, f_type, count, true, false, {}, false},
                     inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }
    case Op::Dp2:     return EmitDot(inst, inst_idx, 2, ctx);
    case Op::Dp3:     return EmitDot(inst, inst_idx, 3, ctx);
    case Op::Dp4:     return EmitDot(inst, inst_idx, 4, ctx);
    case Op::Min:     return EmitMinCall(inst, inst_idx, f_type, ctx);
    case Op::Max:     return EmitAluCall2(inst, inst_idx, "max", f_type, ctx);
    case Op::Rcp:     return EmitAluCall1(inst, inst_idx, "rcp", f_type, f_type, ctx);
    case Op::Rsq:     return EmitAluCall1(inst, inst_idx, "rsqrt", f_type, f_type, ctx);
    case Op::Sqrt:    return EmitAluCall1(inst, inst_idx, "sqrt", f_type, f_type, ctx);
    case Op::Exp:     return EmitAluCall1(inst, inst_idx, "exp2", f_type, f_type, ctx);
    case Op::Log:     return EmitAluCall1(inst, inst_idx, "log2", f_type, f_type, ctx);
    case Op::Frc:     return EmitAluCall1(inst, inst_idx, "frac", f_type, f_type, ctx);
    case Op::RoundNe: return EmitAluCall1(inst, inst_idx, "round", f_type, f_type, ctx);
    case Op::RoundNi: return EmitAluCall1(inst, inst_idx, "floor", f_type, f_type, ctx);
    case Op::RoundPi: return EmitAluCall1(inst, inst_idx, "ceil", f_type, f_type, ctx);
    case Op::RoundZ:  return EmitAluCall1(inst, inst_idx, "trunc", f_type, f_type, ctx);
    case Op::DerivRtx:
      return EmitAluCall1(inst, inst_idx, ctx.shader.major < 5 ? "ddx" : "ddx_coarse", f_type, f_type, ctx);
    case Op::DerivRtxCoarse:
      return EmitAluCall1(inst, inst_idx, "ddx_coarse", f_type, f_type, ctx);
    case Op::DerivRtxFine:
      return EmitAluCall1(inst, inst_idx, "ddx_fine", f_type, f_type, ctx);
    case Op::DerivRty:
      return EmitAluCall1(inst, inst_idx, ctx.shader.major < 5 ? "ddy" : "ddy_coarse", f_type, f_type, ctx);
    case Op::DerivRtyCoarse:
      return EmitAluCall1(inst, inst_idx, "ddy_coarse", f_type, f_type, ctx);
    case Op::DerivRtyFine:
      return EmitAluCall1(inst, inst_idx, "ddy_fine", f_type, f_type, ctx);

    case Op::SinCos: {
      const auto& d0 = inst.operands[0];
      const auto& d1 = inst.operands[1];
      const uint8_t m = d0.type != dxbc::OperandType::Null ? (d0.writeMask & 0xFu) : (d1.writeMask & 0xFu);
      const uint8_t cnt = MaskLaneCount(m);
      const auto x = ReadOperand(inst.operands[2], m, ValueType::Float32, inst_idx, 2, ctx);
      const std::string x_code = StripTopLevelNegParens(x.code, ctx.mode);
      if (d0.type != dxbc::OperandType::Null && d1.type != dxbc::OperandType::Null) {
        const std::string vt = VectorTypeName(ValueType::Float32, cnt);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _sc_s, _sc_c;");
        ctx.Line("sincos(" + x_code + ", _sc_s, _sc_c);");
        WriteOperand(d0, {"_sc_s", ValueType::Float32, cnt, true, false, {}, false}, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
        WriteOperand(d1, {"_sc_c", ValueType::Float32, cnt, true, false, {}, false}, inst_idx, 1, inst.saturate, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (d0.type != dxbc::OperandType::Null) {
        WriteOperand(d0, {"sin(" + x_code + ")", ValueType::Float32, cnt, true, false, {}, false}, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      } else if (d1.type != dxbc::OperandType::Null) {
        WriteOperand(d1, {"cos(" + x_code + ")", ValueType::Float32, cnt, true, false, {}, false}, inst_idx, 1, inst.saturate, inst.preciseMask, ctx);
      }
      return true;
    }

    case Op::F16toF32:
      return EmitAluCall1(inst, inst_idx, "f16tof32", ValueType::Uint32, ValueType::Float32, ctx);
    case Op::F32toF16:
      return EmitAluCall1(inst, inst_idx, "f32tof16", ValueType::Float32, ValueType::Uint32, ctx);
    case Op::ItoF: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::Sint32, inst_idx, 1, ctx);
      WriteOperand(dst, {"(float" + (count > 1 ? std::to_string(count) : "") + ")" + WrapParens(a), ValueType::Float32, count, false, false, {}, false}, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }
    case Op::UtoF: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::Uint32, inst_idx, 1, ctx);
      WriteOperand(dst, {"(float" + (count > 1 ? std::to_string(count) : "") + ")" + WrapParens(a), ValueType::Float32, count, false, false, {}, false}, inst_idx, 0, inst.saturate, inst.preciseMask, ctx);
      return true;
    }
    case Op::FtoI: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::Float32, inst_idx, 1, ctx);
      WriteOperand(dst, {"(int" + (count > 1 ? std::to_string(count) : "") + ")" + WrapParens(a), ValueType::Sint32, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }
    case Op::FtoU: {
      const auto a = ReadOperand(inst.operands[1], mask, ValueType::Float32, inst_idx, 1, ctx);
      WriteOperand(dst, {"(uint" + (count > 1 ? std::to_string(count) : "") + ")" + WrapParens(a), ValueType::Uint32, count, false, false, {}, false}, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::Eq:
    case Op::Ne:
    case Op::Ge:
    case Op::Lt:
    case Op::IEq:
    case Op::INe:
    case Op::IGe:
    case Op::ILt:
    case Op::UGe:
    case Op::ULt: {
      const char* op_str = "==";
      ValueType cmp_type = ValueType::Float32;
      switch (inst.opcode) {
        case Op::Eq:
          op_str = "==";
          cmp_type = ValueType::Float32;
          break;
        case Op::Ne:
          op_str = "!=";
          cmp_type = ValueType::Float32;
          break;
        case Op::Ge:
          op_str = ">=";
          cmp_type = ValueType::Float32;
          break;
        case Op::Lt:
          op_str = "<";
          cmp_type = ValueType::Float32;
          break;
        case Op::IEq:
          op_str = "==";
          cmp_type = ValueType::Sint32;
          break;
        case Op::INe:
          op_str = "!=";
          cmp_type = ValueType::Sint32;
          break;
        case Op::IGe:
          op_str = ">=";
          cmp_type = ValueType::Sint32;
          break;
        case Op::ILt:
          op_str = "<";
          cmp_type = ValueType::Sint32;
          break;
        case Op::UGe:
          op_str = ">=";
          cmp_type = ValueType::Uint32;
          break;
        case Op::ULt:
          op_str = "<";
          cmp_type = ValueType::Uint32;
          break;
        default: break;
      }
      const auto cmp_mp = inst.operands[1].minPrecision != dxbc::MinPrecision::Default
                              ? inst.operands[1].minPrecision
                              : inst.operands[2].minPrecision;
      cmp_type = MinPrecToValueType(cmp_mp, cmp_type);
      const auto a = ReadOperand(inst.operands[1], mask, cmp_type, inst_idx, 1, ctx);
      const auto b = ReadOperand(inst.operands[2], mask, cmp_type, inst_idx, 2, ctx);
      TypedExpr res{WrapForPrec(a, ExprPrec::AddSub, ctx.mode) + " " + op_str + " " + WrapForPrec(b, ExprPrec::AddSub, ctx.mode),
                    ValueType::Bool,
                    count,
                    false,
                    false,
                    {},
                    false};
      WriteOperand(dst, res, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::CheckAccessFullyMapped: {
      const auto st =
          ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, inst_idx, 1, ctx);
      TypedExpr res{"CheckAccessFullyMapped(" + st.code + ")",
                    ValueType::Bool,
                    count,
                    true,
                    false,
                    {},
                    false};
      WriteOperand(dst, res, inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    default:
      return EmitIntAluInst(inst, inst_idx, ctx);
  }
}

}  // namespace dxbc2hlsl::emit
