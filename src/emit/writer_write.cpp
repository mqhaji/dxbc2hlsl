// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include "analysis/collapse.h"

namespace dxbc2hlsl::emit {

TypedExpr FormatFusedExpr(uint32_t def_inst_idx, EmitContext& ctx,
                          uint8_t lane_override, ValueType expected_hint) {
  const auto& pt = ctx.PhaseTypes();
  if (def_inst_idx < pt.has_collapse.size() && pt.has_collapse[def_inst_idx]) {
    const auto cit = pt.collapsed_ops.find(def_inst_idx);
    if (cit != pt.collapsed_ops.end() && !cit->second.select_one_float && (cit->second.kind == analysis::CollapseKind::ANY_CMP || cit->second.kind == analysis::CollapseKind::ALL_CMP || cit->second.kind == analysis::CollapseKind::BOOL_AND || cit->second.kind == analysis::CollapseKind::BOOL_OR)) {
      return FormatCollapsedBoolOp(def_inst_idx, ctx);
    }
  }
  const auto& inst = ctx.shader.phases[ctx.phase_idx].insts[def_inst_idx];
  using Op = dxbc::Opcode;

  const uint8_t dst_lane =
      lane_override != 0xFF
          ? lane_override
          : static_cast<uint8_t>(
                (inst.operands[0].write_mask & 1)   ? 0
                : (inst.operands[0].write_mask & 2) ? 1
                : (inst.operands[0].write_mask & 4) ? 2
                                                    : 3);

  auto finish = [&](TypedExpr res) {
    if (inst.saturate && res.type == ValueType::FLOAT32) {
      res.code = "saturate(" + StripTopLevelNegParens(res.code, ctx.mode) + ")";
      res.is_atomic = true;
    }
    return res;
  };

  if (analysis::IsComparisonOpcode(inst.opcode)) {
    return FormatFusedComparison(def_inst_idx, ctx);
  }

  auto emit_bin = [&](const char* op_str, ValueType t, bool mask_shift = false) {
    const auto lhs = ReadOperandLane(inst.operands[1], dst_lane, t, def_inst_idx, 1, ctx);
    const auto rhs = ReadOperandLane(inst.operands[2], dst_lane, t, def_inst_idx, 2, ctx);
    const bool is_mul_div = (op_str[0] == '*' || op_str[0] == '/') && op_str[1] == '\0';
    const bool is_add = op_str[0] == '+' && op_str[1] == '\0';
    const ExprPrec lhs_min = is_mul_div ? ExprPrec::UNARY
                             : is_add   ? ExprPrec::MUL_DIV
                                        : ExprPrec::ATOMIC;
    ExprPrec res_prec = ExprPrec::LOWEST;
    if (is_add)
      res_prec = ExprPrec::ADD_SUB;
    else if (is_mul_div)
      res_prec = ExprPrec::MUL_DIV;
    std::string r_code;
    if (mask_shift) {
      if (rhs.is_immediate) {
        r_code = std::to_string(rhs.imm_bits[0] & 31u) + "u";
      } else if (t == ValueType::SINT32) {
        r_code = "((uint)" + WrapParens(rhs) + " & 31u)";
      } else {
        r_code = "(" + WrapParens(rhs) + " & 31u)";
      }
    } else if (is_mul_div || is_add) {
      const bool rhs_is_neg = (rhs.code.size() > 1 && rhs.code[0] == '-') || (rhs.code.size() > 2 && rhs.code[0] == '(' && rhs.code[1] == '-');
      r_code = (is_add && rhs_is_neg) ? WrapParens(rhs)
                                      : WrapForPrec(rhs, lhs_min, ctx.mode);
    } else {
      r_code = WrapParens(rhs);
    }
    if (is_add) {
      std::string inner;
      const auto is_neg_or_abs_neg = [](dxbc::OperandModifier m) {
        return m == dxbc::OperandModifier::NEG || m == dxbc::OperandModifier::ABS_NEG;
      };
      const uint8_t emask = static_cast<uint8_t>(1u << dst_lane);
      if (ctx.mode == Mode::READABLE && t == ValueType::UINT32) {
        if (inst.operands[2].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[2].modifier == dxbc::OperandModifier::NONE && inst.operands[2].imm32[inst.operands[2].SourceLane(dst_lane)] >= 0xFFFF0001u) {
          const uint32_t mag = 0u - inst.operands[2].imm32[inst.operands[2].SourceLane(dst_lane)];
          return finish({WrapForPrec(lhs, ExprPrec::MUL_DIV, ctx.mode) + " - " + FormatUint32(mag),
                         t,
                         1,
                         false,
                         false,
                         {},
                         ExprPrec::ADD_SUB});
        }
        if (inst.operands[1].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[1].modifier == dxbc::OperandModifier::NONE && inst.operands[1].imm32[inst.operands[1].SourceLane(dst_lane)] >= 0xFFFF0001u) {
          const uint32_t mag = 0u - inst.operands[1].imm32[inst.operands[1].SourceLane(dst_lane)];
          return finish({WrapForPrec(rhs, ExprPrec::MUL_DIV, ctx.mode) + " - " + FormatUint32(mag),
                         t,
                         1,
                         false,
                         false,
                         {},
                         ExprPrec::ADD_SUB});
        }
      }
      const auto a_mod = EffectiveOperandModifier(inst, def_inst_idx, 1, emask, ctx);
      const auto b_mod = EffectiveOperandModifier(inst, def_inst_idx, 2, emask, ctx);
      if (is_neg_or_abs_neg(b_mod) && UnwrapNegParen(rhs.code, inner)) {
        if (b_mod == dxbc::OperandModifier::NEG && rhs.prec >= ExprPrec::MUL_DIV) {
          inner = StripOuterBalancedParens(inner, ctx.mode);
        }
        return finish({WrapForPrec(lhs, ExprPrec::MUL_DIV, ctx.mode) + " - " + inner,
                       t,
                       1,
                       false,
                       false,
                       {},
                       ExprPrec::ADD_SUB});
      }
      if (is_neg_or_abs_neg(a_mod) && b_mod == dxbc::OperandModifier::NONE && UnwrapNegParen(lhs.code, inner)) {
        if (a_mod == dxbc::OperandModifier::NEG && lhs.prec >= ExprPrec::MUL_DIV) {
          inner = StripOuterBalancedParens(inner, ctx.mode);
        }
        return finish({WrapForPrec(rhs, ExprPrec::MUL_DIV, ctx.mode) + " - " + inner,
                       t,
                       1,
                       false,
                       false,
                       {},
                       ExprPrec::ADD_SUB});
      }
      if (rhs.is_immediate && rhs.code.size() > 1 && rhs.code[0] == '-' && rhs.code[1] != '(' && rhs.code != "-0.0" && rhs.code != "-2147483648" && rhs.code.find(',') == std::string::npos) {
        return finish({WrapForPrec(lhs, ExprPrec::MUL_DIV, ctx.mode) + " - " + rhs.code.substr(1),
                       t,
                       1,
                       false,
                       false,
                       {},
                       ExprPrec::ADD_SUB});
      }
      if (t == ValueType::FLOAT32) {
        std::string pos_vec;
        if (TryFormatNegatedFloatImmVec(inst.operands[2], emask, ctx, pos_vec)) {
          return finish({WrapForPrec(lhs, ExprPrec::MUL_DIV, ctx.mode) + " - " + pos_vec,
                         t,
                         1,
                         false,
                         false,
                         {},
                         ExprPrec::ADD_SUB});
        }
      }
    }
    std::string l_str = WrapForPrec(lhs, lhs_min, ctx.mode);
    if (is_mul_div && ctx.mode == Mode::READABLE) {
      l_str = StripTopLevelNegParens(l_str, ctx.mode);
      r_code = StripTopLevelNegParens(r_code, ctx.mode);
    }
    return finish({l_str + " " + op_str + " " + r_code,
                   t,
                   1,
                   false,
                   false,
                   {},
                   res_prec});
  };
  auto emit_fn1 = [&](const char* fn, ValueType st, ValueType dt) {
    const auto a = ReadOperandLane(inst.operands[1], dst_lane, st, def_inst_idx, 1, ctx);
    return finish({std::string(fn) + "(" + StripTopLevelNegParens(a.code, ctx.mode) + ")", dt, 1, true, false, {}});
  };
  auto emit_dot = [&](uint8_t dim) {
    const uint8_t rm = static_cast<uint8_t>((1u << dim) - 1u);
    const auto a = ReadOperand(inst.operands[1], rm, ValueType::FLOAT32, def_inst_idx, 1, ctx);
    const auto b = ReadOperand(inst.operands[2], rm, ValueType::FLOAT32, def_inst_idx, 2, ctx);
    return finish({"dot(" + StripTopLevelNegParens(a.code, ctx.mode) + ", " + StripTopLevelNegParens(b.code, ctx.mode) + ")", ValueType::FLOAT32, 1, true, false, {}});
  };

  switch (inst.opcode) {
    case Op::ADD:
      if (ctx.mode == Mode::READABLE && inst.precise_mask == 0) {
        const uint8_t emask = static_cast<uint8_t>(1u << dst_lane);
        const uint32_t other =
            IsUniformImmBits(inst.operands[2], emask, 0x80000000u)   ? 1u
            : IsUniformImmBits(inst.operands[1], emask, 0x80000000u) ? 2u
                                                                     : 0u;
        if (other != 0u) {
          const auto x = ReadOperandLane(inst.operands[other], dst_lane, ValueType::FLOAT32, def_inst_idx, other, ctx);
          if (x.code.find("asfloat") == std::string::npos) return finish(x);
        }
      }
      return emit_bin("+", ValueType::FLOAT32);
    case Op::MUL:
      if (ctx.mode == Mode::READABLE && inst.precise_mask == 0) {
        const uint8_t emask = static_cast<uint8_t>(1u << dst_lane);
        const uint32_t other =
            IsUniformImmBits(inst.operands[2], emask, 0x3F800000u)   ? 1u
            : IsUniformImmBits(inst.operands[1], emask, 0x3F800000u) ? 2u
                                                                     : 0u;
        if (other != 0u) {
          const auto x = ReadOperandLane(inst.operands[other], dst_lane, ValueType::FLOAT32, def_inst_idx, other, ctx);
          if (x.code.find("asfloat") == std::string::npos) return finish(x);
        }
      }
      return emit_bin("*", ValueType::FLOAT32);
    case Op::DIV:
      if (ctx.mode == Mode::READABLE && inst.precise_mask == 0 && IsUniformImmBits(inst.operands[2], static_cast<uint8_t>(1u << dst_lane), 0x3F800000u)) {
        const auto x = ReadOperandLane(inst.operands[1], dst_lane, ValueType::FLOAT32, def_inst_idx, 1, ctx);
        if (x.code.find("asfloat") == std::string::npos) return finish(x);
      }
      return emit_bin("/", ValueType::FLOAT32);
    case Op::MIN: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::FLOAT32, def_inst_idx, 1, ctx);
      const auto b = ReadOperandLane(inst.operands[2], dst_lane, ValueType::FLOAT32, def_inst_idx, 2, ctx);
      if (ctx.mode == Mode::READABLE) {
        auto try_sat = [](const TypedExpr& one, const TypedExpr& mx,
                          std::string& out_inner) -> bool {
          if (!one.is_immediate || one.imm_bits[0] != 0x3F800000u) return false;
          if (mx.code.size() < 10 || !mx.code.starts_with("max(") || mx.code.back() != ')') return false;
          const std::string body = mx.code.substr(4, mx.code.size() - 5);
          int d = 0;
          size_t comma = std::string::npos;
          for (size_t i = 0; i < body.size(); ++i) {
            if (body[i] == '(')
              ++d;
            else if (body[i] == ')')
              --d;
            else if (body[i] == ',' && d == 0) {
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
        if (try_sat(b, a, inner) || try_sat(a, b, inner)) {
          return finish({"saturate(" + StripTopLevelNegParens(inner, ctx.mode) + ")", ValueType::FLOAT32, 1, true, false, {}});
        }
      }
      bool is_atomic = true;
      const std::string code = FormatMinMaxExpr("min", a, b, ValueType::FLOAT32, ctx.mode, is_atomic);
      return finish({code, ValueType::FLOAT32, 1, is_atomic, false, {}});
    }
    case Op::MAX: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::FLOAT32, def_inst_idx, 1, ctx);
      const auto b = ReadOperandLane(inst.operands[2], dst_lane, ValueType::FLOAT32, def_inst_idx, 2, ctx);
      bool is_atomic = true;
      const std::string code = FormatMinMaxExpr("max", a, b, ValueType::FLOAT32, ctx.mode, is_atomic);
      return finish({code, ValueType::FLOAT32, 1, is_atomic, false, {}});
    }
    case Op::RCP:      return emit_fn1("rcp", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::RSQ:      return emit_fn1("rsqrt", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::SQRT:     return emit_fn1("sqrt", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::EXP:      return emit_fn1("exp2", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::LOG:      return emit_fn1("log2", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::FRC:      return emit_fn1("frac", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::ROUND_NE: return emit_fn1("round", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::ROUND_NI: return emit_fn1("floor", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::ROUND_PI: return emit_fn1("ceil", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::ROUND_Z:  return emit_fn1("trunc", ValueType::FLOAT32, ValueType::FLOAT32);
    case Op::I_ADD:    {
      const ValueType add_t =
          ShouldUseUnsignedIntArith(inst, def_inst_idx, 0, 1, 2,
                                    static_cast<uint8_t>(1u << dst_lane), ctx,
                                    0xFFFFFFFFu,
                                    expected_hint == ValueType::UINT32)
              ? ValueType::UINT32
              : ValueType::SINT32;
      if (ctx.mode == Mode::READABLE) {
        const auto is_zero = [&](const dxbc::Operand& o) {
          return o.type == dxbc::OperandType::THIS_POINTER || (o.type == dxbc::OperandType::IMMEDIATE32 && o.modifier == dxbc::OperandModifier::NONE && o.imm32[o.SourceLane(dst_lane)] == 0u);
        };
        if (is_zero(inst.operands[2])) {
          return finish(ReadOperandLane(inst.operands[1], dst_lane, add_t, def_inst_idx, 1, ctx));
        }
        if (is_zero(inst.operands[1])) {
          return finish(ReadOperandLane(inst.operands[2], dst_lane, add_t, def_inst_idx, 2, ctx));
        }
      }
      return emit_bin("+", add_t);
    }
    case Op::I_NEG: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::SINT32, def_inst_idx, 1, ctx);
      return finish({"-" + WrapParens(a), ValueType::SINT32, 1, false, false, {}});
    }
    case Op::AND:
      if (ctx.mode == Mode::READABLE) {
        const auto is_u_imm = [&](const dxbc::Operand& o, uint32_t bits) {
          return o.type == dxbc::OperandType::IMMEDIATE32 && o.modifier == dxbc::OperandModifier::NONE && o.imm32[o.SourceLane(dst_lane)] == bits;
        };
        if (is_u_imm(inst.operands[2], 0xFFFFFFFFu)) {
          return finish(ReadOperandLane(inst.operands[1], dst_lane, ValueType::UINT32, def_inst_idx, 1, ctx));
        }
        if (is_u_imm(inst.operands[1], 0xFFFFFFFFu)) {
          return finish(ReadOperandLane(inst.operands[2], dst_lane, ValueType::UINT32, def_inst_idx, 2, ctx));
        }
      }
      return emit_bin("&", ValueType::UINT32);
    case Op::OR:
      if (ctx.mode == Mode::READABLE) {
        const auto is_u_imm = [&](const dxbc::Operand& o, uint32_t bits) {
          return o.type == dxbc::OperandType::IMMEDIATE32 && o.modifier == dxbc::OperandModifier::NONE && o.imm32[o.SourceLane(dst_lane)] == bits;
        };
        if (is_u_imm(inst.operands[2], 0u)) {
          return finish(ReadOperandLane(inst.operands[1], dst_lane, ValueType::UINT32, def_inst_idx, 1, ctx));
        }
        if (is_u_imm(inst.operands[1], 0u)) {
          return finish(ReadOperandLane(inst.operands[2], dst_lane, ValueType::UINT32, def_inst_idx, 2, ctx));
        }
      }
      return emit_bin("|", ValueType::UINT32);
    case Op::XOR:
      if (ctx.mode == Mode::READABLE) {
        const auto is_u_imm = [&](const dxbc::Operand& o, uint32_t bits) {
          return o.type == dxbc::OperandType::IMMEDIATE32 && o.modifier == dxbc::OperandModifier::NONE && o.imm32[o.SourceLane(dst_lane)] == bits;
        };
        if (is_u_imm(inst.operands[2], 0u)) {
          return finish(ReadOperandLane(inst.operands[1], dst_lane, ValueType::UINT32, def_inst_idx, 1, ctx));
        }
        if (is_u_imm(inst.operands[1], 0u)) {
          return finish(ReadOperandLane(inst.operands[2], dst_lane, ValueType::UINT32, def_inst_idx, 2, ctx));
        }
      }
      return emit_bin("^", ValueType::UINT32);
    case Op::MOV: {
      const ValueType mov_t = BankToValueType(pt.GetDefBank(def_inst_idx, 0, dst_lane));
      return finish(ReadOperandLane(inst.operands[1], dst_lane, mov_t, def_inst_idx, 1, ctx));
    }
    case Op::NOT: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::UINT32, def_inst_idx, 1, ctx);
      return finish({"~" + WrapParens(a), ValueType::UINT32, 1, false, false, {}});
    }
    case Op::I_SHL:
      if (ctx.mode == Mode::READABLE && inst.operands[2].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[2].modifier == dxbc::OperandModifier::NONE && (inst.operands[2].imm32[inst.operands[2].SourceLane(dst_lane)] & 31u) == 0u) {
        return finish(ReadOperandLane(inst.operands[1], dst_lane, ValueType::UINT32, def_inst_idx, 1, ctx));
      }
      return emit_bin("<<", ValueType::UINT32, true);
    case Op::U_SHR:
      if (ctx.mode == Mode::READABLE && inst.operands[2].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[2].modifier == dxbc::OperandModifier::NONE && (inst.operands[2].imm32[inst.operands[2].SourceLane(dst_lane)] & 31u) == 0u) {
        return finish(ReadOperandLane(inst.operands[1], dst_lane, ValueType::UINT32, def_inst_idx, 1, ctx));
      }
      return emit_bin(">>", ValueType::UINT32, true);
    case Op::I_SHR:
      if (ctx.mode == Mode::READABLE && inst.operands[2].type == dxbc::OperandType::IMMEDIATE32 && inst.operands[2].modifier == dxbc::OperandModifier::NONE && (inst.operands[2].imm32[inst.operands[2].SourceLane(dst_lane)] & 31u) == 0u) {
        return finish(ReadOperandLane(inst.operands[1], dst_lane, ValueType::SINT32, def_inst_idx, 1, ctx));
      }
      return emit_bin(">>", ValueType::SINT32, true);
    case Op::ITO_F: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::SINT32, def_inst_idx, 1, ctx);
      return finish({"(float)" + WrapParens(a), ValueType::FLOAT32, 1, false, false, {}, ExprPrec::UNARY});
    }
    case Op::UTO_F: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::UINT32, def_inst_idx, 1, ctx);
      return finish({"(float)" + WrapParens(a), ValueType::FLOAT32, 1, false, false, {}, ExprPrec::UNARY});
    }
    case Op::FTO_I: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::FLOAT32, def_inst_idx, 1, ctx);
      return finish({"(int)" + WrapParens(a), ValueType::SINT32, 1, false, false, {}, ExprPrec::UNARY});
    }
    case Op::FTO_U: {
      const auto a = ReadOperandLane(inst.operands[1], dst_lane, ValueType::FLOAT32, def_inst_idx, 1, ctx);
      return finish({"(uint)" + WrapParens(a), ValueType::UINT32, 1, false, false, {}, ExprPrec::UNARY});
    }
    case Op::F16TO_F32: return emit_fn1("f16tof32", ValueType::UINT32, ValueType::FLOAT32);
    case Op::F32TO_F16: return emit_fn1("f32tof16", ValueType::FLOAT32, ValueType::UINT32);
    case Op::DP2:       return emit_dot(2);
    case Op::DP3:       return emit_dot(3);
    case Op::DP4:       return emit_dot(4);
    default:            return FormatFusedComparison(def_inst_idx, ctx);
  }
}

TypedExpr FormatFusedVectorExpr(uint32_t def_inst_idx, uint8_t mask,
                                ValueType expected, EmitContext& ctx) {
  const auto& inst = ctx.shader.phases[ctx.phase_idx].insts[def_inst_idx];
  const uint8_t count = MaskLaneCount(mask);
  if (inst.opcode == dxbc::Opcode::MOV) {
    return ReadOperand(inst.operands[1], mask, expected, def_inst_idx, 1, ctx);
  }
  const char* op_str = "==";
  ValueType cmp_type = ValueType::FLOAT32;
  CompareOpInfo(inst.opcode, op_str, cmp_type);
  const auto lhs =
      ReadOperand(inst.operands[1], mask, cmp_type, def_inst_idx, 1, ctx);
  const auto rhs =
      ReadOperand(inst.operands[2], mask, cmp_type, def_inst_idx, 2, ctx);
  return {FormatComparisonPair(inst.operands[1], inst.operands[2], lhs, rhs, op_str, cmp_type, mask, ctx),
          ValueType::BOOL,
          count,
          false,
          false,
          {},
          ExprPrec::COMPARE};
}

dxbc::OperandModifier EffectiveOperandModifier(const dxbc::Instruction& inst,
                                               uint32_t inst_idx,
                                               uint32_t op_idx, uint8_t mask,
                                               const EmitContext& ctx) {
  const auto& op = inst.operands[op_idx];
  if (op.modifier != dxbc::OperandModifier::NONE) return op.modifier;
  if (op.type != dxbc::OperandType::TEMP) return dxbc::OperandModifier::NONE;
  const auto& pt = ctx.PhaseTypes();
  int32_t common_def = -1;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const int32_t fd = pt.GetFusedDefInst(inst_idx, op_idx, op.SourceLane(c));
    if (fd < 0 || (common_def >= 0 && fd != common_def)) {
      return dxbc::OperandModifier::NONE;
    }
    common_def = fd;
  }
  if (common_def < 0) return dxbc::OperandModifier::NONE;
  const auto& def_inst = ctx.shader.phases[ctx.phase_idx].insts[common_def];
  if (def_inst.opcode != dxbc::Opcode::MOV || def_inst.num_operands < 2) {
    return dxbc::OperandModifier::NONE;
  }
  return def_inst.operands[1].modifier;
}

bool IsEffectiveSplattedScalar(const dxbc::Instruction& inst, uint32_t inst_idx,
                               uint32_t op_idx, uint8_t mask,
                               const EmitContext& ctx, uint8_t& out_lane) {
  if (IsSplattedScalarOperand(inst.operands[op_idx], mask, out_lane)) {
    return true;
  }
  const auto& op = inst.operands[op_idx];
  if (op.type != dxbc::OperandType::TEMP) return false;
  const auto& pt = ctx.PhaseTypes();
  int32_t common_def = -1;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const int32_t fd = pt.GetFusedDefInst(inst_idx, op_idx, op.SourceLane(c));
    if (fd < 0 || (common_def >= 0 && fd != common_def)) return false;
    common_def = fd;
  }
  if (common_def < 0) return false;
  const auto& def_inst = ctx.shader.phases[ctx.phase_idx].insts[common_def];
  if (def_inst.opcode != dxbc::Opcode::MOV || def_inst.num_operands < 2) {
    return false;
  }
  return IsSplattedScalarOperand(def_inst.operands[1], mask, out_lane);
}

TypedExpr FormatFusedComparison(uint32_t def_inst_idx, EmitContext& ctx) {
  const auto& inst = ctx.shader.phases[ctx.phase_idx].insts[def_inst_idx];
  if (inst.opcode == dxbc::Opcode::CHECK_ACCESS_FULLY_MAPPED) {
    const auto st = ReadOperandLane(inst.operands[1], 0, ValueType::UINT32,
                                    def_inst_idx, 1, ctx);
    return {"CheckAccessFullyMapped(" + st.code + ")", ValueType::BOOL, 1, true, false, {}};
  }
  const char* op_str = "==";
  ValueType cmp_type = ValueType::FLOAT32;
  CompareOpInfo(inst.opcode, op_str, cmp_type);
  const uint8_t dst_lane = static_cast<uint8_t>(
      (inst.operands[0].write_mask & 1)   ? 0
      : (inst.operands[0].write_mask & 2) ? 1
      : (inst.operands[0].write_mask & 4) ? 2
                                          : 3);
  const uint8_t cmp_mask = static_cast<uint8_t>(1u << dst_lane);
  if (ShouldUseUnsignedIntCompare(inst, def_inst_idx, 1, 2, cmp_mask, ctx)) {
    cmp_type = ValueType::UINT32;
  }
  const auto lhs =
      ReadOperandLane(inst.operands[1], dst_lane, cmp_type, def_inst_idx, 1, ctx);
  const auto rhs =
      ReadOperandLane(inst.operands[2], dst_lane, cmp_type, def_inst_idx, 2, ctx);
  return {FormatComparisonPair(inst.operands[1], inst.operands[2], lhs, rhs, op_str, cmp_type, cmp_mask, ctx),
          ValueType::BOOL,
          1,
          false,
          false,
          {},
          ExprPrec::COMPARE};
}

void WriteOperand(const dxbc::Operand& dst, const TypedExpr& rhs_in,
                  uint32_t inst_idx, uint32_t dst_slot, bool saturate,
                  uint8_t precise_mask, EmitContext& ctx) {
  (void)precise_mask;
  if (dst.type == dxbc::OperandType::Null) return;

  TypedExpr rhs = rhs_in;
  if (saturate && rhs.type == ValueType::FLOAT32) {
    rhs.code = "saturate(" + StripTopLevelNegParens(rhs.code, ctx.mode) + ")";
    rhs.is_atomic = true;
  }

  auto write_special_out = [&](dxbc::SystemValue sv,
                               const char* readable_fallback,
                               const char* exact_fallback,
                               ValueType target_type) {
    const auto* f = ctx.sigs.FindOutputBySysVal(sv);
    const std::string name =
        f ? f->field_name
          : std::string(ctx.mode == Mode::READABLE ? readable_fallback
                                                   : exact_fallback);
    const std::string lhs = ctx.returns_struct ? ("o." + name) : name;
    ctx.Line(lhs + " = " + Coerce(rhs, target_type, ctx).code + ";");
  };

  switch (dst.type) {
    case dxbc::OperandType::OUTPUT_DEPTH:
      write_special_out(dxbc::SystemValue::DEPTH, "depth", "oDepth",
                        ValueType::FLOAT32);
      return;
    case dxbc::OperandType::OUTPUT_DEPTH_GREATER_EQUAL:
      write_special_out(dxbc::SystemValue::DEPTH_GREATER_EQUAL, "depthGE",
                        "oDepthGE", ValueType::FLOAT32);
      return;
    case dxbc::OperandType::OUTPUT_DEPTH_LESS_EQUAL:
      write_special_out(dxbc::SystemValue::DEPTH_LESS_EQUAL, "depthLE",
                        "oDepthLE", ValueType::FLOAT32);
      return;
    case dxbc::OperandType::OUTPUT_COVERAGE_MASK:
      write_special_out(dxbc::SystemValue::COVERAGE, "coverage", "oMask",
                        ValueType::UINT32);
      return;
    case dxbc::OperandType::OUTPUT_STENCIL_REF:
      write_special_out(dxbc::SystemValue::STENCIL_REF, "stencilRef",
                        "oStencilRef", ValueType::UINT32);
      return;
    case dxbc::OperandType::TEMP: {
      const auto& pt = ctx.PhaseTypes();
      const uint8_t mask = dst.write_mask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      if (count == 0) return;
      bool same_bank = true;
      StorageBank first_bank = StorageBank::FLOAT32;
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const StorageBank b = pt.GetDefBank(inst_idx, dst_slot, c);
        if (first) {
          first_bank = b;
          first = false;
        } else if (b != first_bank) {
          same_bank = false;
        }
      }
      if (same_bank) {
        const ValueType target_type = BankToValueType(first_bank);
        bool all_alu_only = (ctx.mode == Mode::READABLE);
        if (all_alu_only) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) != 0 && !pt.IsDefFloatAluOnly(inst_idx, dst_slot, c)) {
              all_alu_only = false;
              break;
            }
          }
        }
        const bool safe_bits = !all_alu_only && (target_type == ValueType::FLOAT32 && (rhs.type == ValueType::UINT32 || rhs.type == ValueType::SINT32));
        const auto val = Coerce(rhs, target_type, ctx, safe_bits);
        const std::string lhs = (ctx.mode == Mode::READABLE && mask == 0xFu)
                                    ? TempName(dst.Reg(), first_bank)
                                    : (TempName(dst.Reg(), first_bank) + "." + MaskSuffix(mask));
        ctx.Line(lhs + " = " + StripOuterBalancedParens(StripTopLevelNegParens(val.code, ctx.mode), ctx.mode) + ";");
        return;
      }
      if (rhs.is_immediate && !saturate) {
        uint8_t sub = 0;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const StorageBank b = pt.GetDefBank(inst_idx, dst_slot, c);
          const ValueType target_type = BankToValueType(b);
          const uint32_t lane_bits = rhs.imm_bits[count == 1 ? 0 : sub];
          const std::string lit =
              FormatImmediateVec(&lane_bits, 1, target_type, ctx);
          ctx.Line(TempLaneExpr(dst.Reg(), b, c) + " = " + StripOuterBalancedParens(StripTopLevelNegParens(lit, ctx.mode), ctx.mode) + ";");
          ++sub;
        }
        return;
      }
      const std::string tmp_name = "_w";
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(VectorTypeName(rhs.type, count) + " " + tmp_name + " = " + StripOuterBalancedParens(StripTopLevelNegParens(rhs.code, ctx.mode), ctx.mode) + ";");
      uint8_t sub = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const StorageBank b = pt.GetDefBank(inst_idx, dst_slot, c);
        const ValueType target_type = BankToValueType(b);
        TypedExpr lane;
        lane.type = rhs.type;
        lane.lanes = 1;
        lane.is_atomic = true;
        lane.code = count == 1 ? tmp_name : (tmp_name + "." + LaneChar(sub));
        const bool safe_bits = !(ctx.mode == Mode::READABLE && pt.IsDefFloatAluOnly(inst_idx, dst_slot, c)) && (target_type == ValueType::FLOAT32 && (rhs.type == ValueType::UINT32 || rhs.type == ValueType::SINT32));
        ctx.Line(TempLaneExpr(dst.Reg(), b, c) + " = " + StripOuterBalancedParens(StripTopLevelNegParens(Coerce(lane, target_type, ctx, safe_bits).code, ctx.mode), ctx.mode) + ";");
        ++sub;
      }
      ctx.indent--;
      ctx.Line("}");
      return;
    }
    case dxbc::OperandType::OUTPUT: {
      if (ctx.use_raw_reg_arrays) {
        const std::string idx_code =
            dst.index_dims > 0 ? ReadCBufferIndex(dst, 0u, inst_idx, dst_slot, ctx)
                               : std::to_string(dst.Reg());
        const uint32_t reg =
            (dst.index_dims > 0 && dst.indices[0].rep == dxbc::IndexRep::IMM32)
                ? static_cast<uint32_t>(dst.indices[0].imm)
                : 0u;
        const char* arr_name = ctx.in_hull_patch_func ? "oPC" : "oRaw";
        const auto& tbl =
            ctx.in_hull_patch_func ? ctx.patch_reg_types : ctx.output_reg_types;
        const ValueType target_type =
            reg < tbl.size() ? tbl[reg] : ValueType::FLOAT32;
        const bool safe_bits = (target_type == ValueType::FLOAT32 && (rhs.type == ValueType::UINT32 || rhs.type == ValueType::SINT32));
        const auto val = Coerce(rhs, target_type, ctx, safe_bits);
        const std::string lhs = (ctx.mode == Mode::READABLE && (dst.write_mask & 0xFu) == 0xFu)
                                    ? (std::string(arr_name) + "[" + idx_code + "]")
                                    : (std::string(arr_name) + "[" + idx_code + "]." + MaskSuffix(dst.write_mask));
        ctx.Line(lhs + " = " + val.code + ";");
        return;
      }
      const uint8_t mask = dst.write_mask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      if (count == 0) return;
      const analysis::SigField* single_field = nullptr;
      bool all_same_field = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const auto* f = ctx.sigs.FindOutput(dst.Reg(), c);
        if (!single_field) {
          single_field = f;
        } else if (f != single_field) {
          all_same_field = false;
        }
      }
      if (all_same_field && single_field) {
        const ValueType target_type = single_field->type;
        const bool safe_bits = (target_type == ValueType::FLOAT32 && (rhs.type == ValueType::UINT32 || rhs.type == ValueType::SINT32));
        const auto val = Coerce(rhs, target_type, ctx, safe_bits);
        std::string lhs = ctx.returns_struct ? ("o." + single_field->field_name)
                                             : single_field->field_name;
        if (single_field->is_array1) lhs += "[0]";
        if (!single_field->is_scalar_sys_val && single_field->lane_count > 1) {
          std::string swiz;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) != 0) {
              swiz.push_back(LaneChar(static_cast<uint8_t>(c - single_field->first_lane)));
            }
          }
          if (!(ctx.mode == Mode::READABLE && swiz == IdentitySwizzle(single_field->lane_count))) {
            lhs.push_back('.');
            lhs += swiz;
          }
        }
        ctx.Line(lhs + " = " + StripOuterBalancedParens(StripTopLevelNegParens(val.code, ctx.mode), ctx.mode) + ";");
        return;
      }
      const std::string tmp_name = "_ow";
      ctx.Line("{");
      ctx.indent++;
      ctx.Line(VectorTypeName(rhs.type, count) + " " + tmp_name + " = " + StripOuterBalancedParens(StripTopLevelNegParens(rhs.code, ctx.mode), ctx.mode) + ";");
      uint8_t sub = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (const auto* f = ctx.sigs.FindOutput(dst.Reg(), c)) {
          TypedExpr lane;
          lane.type = rhs.type;
          lane.lanes = 1;
          lane.is_atomic = true;
          lane.code = count == 1 ? tmp_name : (tmp_name + "." + LaneChar(sub));
          const bool safe_bits = (f->type == ValueType::FLOAT32 && (rhs.type == ValueType::UINT32 || rhs.type == ValueType::SINT32));
          ctx.Line(ReadSigFieldLane(*f, c, ctx.returns_struct) + " = " + StripOuterBalancedParens(StripTopLevelNegParens(Coerce(lane, f->type, ctx, safe_bits).code, ctx.mode), ctx.mode) + ";");
        }
        ++sub;
      }
      ctx.indent--;
      ctx.Line("}");
      return;
    }
    case dxbc::OperandType::INDEXABLE_TEMP: {
      const auto* xt = ctx.layout.FindIndexableTemp(dst.Reg(), ctx.phase_idx);
      const ValueType target_type = xt ? xt->storage_type : ValueType::FLOAT32;
      const std::string row_idx = ReadCBufferIndex(dst, 1u, inst_idx, dst_slot, ctx);
      const bool safe_bits = (target_type == ValueType::FLOAT32 && (rhs.type == ValueType::UINT32 || rhs.type == ValueType::SINT32));
      const auto val = Coerce(rhs, target_type, ctx, safe_bits);
      std::string lhs = "x" + std::to_string(dst.Reg()) + "[" + row_idx + "]";
      if (!xt || xt->components > 1) {
        lhs += "." + MaskSuffix(dst.write_mask);
      }
      ctx.Line(lhs + " = " + StripOuterBalancedParens(StripTopLevelNegParens(val.code, ctx.mode), ctx.mode) + ";");
      return;
    }
    default:
      return;
  }
}

void WriteOperandVectorSplitSafe(const dxbc::Operand& dst,
                                 const TypedExpr& rhs, uint32_t inst_idx,
                                 uint32_t dst_slot, bool saturate,
                                 uint8_t precise_mask, EmitContext& ctx) {
  WriteOperand(dst, rhs, inst_idx, dst_slot, saturate, precise_mask, ctx);
}

}  // namespace dxbc2hlsl::emit
