// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <charconv>
#include <climits>
#include <cstring>

namespace dxbc2hlsl::emit {

std::string HexU32(uint32_t v) {
  char buf[16];
  buf[0] = '0';
  buf[1] = 'x';
  auto [ptr, ec] = std::to_chars(buf + 2, buf + sizeof(buf) - 1, v, 16);
  if (ec != std::errc{}) return "0x0u";
  *ptr++ = 'u';
  return std::string(buf, static_cast<size_t>(ptr - buf));
}

bool IsUniformImmBits(const dxbc::Operand& op, uint8_t mask, uint32_t bits) {
  if (mask == 0 || op.type != dxbc::OperandType::IMMEDIATE32 || op.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0 && op.imm32[op.SourceLane(c)] != bits) {
      return false;
    }
  }
  return true;
}

bool UnwrapNegParen(const std::string& s, std::string& out) {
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
}

void CompareOpInfo(dxbc::Opcode op, const char*& op_str, ValueType& cmp_type) {
  op_str = "==";
  cmp_type = ValueType::FLOAT32;
  switch (op) {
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
    default:
      break;
  }
}

namespace {

std::string FormatImmediateLane(uint32_t bits, ValueType target,
                                EmitContext& ctx) {
  switch (target) {
    case ValueType::BOOL:
      return bits != 0 ? "true" : "false";
    case ValueType::UINT32:
      return FormatUint32(bits);
    case ValueType::SINT32:
      return FormatSint32(bits);
    case ValueType::MIN16_FLOAT:
      return "(min16float)" + FormatFloat32(bits, ctx);
    case ValueType::MIN16_INT:
      return "(min16int)" + FormatSint32(bits);
    case ValueType::MIN16_UINT:
      return "(min16uint)" + FormatUint32(bits);
    case ValueType::FLOAT32:
    default:
      return FormatFloat32(bits, ctx);
  }
}

}  // namespace

std::string FormatImmediateVec(const uint32_t bits[4], uint8_t lanes,
                               ValueType target, EmitContext& ctx) {
  if (lanes == 1) return FormatImmediateLane(bits[0], target, ctx);
  bool all_same = true;
  for (uint8_t i = 1; i < lanes; ++i) {
    if (bits[i] != bits[0]) {
      all_same = false;
      break;
    }
  }
  if (all_same) {
    return FormatImmediateLane(bits[0], target, ctx);
  }
  std::string s = VectorTypeName(target, lanes) + "(";
  for (uint8_t i = 0; i < lanes; ++i) {
    if (i > 0) s += ", ";
    s += FormatImmediateLane(bits[i], target, ctx);
  }
  s.push_back(')');
  return s;
}

std::string EmitContext::Indent() const {
  return std::string(static_cast<size_t>(indent > 0 ? indent * 2 : 0), ' ');
}

void EmitContext::Line(std::string_view text) {
  body.append(static_cast<size_t>(indent > 0 ? indent * 2 : 0), ' ');
  body.append(text);
  body.push_back('\n');
}

void EmitContext::RawLine(std::string_view text) {
  body.append(text);
  body.push_back('\n');
}

std::string FormatFloat32(uint32_t bits, EmitContext& ctx) {
  switch (bits) {
    case 0x00000000u: return "0.0";
    case 0x80000000u: return "-0.0";
    case 0x3F800000u: return "1.0";
    case 0xBF800000u: return "-1.0";
    case 0x3F000000u: return "0.5";
    case 0xBF000000u: return "-0.5";
    case 0x40000000u: return "2.0";
    case 0xC0000000u: return "-2.0";
    default:          break;
  }
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0x7F800000u) {
    return "asfloat(" + HexU32(bits) + ")";
  }
  if (exp == 0 && mant != 0) {
    ctx.need_as_float_bits = true;
    return "asfloatbits(" + HexU32(bits) + ")";
  }
  float f = 0.0f;
  std::memcpy(&f, &bits, sizeof(float));
  char buf[32];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), f,
                                 std::chars_format::general, 9);
  if (ec != std::errc{}) {
    return "asfloat(" + HexU32(bits) + ")";
  }
  std::string s(buf, static_cast<size_t>(ptr - buf));
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
    s += ".0";
  }
  return s;
}

std::string FormatUint32(uint32_t bits) {
  if (bits <= 999999u) {
    char buf[16];
    auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf) - 1, bits);
    if (ec == std::errc{}) {
      *ptr++ = 'u';
      return std::string(buf, static_cast<size_t>(ptr - buf));
    }
  }
  return HexU32(bits);
}

std::string FormatSint32(uint32_t bits) {
  int32_t v = 0;
  std::memcpy(&v, &bits, sizeof(int32_t));
  if (v == INT32_MIN) return "asint(0x80000000u)";
  char buf[16];
  auto [ptr, ec] = std::to_chars(buf, buf + sizeof(buf), v);
  if (ec == std::errc{}) {
    return std::string(buf, static_cast<size_t>(ptr - buf));
  }
  return "0";
}

char LaneChar(uint8_t lane) {
  static constexpr char CHARS[4] = {'x', 'y', 'z', 'w'};
  return CHARS[lane & 3u];
}

std::string MaskSuffix(uint8_t mask) {
  char buf[4];
  size_t len = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0) buf[len++] = LaneChar(c);
  }
  return std::string(buf, len);
}

uint8_t MaskLaneCount(uint8_t mask) {
  uint8_t n = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    n += static_cast<uint8_t>((mask >> c) & 1u);
  }
  return n;
}

const char* ScalarTypeName(ValueType t) {
  switch (t) {
    case ValueType::UINT32:
      return "uint";
    case ValueType::SINT32:
      return "int";
    case ValueType::BOOL:
      return "bool";
    case ValueType::DOUBLE64:
      return "double";
    case ValueType::MIN16_FLOAT:
      return "min16float";
    case ValueType::MIN16_INT:
      return "min16int";
    case ValueType::MIN16_UINT:
      return "min16uint";
    case ValueType::FLOAT32:
    default:
      return "float";
  }
}

std::string VectorTypeName(ValueType t, uint8_t lanes) {
  std::string s = ScalarTypeName(t);
  if (lanes > 1) s.push_back(static_cast<char>('0' + lanes));
  return s;
}

const char* OutStructName(dxbc::ShaderStage stage) {
  switch (stage) {
    case dxbc::ShaderStage::VERTEX: return "VSOut";
    case dxbc::ShaderStage::Domain: return "DSOut";
    default:                        return "PSOut";
  }
}

ValueType BankToValueType(StorageBank b) {
  switch (b) {
    case StorageBank::UINT32:
      return ValueType::UINT32;
    case StorageBank::SINT32:
      return ValueType::SINT32;
    case StorageBank::BOOL:
      return ValueType::BOOL;
    case StorageBank::MIN16_FLOAT:
      return ValueType::MIN16_FLOAT;
    case StorageBank::MIN16_INT:
      return ValueType::MIN16_INT;
    case StorageBank::MIN16_UINT:
      return ValueType::MIN16_UINT;
    case StorageBank::FLOAT32:
    default:
      return ValueType::FLOAT32;
  }
}

std::string TempName(uint32_t reg, StorageBank bank) {
  char buf[24];
  buf[0] = 'r';
  auto [ptr, ec] = std::to_chars(buf + 1, buf + sizeof(buf) - 5, reg);
  if (ec != std::errc{}) return "r0";
  const char* suffix = "";
  size_t slen = 0;
  switch (bank) {
    case StorageBank::UINT32:
      suffix = "_u";
      slen = 2;
      break;
    case StorageBank::SINT32:
      suffix = "_i";
      slen = 2;
      break;
    case StorageBank::BOOL:
      suffix = "_b";
      slen = 2;
      break;
    case StorageBank::MIN16_FLOAT:
      suffix = "_f16";
      slen = 4;
      break;
    case StorageBank::MIN16_INT:
      suffix = "_i16";
      slen = 4;
      break;
    case StorageBank::MIN16_UINT:
      suffix = "_u16";
      slen = 4;
      break;
    case StorageBank::FLOAT32:
    default:                   break;
  }
  if (slen > 0) {
    std::memcpy(ptr, suffix, slen);
    ptr += slen;
  }
  return std::string(buf, static_cast<size_t>(ptr - buf));
}

std::string WrapParens(const TypedExpr& e) {
  if (e.is_atomic) return e.code;
  if (e.code.size() >= 2 && e.code.front() == '(' && e.code.back() == ')') {
    int depth = 0;
    bool wraps = true;
    for (size_t i = 0; i + 1 < e.code.size(); ++i) {
      if (e.code[i] == '(')
        ++depth;
      else if (e.code[i] == ')')
        --depth;
      if (depth == 0) {
        wraps = false;
        break;
      }
    }
    if (wraps) return e.code;
  }
  return "(" + e.code + ")";
}

std::string WrapForPrec(const TypedExpr& e, ExprPrec min_prec, Mode mode) {
  if (e.is_atomic) return e.code;
  if (mode == Mode::READABLE && e.prec >= min_prec) return e.code;
  return WrapParens(e);
}

std::string StripOuterBalancedParens(std::string s, Mode mode) {
  if (mode != Mode::READABLE) return s;
  while (s.size() >= 2 && s.front() == '(' && s.back() == ')') {
    int depth = 0;
    bool wraps = true;
    for (size_t i = 0; i + 1 < s.size(); ++i) {
      if (s[i] == '(')
        ++depth;
      else if (s[i] == ')')
        --depth;
      if (depth == 0) {
        wraps = false;
        break;
      }
    }
    if (!wraps) break;
    s = s.substr(1, s.size() - 2);
  }
  return s;
}

std::string StripTopLevelNegParens(const std::string& s, Mode mode) {
  if (mode != Mode::READABLE || s.size() <= 3 || s[0] != '(' || s[1] != '-' || s.back() != ')') {
    return s;
  }
  int depth = 0;
  for (size_t i = 0; i + 1 < s.size(); ++i) {
    if (s[i] == '(')
      ++depth;
    else if (s[i] == ')')
      --depth;
    if (depth == 0) return s;
    if (depth == 1 && i >= 2) {
      const char ch = s[i];
      if (ch == '+' || ch == '-' || ch == '*' || ch == '/' || ch == '%' || ch == '&' || ch == '|' || ch == '^' || ch == '?' || ch == '<' || ch == '>' || ch == '=' || ch == '!') {
        return s;
      }
    }
  }
  return s.substr(1, s.size() - 2);
}

std::string ForceVectorCode(const TypedExpr& e, uint8_t lanes) {
  if (lanes > 1 && e.is_immediate && e.code.find(',') == std::string::npos) {
    std::string out = VectorTypeName(e.type, lanes);
    out.push_back('(');
    for (uint8_t i = 0; i < lanes; ++i) {
      if (i > 0) out += ", ";
      out += e.code;
    }
    out.push_back(')');
    return out;
  }
  return e.code;
}

uint8_t FirstMaskLane(uint8_t mask) {
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0) return c;
  }
  return 0;
}

bool IsSplattedScalarOperand(const dxbc::Operand& op, uint8_t mask,
                             uint8_t& out_lane) {
  if (MaskLaneCount(mask) <= 1) return false;
  switch (op.type) {
    case dxbc::OperandType::TEMP:
    case dxbc::OperandType::INPUT:
    case dxbc::OperandType::CONSTANT_BUFFER:
    case dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER:
    case dxbc::OperandType::INDEXABLE_TEMP:
      break;
    default:
      return false;
  }
  bool first = true;
  uint8_t lane = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const uint8_t sl = op.SourceLane(c);
    if (first) {
      lane = sl;
      first = false;
    } else if (sl != lane) {
      return false;
    }
  }
  if (first) return false;
  out_lane = lane;
  return true;
}

namespace {

ValueType OperandNaturalIntType(const dxbc::Operand& op, uint32_t inst_idx,
                                uint32_t op_idx, uint8_t dst_lane,
                                EmitContext& ctx) {
  const uint8_t src_lane = op.SourceLane(dst_lane);
  switch (op.type) {
    case dxbc::OperandType::IMMEDIATE32:
      return op.imm32[src_lane] >= 0x80000000u ? ValueType::SINT32
                                               : ValueType::UNKNOWN;
    case dxbc::OperandType::TEMP: {
      const auto& pt = ctx.PhaseTypes();
      const int32_t fused_def = pt.GetFusedDefInst(inst_idx, op_idx, src_lane);
      if (fused_def >= 0) {
        const auto& fd = ctx.shader.phases[ctx.phase_idx].insts[fused_def];
        const uint8_t fd_lane = FirstMaskLane(fd.operands[0].write_mask & 0xFu);
        return BankToValueType(
            pt.GetDefBank(static_cast<uint32_t>(fused_def), 0, fd_lane));
      }
      return BankToValueType(pt.GetUseBank(inst_idx, op_idx, src_lane));
    }
    case dxbc::OperandType::CONSTANT_BUFFER: {
      const auto* cb = ctx.layout.FindCBuffer(op.Reg());
      const uint32_t idx_dim = ctx.shader.IsSm51() ? 2u : 1u;
      if (cb && cb->can_use_named_members && op.index_dims > idx_dim) {
        const auto& r_idx = op.indices[idx_dim];
        if (r_idx.rep == dxbc::IndexRep::IMM32 || r_idx.rep == dxbc::IndexRep::IMM64) {
          uint32_t elem_idx = 0;
          uint8_t local_lane = 0;
          const uint32_t byte_off =
              static_cast<uint32_t>(r_idx.imm) * 16u + static_cast<uint32_t>(src_lane) * 4u;
          if (const auto* nv = cb->FindNamedVarAt(byte_off, elem_idx, local_lane)) {
            return nv->type;
          }
        } else {
          const uint32_t base_row =
              (r_idx.rep == dxbc::IndexRep::RELATIVE)
                  ? 0u
                  : static_cast<uint32_t>(r_idx.imm);
          uint32_t elem_idx = 0;
          uint8_t local_lane = 0;
          if (const auto* nv =
                  cb->FindNamedVarAt(base_row * 16u, elem_idx, local_lane);
              nv && nv->array_len > 0 && nv->start_offset == base_row * 16u && src_lane < nv->cols) {
            return nv->type;
          }
        }
      }
      return ValueType::UNKNOWN;
    }
    case dxbc::OperandType::INPUT:
      if (const auto* f = ctx.sigs.FindInput(op.Reg(), src_lane)) {
        return f->type;
      }
      return ValueType::UNKNOWN;
    case dxbc::OperandType::INPUT_THREAD_ID:
    case dxbc::OperandType::INPUT_THREAD_GROUP_ID:
    case dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP:
    case dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED:
    case dxbc::OperandType::INPUT_COVERAGE_MASK:
    case dxbc::OperandType::INPUT_PRIMITIVE_ID:
    case dxbc::OperandType::INPUT_GS_INSTANCE_ID:
    case dxbc::OperandType::OUTPUT_CONTROL_POINT_ID:
    case dxbc::OperandType::INPUT_FORK_INSTANCE_ID:
    case dxbc::OperandType::INPUT_JOIN_INSTANCE_ID:
    case dxbc::OperandType::INNER_COVERAGE:
      return ValueType::UINT32;
    default:
      return ValueType::UNKNOWN;
  }
}

bool IsSmallNegIntImm(const dxbc::Operand& op, uint8_t mask,
                      uint32_t& out_bits) {
  if (op.type != dxbc::OperandType::IMMEDIATE32 || op.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  bool first = true;
  uint32_t ref = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const uint32_t b = op.imm32[op.SourceLane(c)];
    if (b < 0xFFFF0001u) return false;
    if (first) {
      ref = b;
      first = false;
    } else if (b != ref) {
      return false;
    }
  }
  if (first) return false;
  out_bits = ref;
  return true;
}

}  // namespace

bool ShouldUseUnsignedIntArith(const dxbc::Instruction& inst, uint32_t inst_idx,
                               uint32_t dst_slot, uint32_t src_a_idx,
                               uint32_t src_b_idx, uint8_t mask,
                               EmitContext& ctx, uint32_t src_c_idx,
                               bool allow_uint_dst_override) {
  if (ctx.mode != Mode::READABLE) return false;
  if (dst_slot >= inst.num_operands) return false;
  const auto& dst = inst.operands[dst_slot];
  if (dst.min_precision != dxbc::MinPrecision::DEFAULT) return false;

  // Destination natural type must be Uint32 on all active lanes unless the
  // caller is fusing directly into a Uint32 consumer.
  if (!allow_uint_dst_override) {
    if (dst.type == dxbc::OperandType::TEMP) {
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (ctx.PhaseTypes().GetDefBank(inst_idx, dst_slot, c) != StorageBank::UINT32) {
          return false;
        }
      }
    } else if (dst.type == dxbc::OperandType::OUTPUT) {
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        const auto* f = ctx.sigs.FindOutput(dst.Reg(), c);
        if (!f || f->type != ValueType::UINT32) return false;
      }
    } else {
      return false;
    }
  }

  // Require >=1 Uint32 operand and NO Sint32 (or negative immediate) operand,
  // except small negative immediate offsets on I_ADD / I_MAD's addend, and
  // at most one NEG modifier on I_ADD (unsigned mod-2^32 subtraction).
  bool saw_uint = false;
  uint32_t neg_count = 0;
  const uint32_t ops[3] = {src_a_idx, src_b_idx, src_c_idx};
  const uint32_t op_count = (src_c_idx != 0xFFFFFFFFu) ? 3u : 2u;
  for (uint32_t k = 0; k < op_count; ++k) {
    const uint32_t oi = ops[k];
    if (oi >= inst.num_operands) return false;
    const auto& op = inst.operands[oi];
    if (op.modifier != dxbc::OperandModifier::NONE) {
      if (inst.opcode == dxbc::Opcode::I_ADD && op.modifier == dxbc::OperandModifier::NEG && neg_count == 0) {
        ++neg_count;
      } else {
        return false;
      }
    }
    uint32_t dummy_neg = 0;
    const bool allow_small_neg =
        op.modifier == dxbc::OperandModifier::NONE && (inst.opcode == dxbc::Opcode::I_ADD || (inst.opcode == dxbc::Opcode::I_MAD && k == 2)) && IsSmallNegIntImm(op, mask, dummy_neg);
    if (allow_small_neg) continue;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      const ValueType nt = OperandNaturalIntType(op, inst_idx, oi, c, ctx);
      if (nt == ValueType::SINT32) return false;
      if (nt == ValueType::UINT32) saw_uint = true;
    }
  }
  return saw_uint;
}

bool ShouldUseUnsignedIntCompare(const dxbc::Instruction& inst,
                                 uint32_t inst_idx, uint32_t src_a_idx,
                                 uint32_t src_b_idx, uint8_t mask,
                                 EmitContext& ctx) {
  if (ctx.mode != Mode::READABLE) return false;
  if (inst.opcode != dxbc::Opcode::I_EQ && inst.opcode != dxbc::Opcode::I_NE) {
    return false;
  }
  if (src_a_idx >= inst.num_operands || src_b_idx >= inst.num_operands) {
    return false;
  }
  const auto& a = inst.operands[src_a_idx];
  const auto& b = inst.operands[src_b_idx];
  if (a.min_precision != dxbc::MinPrecision::DEFAULT || b.min_precision != dxbc::MinPrecision::DEFAULT || a.modifier != dxbc::OperandModifier::NONE || b.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  bool saw_uint = false;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const ValueType na = OperandNaturalIntType(a, inst_idx, src_a_idx, c, ctx);
    const ValueType nb = OperandNaturalIntType(b, inst_idx, src_b_idx, c, ctx);
    if (na == ValueType::SINT32 || nb == ValueType::SINT32) return false;
    if (na == ValueType::UINT32 || nb == ValueType::UINT32) saw_uint = true;
  }
  return saw_uint;
}

bool TryFormatNegatedFloatImmVec(const dxbc::Operand& op, uint8_t mask,
                                 EmitContext& ctx, std::string& out_pos) {
  if (ctx.mode != Mode::READABLE || op.type != dxbc::OperandType::IMMEDIATE32 || op.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  uint32_t pos_bits[4] = {};
  uint8_t count = 0;
  bool any_nonzero = false;
  bool all_same = true;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const uint32_t bits = op.imm32[op.SourceLane(c)];
    if ((bits & 0x80000000u) == 0u) return false;
    const uint32_t mag = bits & 0x7FFFFFFFu;
    if (mag > 0x7F800000u) return false;  // reject NaN
    if (mag != 0u) any_nonzero = true;
    if (count > 0 && mag != pos_bits[0]) all_same = false;
    pos_bits[count++] = mag;
  }
  if (count == 0 || !any_nonzero) return false;
  out_pos = FormatImmediateVec(pos_bits, all_same ? 1u : count, ValueType::FLOAT32, ctx);
  return true;
}

namespace {

bool SameOperandBaseForCmp(const dxbc::Operand& a, const dxbc::Operand& b,
                           uint8_t mask,
                           const std::vector<dxbc::Operand>& rel_ops) {
  if (a.type != b.type || a.index_dims != b.index_dims || a.non_uniform != b.non_uniform || a.min_precision != b.min_precision) {
    return false;
  }
  if (a.type == dxbc::OperandType::IMMEDIATE32 || a.type == dxbc::OperandType::Null || a.type == dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER) {
    return false;
  }
  for (uint8_t d = 0; d < a.index_dims && d < 3; ++d) {
    const auto& ia = a.indices[d];
    const auto& ib = b.indices[d];
    if (ia.rep != ib.rep || ia.imm != ib.imm) return false;
    if (ia.rep == dxbc::IndexRep::RELATIVE || ia.rep == dxbc::IndexRep::IMM32_PLUS_RELATIVE) {
      if (ia.rel_operand_idx < 0 || ib.rel_operand_idx < 0 || static_cast<size_t>(ia.rel_operand_idx) >= rel_ops.size() || static_cast<size_t>(ib.rel_operand_idx) >= rel_ops.size()) {
        return false;
      }
      const auto& ra = rel_ops[ia.rel_operand_idx];
      const auto& rb = rel_ops[ib.rel_operand_idx];
      if (ra.type != dxbc::OperandType::TEMP || rb.type != dxbc::OperandType::TEMP || ra.Reg() != rb.Reg() || ra.SourceLane(0) != rb.SourceLane(0)) {
        return false;
      }
    }
  }
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) != 0 && a.SourceLane(c) != b.SourceLane(c)) {
      return false;
    }
  }
  return true;
}

const char* FlipCompareOp(const char* op_str) {
  if (op_str[0] == '<' && op_str[1] == '\0') return ">";
  if (op_str[0] == '>' && op_str[1] == '\0') return "<";
  if (op_str[0] == '<' && op_str[1] == '=') return ">=";
  if (op_str[0] == '>' && op_str[1] == '=') return "<=";
  return op_str;
}

}  // namespace

std::string FormatComparisonPair(const dxbc::Operand& op_a,
                                 const dxbc::Operand& op_b,
                                 const TypedExpr& lhs, const TypedExpr& rhs,
                                 const char* op_str, ValueType cmp_type,
                                 uint8_t mask, const EmitContext& ctx) {
  const TypedExpr* a_ptr = &lhs;
  const TypedExpr* b_ptr = &rhs;
  std::string_view op(op_str);
  if (ctx.mode == Mode::READABLE) {
    // IEEE-754 exact sign tests: x >= -x <=> x >= 0.0, x < -x <=> x < 0.0, etc.
    if (cmp_type == ValueType::FLOAT32 && (op == ">=" || op == "<") && SameOperandBaseForCmp(op_a, op_b, mask, ctx.shader.relative_operands)) {
      if (op_a.modifier == dxbc::OperandModifier::NONE && op_b.modifier == dxbc::OperandModifier::NEG) {
        return StripTopLevelNegParens(WrapForPrec(lhs, ExprPrec::ADD_SUB, ctx.mode), ctx.mode) + " " + op_str + " 0.0";
      }
      if (op_a.modifier == dxbc::OperandModifier::NEG && op_b.modifier == dxbc::OperandModifier::NONE) {
        const char* flipped = (op == ">=") ? "<=" : ">";
        return StripTopLevelNegParens(WrapForPrec(rhs, ExprPrec::ADD_SUB, ctx.mode), ctx.mode) + " " + flipped + " 0.0";
      }
    }
    // IEEE-754 exact Yoda flip: imm op expr -> expr flipped_op imm.
    if (op_a.type == dxbc::OperandType::IMMEDIATE32 && op_b.type != dxbc::OperandType::IMMEDIATE32) {
      op_str = FlipCompareOp(op_str);
      a_ptr = &rhs;
      b_ptr = &lhs;
    }
  }
  return StripTopLevelNegParens(WrapForPrec(*a_ptr, ExprPrec::ADD_SUB, ctx.mode), ctx.mode) + " " + op_str + " " + StripTopLevelNegParens(WrapForPrec(*b_ptr, ExprPrec::ADD_SUB, ctx.mode), ctx.mode);
}

TypedExpr Coerce(const TypedExpr& expr, ValueType target, EmitContext& ctx,
                 bool safe_float_bits) {
  if (expr.type == target || target == ValueType::UNKNOWN) {
    return expr;
  }

  if (expr.is_immediate) {
    TypedExpr out;
    out.type = target;
    out.lanes = expr.lanes;
    out.is_immediate = true;
    std::memcpy(out.imm_bits, expr.imm_bits, sizeof(out.imm_bits));
    out.code = FormatImmediateVec(expr.imm_bits, expr.lanes, target, ctx);
    const bool is_min16_cast = (out.code.starts_with("(min16"));
    out.is_atomic = (!is_min16_cast && (out.code.empty() || out.code[0] != '-'));
    if (!out.is_atomic) out.prec = ExprPrec::UNARY;
    return out;
  }

  TypedExpr out;
  out.type = target;
  out.lanes = expr.lanes;
  out.is_atomic = true;

  const std::string inner = expr.code;
  if (target == ValueType::BOOL) {
    if (expr.type == ValueType::UINT32) {
      out.code = "(" + WrapParens(expr) + " != 0u)";
    } else if (expr.type == ValueType::SINT32) {
      out.code = "(" + WrapParens(expr) + " != 0)";
    } else {
      out.code = "(asuint(" + inner + ") != 0u)";
    }
    out.is_atomic = false;
    return out;
  }

  if (expr.type == ValueType::BOOL) {
    if (target == ValueType::UINT32) {
      out.code = "(" + WrapParens(expr) + " ? 0xffffffffu : 0u)";
    } else if (target == ValueType::SINT32) {
      out.code = "(" + WrapParens(expr) + " ? -1 : 0)";
    } else {
      out.code = "(" + WrapParens(expr) + " ? asfloat(0xffffffffu) : 0.0)";
    }
    out.is_atomic = false;
    return out;
  }

  auto is_min16 = [](ValueType t) {
    return t == ValueType::MIN16_FLOAT || t == ValueType::MIN16_INT || t == ValueType::MIN16_UINT;
  };
  if (is_min16(expr.type) || is_min16(target)) {
    auto emit_cast = [&](const TypedExpr& e, ValueType dst_t) -> std::string {
      if (ctx.mode == Mode::READABLE) {
        return "(" + VectorTypeName(dst_t, e.lanes) + ")" + WrapForPrec(e, ExprPrec::UNARY, ctx.mode);
      }
      return "((" + VectorTypeName(dst_t, e.lanes) + ")" + WrapParens(e) + ")";
    };
    if ((expr.type == ValueType::MIN16_FLOAT && target == ValueType::FLOAT32) || (expr.type == ValueType::FLOAT32 && target == ValueType::MIN16_FLOAT) || (expr.type == ValueType::MIN16_INT && target == ValueType::SINT32) || (expr.type == ValueType::SINT32 && target == ValueType::MIN16_INT) || (expr.type == ValueType::MIN16_UINT && target == ValueType::UINT32) || (expr.type == ValueType::UINT32 && target == ValueType::MIN16_UINT) || (expr.type == ValueType::MIN16_INT && target == ValueType::MIN16_UINT) || (expr.type == ValueType::MIN16_UINT && target == ValueType::MIN16_INT)) {
      out.code = emit_cast(expr, target);
      out.is_atomic = false;
      if (ctx.mode == Mode::READABLE) out.prec = ExprPrec::UNARY;
      return out;
    }
    TypedExpr wide = expr;
    if (expr.type == ValueType::MIN16_FLOAT) {
      wide.type = ValueType::FLOAT32;
      wide.code = "(" + VectorTypeName(ValueType::FLOAT32, expr.lanes) + ")" + WrapForPrec(expr, ExprPrec::UNARY, ctx.mode);
      wide.is_atomic = false;
      wide.prec = ExprPrec::UNARY;
    } else if (expr.type == ValueType::MIN16_INT) {
      wide.type = ValueType::SINT32;
      wide.code = "(" + VectorTypeName(ValueType::SINT32, expr.lanes) + ")" + WrapForPrec(expr, ExprPrec::UNARY, ctx.mode);
      wide.is_atomic = false;
      wide.prec = ExprPrec::UNARY;
    } else if (expr.type == ValueType::MIN16_UINT) {
      wide.type = ValueType::UINT32;
      wide.code = "(" + VectorTypeName(ValueType::UINT32, expr.lanes) + ")" + WrapForPrec(expr, ExprPrec::UNARY, ctx.mode);
      wide.is_atomic = false;
      wide.prec = ExprPrec::UNARY;
    }
    const ValueType wide_target =
        target == ValueType::MIN16_FLOAT  ? ValueType::FLOAT32
        : target == ValueType::MIN16_INT  ? ValueType::SINT32
        : target == ValueType::MIN16_UINT ? ValueType::UINT32
                                          : target;
    TypedExpr bits = Coerce(wide, wide_target, ctx, safe_float_bits);
    if (is_min16(target)) {
      bits.code = emit_cast(bits, target);
      bits.type = target;
      bits.is_atomic = false;
      if (ctx.mode == Mode::READABLE) bits.prec = ExprPrec::UNARY;
    }
    return bits;
  }

  if (target == ValueType::FLOAT32) {
    if (expr.type == ValueType::UINT32 || expr.type == ValueType::SINT32) {
      if (safe_float_bits) {
        ctx.need_as_float_bits = true;
        out.code = "asfloatbits(" + inner + ")";
      } else {
        out.code = "asfloat(" + inner + ")";
      }
      return out;
    }
  } else if (target == ValueType::UINT32) {
    if (expr.type == ValueType::SINT32 || expr.type == ValueType::FLOAT32) {
      out.code = "asuint(" + inner + ")";
      return out;
    }
  } else if (target == ValueType::SINT32) {
    if (expr.type == ValueType::UINT32 || expr.type == ValueType::FLOAT32) {
      out.code = "asint(" + inner + ")";
      return out;
    }
  }

  out.code = VectorTypeName(target, expr.lanes) + "(" + inner + ")";
  return out;
}

std::string ApplyModifier(const std::string& expr, dxbc::OperandModifier mod,
                          ValueType type, bool is_atomic) {
  if (mod == dxbc::OperandModifier::NONE) return expr;
  const std::string wrapped = is_atomic ? expr : ("(" + expr + ")");
  if (type == ValueType::SINT32 || type == ValueType::UINT32) {
    if (mod == dxbc::OperandModifier::NEG) return "(-" + wrapped + ")";
    return expr;
  }
  switch (mod) {
    case dxbc::OperandModifier::NEG:
      return "(-" + wrapped + ")";
    case dxbc::OperandModifier::ABS:
      return "abs(" + expr + ")";
    case dxbc::OperandModifier::ABS_NEG:
      return "(-abs(" + expr + "))";
    default:
      return expr;
  }
}

}  // namespace dxbc2hlsl::emit
