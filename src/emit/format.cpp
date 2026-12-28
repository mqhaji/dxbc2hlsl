// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <charconv>
#include <climits>
#include <cstring>

namespace dxbc2hlsl::emit {

namespace {

std::string HexU32(uint32_t v) {
  char buf[16];
  buf[0] = '0';
  buf[1] = 'x';
  auto [ptr, ec] = std::to_chars(buf + 2, buf + sizeof(buf) - 1, v, 16);
  if (ec != std::errc{}) return "0x0u";
  *ptr++ = 'u';
  return std::string(buf, static_cast<size_t>(ptr - buf));
}

std::string FormatImmediateLane(uint32_t bits, ValueType target,
                                EmitContext& ctx) {
  switch (target) {
    case ValueType::Bool:
      return bits != 0 ? "true" : "false";
    case ValueType::Uint32:
      return FormatUint32(bits);
    case ValueType::Sint32:
      return FormatSint32(bits);
    case ValueType::Min16Float:
      return "(min16float)" + FormatFloat32(bits, ctx);
    case ValueType::Min16Int:
      return "(min16int)" + FormatSint32(bits);
    case ValueType::Min16Uint:
      return "(min16uint)" + FormatUint32(bits);
    case ValueType::Float32:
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
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0x7F800000u) {
    return "asfloat(" + HexU32(bits) + ")";
  }
  if (exp == 0 && mant != 0) {
    ctx.needAsFloatBits = true;
    return "asfloatbits(" + HexU32(bits) + ")";
  }
  if (bits == 0x00000000u) return "0.0";
  if (bits == 0x80000000u) return "-0.0";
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
  if (v == INT32_MIN) return "(-2147483647 - 1)";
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
    case ValueType::Uint32:
      return "uint";
    case ValueType::Sint32:
      return "int";
    case ValueType::Bool:
      return "bool";
    case ValueType::Double64:
      return "double";
    case ValueType::Min16Float:
      return "min16float";
    case ValueType::Min16Int:
      return "min16int";
    case ValueType::Min16Uint:
      return "min16uint";
    case ValueType::Float32:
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
    case dxbc::ShaderStage::Vertex: return "VSOut";
    case dxbc::ShaderStage::Domain: return "DSOut";
    default:                        return "PSOut";
  }
}

ValueType BankToValueType(StorageBank b) {
  switch (b) {
    case StorageBank::Uint32:
      return ValueType::Uint32;
    case StorageBank::Sint32:
      return ValueType::Sint32;
    case StorageBank::Bool:
      return ValueType::Bool;
    case StorageBank::Min16Float:
      return ValueType::Min16Float;
    case StorageBank::Min16Int:
      return ValueType::Min16Int;
    case StorageBank::Min16Uint:
      return ValueType::Min16Uint;
    case StorageBank::Float32:
    default:
      return ValueType::Float32;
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
    case StorageBank::Uint32:
      suffix = "_u";
      slen = 2;
      break;
    case StorageBank::Sint32:
      suffix = "_i";
      slen = 2;
      break;
    case StorageBank::Bool:
      suffix = "_b";
      slen = 2;
      break;
    case StorageBank::Min16Float:
      suffix = "_f16";
      slen = 4;
      break;
    case StorageBank::Min16Int:
      suffix = "_i16";
      slen = 4;
      break;
    case StorageBank::Min16Uint:
      suffix = "_u16";
      slen = 4;
      break;
    case StorageBank::Float32:
    default:                   break;
  }
  if (slen > 0) {
    std::memcpy(ptr, suffix, slen);
    ptr += slen;
  }
  return std::string(buf, static_cast<size_t>(ptr - buf));
}

std::string WrapParens(const TypedExpr& e) {
  if (e.isAtomic) return e.code;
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
  if (e.isAtomic) return e.code;
  if (mode == Mode::Readable && e.prec >= min_prec) return e.code;
  return WrapParens(e);
}

std::string StripOuterBalancedParens(std::string s, Mode mode) {
  if (mode != Mode::Readable) return s;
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
  if (mode != Mode::Readable || s.size() <= 3 || s[0] != '(' || s[1] != '-' || s.back() != ')') {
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
  if (lanes > 1 && e.isImmediate && e.code.find(',') == std::string::npos) {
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
    case dxbc::OperandType::Temp:
    case dxbc::OperandType::Input:
    case dxbc::OperandType::ConstantBuffer:
    case dxbc::OperandType::ImmediateConstantBuffer:
    case dxbc::OperandType::IndexableTemp:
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
    case dxbc::OperandType::Immediate32:
      return op.imm32[src_lane] >= 0x80000000u ? ValueType::Sint32
                                               : ValueType::Unknown;
    case dxbc::OperandType::Temp: {
      const auto& pt = ctx.PhaseTypes();
      const int32_t fused_def = pt.GetFusedDefInst(inst_idx, op_idx, src_lane);
      if (fused_def >= 0) {
        const auto& fd = ctx.shader.phases[ctx.phaseIdx].insts[fused_def];
        const uint8_t fd_lane = FirstMaskLane(fd.operands[0].writeMask & 0xFu);
        return BankToValueType(
            pt.GetDefBank(static_cast<uint32_t>(fused_def), 0, fd_lane));
      }
      return BankToValueType(pt.GetUseBank(inst_idx, op_idx, src_lane));
    }
    case dxbc::OperandType::ConstantBuffer: {
      const auto* cb = ctx.layout.FindCBuffer(op.Reg());
      const uint32_t idx_dim = ctx.shader.IsSm51() ? 2u : 1u;
      if (cb && cb->canUseNamedMembers && op.indexDims > idx_dim) {
        const auto& r_idx = op.indices[idx_dim];
        if (r_idx.rep == dxbc::IndexRep::Imm32 || r_idx.rep == dxbc::IndexRep::Imm64) {
          uint32_t elem_idx = 0;
          uint8_t local_lane = 0;
          const uint32_t byte_off =
              static_cast<uint32_t>(r_idx.imm) * 16u + static_cast<uint32_t>(src_lane) * 4u;
          if (const auto* nv = cb->FindNamedVarAt(byte_off, elem_idx, local_lane)) {
            return nv->type;
          }
        } else {
          const uint32_t base_row =
              (r_idx.rep == dxbc::IndexRep::Relative)
                  ? 0u
                  : static_cast<uint32_t>(r_idx.imm);
          uint32_t elem_idx = 0;
          uint8_t local_lane = 0;
          if (const auto* nv =
                  cb->FindNamedVarAt(base_row * 16u, elem_idx, local_lane);
              nv && nv->arrayLen > 0 && nv->startOffset == base_row * 16u && src_lane < nv->cols) {
            return nv->type;
          }
        }
      }
      return ValueType::Unknown;
    }
    case dxbc::OperandType::Input:
      if (const auto* f = ctx.sigs.FindInput(op.Reg(), src_lane)) {
        return f->type;
      }
      return ValueType::Unknown;
    case dxbc::OperandType::InputThreadId:
    case dxbc::OperandType::InputThreadGroupId:
    case dxbc::OperandType::InputThreadIdInGroup:
    case dxbc::OperandType::InputThreadIdInGroupFlattened:
    case dxbc::OperandType::InputCoverageMask:
    case dxbc::OperandType::InputPrimitiveId:
    case dxbc::OperandType::InputGsInstanceId:
    case dxbc::OperandType::OutputControlPointId:
    case dxbc::OperandType::InputForkInstanceId:
    case dxbc::OperandType::InputJoinInstanceId:
    case dxbc::OperandType::InnerCoverage:
      return ValueType::Uint32;
    default:
      return ValueType::Unknown;
  }
}

}  // namespace

bool ShouldUseUnsignedIntArith(const dxbc::Instruction& inst, uint32_t inst_idx,
                               uint32_t dst_slot, uint32_t src_a_idx,
                               uint32_t src_b_idx, uint8_t mask,
                               EmitContext& ctx) {
  if (ctx.mode != Mode::Readable) return false;
  if (dst_slot >= inst.numOperands) return false;
  const auto& dst = inst.operands[dst_slot];
  if (dst.minPrecision != dxbc::MinPrecision::Default) return false;

  // Destination natural type must be Uint32 on all active lanes.
  if (dst.type == dxbc::OperandType::Temp) {
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      if (ctx.PhaseTypes().GetDefBank(inst_idx, dst_slot, c) != StorageBank::Uint32) {
        return false;
      }
    }
  } else if (dst.type == dxbc::OperandType::Output) {
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      const auto* f = ctx.sigs.FindOutput(dst.Reg(), c);
      if (!f || f->type != ValueType::Uint32) return false;
    }
  } else {
    return false;
  }

  // Require >=1 Uint32 operand and NO Sint32 (or negative immediate) operand.
  bool saw_uint = false;
  for (uint32_t oi : {src_a_idx, src_b_idx}) {
    if (oi >= inst.numOperands) return false;
    const auto& op = inst.operands[oi];
    if (op.modifier != dxbc::OperandModifier::None) return false;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((mask & (1u << c)) == 0) continue;
      const ValueType nt = OperandNaturalIntType(op, inst_idx, oi, c, ctx);
      if (nt == ValueType::Sint32) return false;
      if (nt == ValueType::Uint32) saw_uint = true;
    }
  }
  return saw_uint;
}

TypedExpr Coerce(const TypedExpr& expr, ValueType target, EmitContext& ctx,
                 bool safe_float_bits) {
  if (expr.type == target || target == ValueType::Unknown) {
    return expr;
  }

  if (expr.isImmediate) {
    TypedExpr out;
    out.type = target;
    out.lanes = expr.lanes;
    out.isImmediate = true;
    std::memcpy(out.immBits, expr.immBits, sizeof(out.immBits));
    out.code = FormatImmediateVec(expr.immBits, expr.lanes, target, ctx);
    out.isAtomic = (out.code.empty() || out.code[0] != '-');
    return out;
  }

  TypedExpr out;
  out.type = target;
  out.lanes = expr.lanes;
  out.isAtomic = true;

  const std::string inner = expr.code;
  if (target == ValueType::Bool) {
    if (expr.type == ValueType::Uint32) {
      out.code = "(" + WrapParens(expr) + " != 0u)";
    } else if (expr.type == ValueType::Sint32) {
      out.code = "(" + WrapParens(expr) + " != 0)";
    } else {
      out.code = "(asuint(" + inner + ") != 0u)";
    }
    out.isAtomic = false;
    return out;
  }

  if (expr.type == ValueType::Bool) {
    if (target == ValueType::Uint32) {
      out.code = "(" + WrapParens(expr) + " ? 0xffffffffu : 0u)";
    } else if (target == ValueType::Sint32) {
      out.code = "(" + WrapParens(expr) + " ? -1 : 0)";
    } else {
      out.code = "(" + WrapParens(expr) + " ? asfloat(0xffffffffu) : 0.0)";
    }
    out.isAtomic = false;
    return out;
  }

  auto is_min16 = [](ValueType t) {
    return t == ValueType::Min16Float || t == ValueType::Min16Int || t == ValueType::Min16Uint;
  };
  if (is_min16(expr.type) || is_min16(target)) {
    if ((expr.type == ValueType::Min16Float && target == ValueType::Float32) || (expr.type == ValueType::Float32 && target == ValueType::Min16Float) || (expr.type == ValueType::Min16Int && target == ValueType::Sint32) || (expr.type == ValueType::Sint32 && target == ValueType::Min16Int) || (expr.type == ValueType::Min16Uint && target == ValueType::Uint32) || (expr.type == ValueType::Uint32 && target == ValueType::Min16Uint) || (expr.type == ValueType::Min16Int && target == ValueType::Min16Uint) || (expr.type == ValueType::Min16Uint && target == ValueType::Min16Int)) {
      out.code = "((" + VectorTypeName(target, expr.lanes) + ")" + WrapParens(expr) + ")";
      out.isAtomic = false;
      return out;
    }
    TypedExpr wide = expr;
    if (expr.type == ValueType::Min16Float) {
      wide.type = ValueType::Float32;
      wide.code = "(" + VectorTypeName(ValueType::Float32, expr.lanes) + ")" + WrapParens(expr);
      wide.isAtomic = false;
    } else if (expr.type == ValueType::Min16Int) {
      wide.type = ValueType::Sint32;
      wide.code = "(" + VectorTypeName(ValueType::Sint32, expr.lanes) + ")" + WrapParens(expr);
      wide.isAtomic = false;
    } else if (expr.type == ValueType::Min16Uint) {
      wide.type = ValueType::Uint32;
      wide.code = "(" + VectorTypeName(ValueType::Uint32, expr.lanes) + ")" + WrapParens(expr);
      wide.isAtomic = false;
    }
    const ValueType wide_target =
        target == ValueType::Min16Float  ? ValueType::Float32
        : target == ValueType::Min16Int  ? ValueType::Sint32
        : target == ValueType::Min16Uint ? ValueType::Uint32
                                         : target;
    TypedExpr bits = Coerce(wide, wide_target, ctx, safe_float_bits);
    if (is_min16(target)) {
      bits.code = "((" + VectorTypeName(target, expr.lanes) + ")" + WrapParens(bits) + ")";
      bits.type = target;
      bits.isAtomic = false;
    }
    return bits;
  }

  if (target == ValueType::Float32) {
    if (expr.type == ValueType::Uint32 || expr.type == ValueType::Sint32) {
      if (safe_float_bits) {
        ctx.needAsFloatBits = true;
        out.code = "asfloatbits(" + inner + ")";
      } else {
        out.code = "asfloat(" + inner + ")";
      }
      return out;
    }
  } else if (target == ValueType::Uint32) {
    if (expr.type == ValueType::Sint32 || expr.type == ValueType::Float32) {
      out.code = "asuint(" + inner + ")";
      return out;
    }
  } else if (target == ValueType::Sint32) {
    if (expr.type == ValueType::Uint32 || expr.type == ValueType::Float32) {
      out.code = "asint(" + inner + ")";
      return out;
    }
  }

  out.code = VectorTypeName(target, expr.lanes) + "(" + inner + ")";
  return out;
}

std::string ApplyModifier(const std::string& expr, dxbc::OperandModifier mod,
                          ValueType type, bool is_atomic) {
  if (mod == dxbc::OperandModifier::None) return expr;
  const std::string wrapped = is_atomic ? expr : ("(" + expr + ")");
  if (type == ValueType::Sint32 || type == ValueType::Uint32) {
    if (mod == dxbc::OperandModifier::Neg) return "(-" + wrapped + ")";
    return expr;
  }
  switch (mod) {
    case dxbc::OperandModifier::Neg:
      return "(-" + wrapped + ")";
    case dxbc::OperandModifier::Abs:
      return "abs(" + expr + ")";
    case dxbc::OperandModifier::AbsNeg:
      return "(-abs(" + expr + "))";
    default:
      return expr;
  }
}

}  // namespace dxbc2hlsl::emit
