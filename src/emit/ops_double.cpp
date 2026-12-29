// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string ReadDoublePair(const dxbc::Operand& op, uint8_t pair,
                           uint32_t inst_idx, uint32_t op_idx,
                           EmitContext& ctx) {
  std::string expr;
  if (op.type == dxbc::OperandType::IMMEDIATE64) {
    const uint64_t bits = op.imm64[pair & 1u];
    const uint32_t lo = static_cast<uint32_t>(bits & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(bits >> 32);
    expr = "asdouble(" + FormatUint32(lo) + ", " + FormatUint32(hi) + ")";
  } else {
    dxbc::Operand raw_op = op;
    raw_op.modifier = dxbc::OperandModifier::NONE;
    const auto lo = ReadOperandLane(raw_op, static_cast<uint8_t>(pair * 2u),
                                    ValueType::UINT32, inst_idx, op_idx, ctx);
    const auto hi = ReadOperandLane(raw_op, static_cast<uint8_t>(pair * 2u + 1u),
                                    ValueType::UINT32, inst_idx, op_idx, ctx);
    expr = "asdouble(" + lo.code + ", " + hi.code + ")";
  }
  switch (op.modifier) {
    case dxbc::OperandModifier::NEG:
      return "(-" + expr + ")";
    case dxbc::OperandModifier::ABS:
      return "abs(" + expr + ")";
    case dxbc::OperandModifier::ABS_NEG:
      return "(-abs(" + expr + "))";
    default:
      return expr;
  }
}

void EmitDoublePairsWrite(const dxbc::Operand& dst, bool do_lo, bool do_hi,
                          bool is_precise, const std::string exprs[2],
                          uint32_t inst_idx, uint8_t precise_mask,
                          EmitContext& ctx) {
  const std::string pfx = is_precise ? "precise " : "";
  const uint8_t pairs = static_cast<uint8_t>((do_lo ? 1 : 0) + (do_hi ? 1 : 0));
  if (pairs == 0) return;

  ctx.Line("{");
  ctx.indent++;
  uint8_t p = 0;
  for (uint8_t slot = 0; slot < 2; ++slot) {
    if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
    const std::string si = std::to_string(p);
    std::string line;
    line += pfx;
    line += "double _dr";
    line += si;
    line += " = ";
    line += exprs[p];
    line.push_back(';');
    ctx.Line(line);
    line.clear();
    line += pfx;
    line += "uint _dl";
    line += si;
    line += ", _dh";
    line += si;
    line.push_back(';');
    ctx.Line(line);
    line.clear();
    line += "asuint(_dr";
    line += si;
    line += ", _dl";
    line += si;
    line += ", _dh";
    line += si;
    line += ");";
    ctx.Line(line);
    ++p;
  }
  if (pairs == 2) {
    WriteOperand(dst,
                 {"uint4(_dl0, _dh0, _dl1, _dh1)", ValueType::UINT32, 4, true, false, {}},
                 inst_idx, 0, false, precise_mask, ctx);
  } else {
    WriteOperand(
        dst, {"uint2(_dl0, _dh0)", ValueType::UINT32, 2, true, false, {}},
        inst_idx, 0, false, precise_mask, ctx);
  }
  ctx.indent--;
  ctx.Line("}");
}

}  // namespace

bool EmitDoubleInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                    EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.write_mask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const bool do_lo = (mask & 0x3u) == 0x3u;
  const bool do_hi = (mask & 0xCu) == 0xCu;
  const bool is_precise = (inst.precise_mask != 0);

  switch (inst.opcode) {
    case Op::D_ADD:
    case Op::D_MUL:
    case Op::D_DIV:
    case Op::D_MIN:
    case Op::D_MAX: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        const std::string a = ReadDoublePair(inst.operands[1], slot, inst_idx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], slot, inst_idx, 2, ctx);
        std::string& ex = exprs[p];
        ex.clear();
        if (inst.opcode == Op::D_ADD) {
          ex += a;
          ex += " + ";
          ex += b;
        } else if (inst.opcode == Op::D_MUL) {
          ex += a;
          ex += " * ";
          ex += b;
        } else if (inst.opcode == Op::D_DIV) {
          ex += a;
          ex += " / ";
          ex += b;
        } else if (inst.opcode == Op::D_MIN) {
          ex += "min(";
          ex += a;
          ex += ", ";
          ex += b;
          ex.push_back(')');
        } else {
          ex += "max(";
          ex += a;
          ex += ", ";
          ex += b;
          ex.push_back(')');
        }
        ++p;
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.precise_mask, ctx);
      return true;
    }

    case Op::D_RCP: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        exprs[p++] = "rcp(" + ReadDoublePair(inst.operands[1], slot, inst_idx, 1, ctx) + ")";
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.precise_mask, ctx);
      return true;
    }

    case Op::D_FMA: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        const std::string a = ReadDoublePair(inst.operands[1], slot, inst_idx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], slot, inst_idx, 2, ctx);
        const std::string c = ReadDoublePair(inst.operands[3], slot, inst_idx, 3, ctx);
        std::string& ex = exprs[p++];
        ex = "fma(";
        ex += a;
        ex += ", ";
        ex += b;
        ex += ", ";
        ex += c;
        ex.push_back(')');
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.precise_mask, ctx);
      return true;
    }

    case Op::D_MOV: {
      if (inst.operands[1].modifier == dxbc::OperandModifier::NONE && inst.operands[1].type != dxbc::OperandType::IMMEDIATE64) {
        const auto src = ReadOperand(inst.operands[1], mask, ValueType::UINT32,
                                     inst_idx, 1, ctx);
        WriteOperand(dst, src, inst_idx, 0, false, inst.precise_mask, ctx);
        return true;
      }
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        exprs[p++] = ReadDoublePair(inst.operands[1], slot, inst_idx, 1, ctx);
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.precise_mask, ctx);
      return true;
    }

    case Op::D_MOV_C: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        const uint8_t cond_lane = slot;
        const auto c = ReadOperandLane(inst.operands[1], cond_lane,
                                       ValueType::BOOL, inst_idx, 1, ctx);
        const std::string a = ReadDoublePair(inst.operands[2], slot, inst_idx, 2, ctx);
        const std::string b = ReadDoublePair(inst.operands[3], slot, inst_idx, 3, ctx);
        std::string& ex = exprs[p++];
        ex = "(";
        ex += WrapParens(c);
        ex += " ? ";
        ex += a;
        ex += " : ";
        ex += b;
        ex.push_back(')');
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.precise_mask, ctx);
      return true;
    }

    case Op::D_EQ:
    case Op::D_GE:
    case Op::D_LT:
    case Op::D_NE: {
      const char* op_str = "==";
      if (inst.opcode == Op::D_GE)
        op_str = ">=";
      else if (inst.opcode == Op::D_LT)
        op_str = "<";
      else if (inst.opcode == Op::D_NE)
        op_str = "!=";
      std::string expr =
          count == 1 ? "" : (VectorTypeName(ValueType::BOOL, count) + "(");
      bool first = true;
      uint8_t pair = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const std::string a = ReadDoublePair(inst.operands[1], pair, inst_idx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], pair, inst_idx, 2, ctx);
        expr.push_back('(');
        expr += a;
        expr.push_back(' ');
        expr += op_str;
        expr.push_back(' ');
        expr += b;
        expr.push_back(')');
        ++pair;
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::BOOL, count, false, false, {}},
                   inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }

    case Op::DTO_F:
    case Op::DTO_I:
    case Op::DTO_U: {
      const ValueType dst_t = inst.opcode == Op::DTO_F   ? ValueType::FLOAT32
                              : inst.opcode == Op::DTO_I ? ValueType::SINT32
                                                         : ValueType::UINT32;
      const char* cast_t = ScalarTypeName(dst_t);
      std::string expr = count == 1 ? "" : (VectorTypeName(dst_t, count) + "(");
      bool first = true;
      uint8_t pair = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const std::string d = ReadDoublePair(inst.operands[1], pair, inst_idx, 1, ctx);
        expr += "(" + std::string(cast_t) + ")" + d;
        ++pair;
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, dst_t, count, true, false, {}}, inst_idx, 0,
                   inst.saturate && dst_t == ValueType::FLOAT32,
                   inst.precise_mask, ctx);
      return true;
    }

    case Op::FTO_D:
    case Op::ITO_D:
    case Op::UTO_D: {
      const ValueType src_t = inst.opcode == Op::FTO_D   ? ValueType::FLOAT32
                              : inst.opcode == Op::ITO_D ? ValueType::SINT32
                                                         : ValueType::UINT32;
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        const auto s = ReadOperandLane(inst.operands[1], p, src_t, inst_idx, 1, ctx);
        exprs[p++] = "(double)" + WrapParens(s);
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.precise_mask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit
