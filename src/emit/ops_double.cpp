// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string ReadDoublePair(const dxbc::Operand& op, uint8_t pair,
                           uint32_t inst_idx, uint32_t op_idx,
                           EmitContext& ctx) {
  std::string expr;
  if (op.type == dxbc::OperandType::Immediate64) {
    const uint64_t bits = op.imm64[pair & 1u];
    const uint32_t lo = static_cast<uint32_t>(bits & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(bits >> 32);
    expr = "asdouble(" + FormatUint32(lo) + ", " + FormatUint32(hi) + ")";
  } else {
    dxbc::Operand raw_op = op;
    raw_op.modifier = dxbc::OperandModifier::None;
    const auto lo = ReadOperandLane(raw_op, static_cast<uint8_t>(pair * 2u),
                                    ValueType::Uint32, inst_idx, op_idx, ctx);
    const auto hi = ReadOperandLane(raw_op, static_cast<uint8_t>(pair * 2u + 1u),
                                    ValueType::Uint32, inst_idx, op_idx, ctx);
    expr = "asdouble(" + lo.code + ", " + hi.code + ")";
  }
  switch (op.modifier) {
    case dxbc::OperandModifier::Neg:
      return "(-" + expr + ")";
    case dxbc::OperandModifier::Abs:
      return "abs(" + expr + ")";
    case dxbc::OperandModifier::AbsNeg:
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
    ctx.Line(pfx + "double _dr" + si + " = " + exprs[p] + ";");
    ctx.Line(pfx + "uint _dl" + si + ", _dh" + si + ";");
    ctx.Line("asuint(_dr" + si + ", _dl" + si + ", _dh" + si + ");");
    ++p;
  }
  if (pairs == 2) {
    WriteOperand(dst,
                 {"uint4(_dl0, _dh0, _dl1, _dh1)", ValueType::Uint32, 4, true, false, {}, false},
                 inst_idx, 0, false, precise_mask, ctx);
  } else {
    WriteOperand(
        dst, {"uint2(_dl0, _dh0)", ValueType::Uint32, 2, true, false, {}, false},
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
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const bool do_lo = (mask & 0x3u) == 0x3u;
  const bool do_hi = (mask & 0xCu) == 0xCu;
  const bool is_precise = (inst.preciseMask != 0);

  switch (inst.opcode) {
    case Op::DAdd:
    case Op::DMul:
    case Op::DDiv:
    case Op::DMin:
    case Op::DMax: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        const std::string a = ReadDoublePair(inst.operands[1], slot, inst_idx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], slot, inst_idx, 2, ctx);
        if (inst.opcode == Op::DAdd)
          exprs[p] = a + " + " + b;
        else if (inst.opcode == Op::DMul)
          exprs[p] = a + " * " + b;
        else if (inst.opcode == Op::DDiv)
          exprs[p] = a + " / " + b;
        else if (inst.opcode == Op::DMin)
          exprs[p] = "min(" + a + ", " + b + ")";
        else
          exprs[p] = "max(" + a + ", " + b + ")";
        ++p;
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DRcp: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        exprs[p++] = "rcp(" + ReadDoublePair(inst.operands[1], slot, inst_idx, 1, ctx) + ")";
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DFma: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        const std::string a = ReadDoublePair(inst.operands[1], slot, inst_idx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], slot, inst_idx, 2, ctx);
        const std::string c = ReadDoublePair(inst.operands[3], slot, inst_idx, 3, ctx);
        exprs[p++] = "fma(" + a + ", " + b + ", " + c + ")";
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DMov: {
      if (inst.operands[1].modifier == dxbc::OperandModifier::None && inst.operands[1].type != dxbc::OperandType::Immediate64) {
        const auto src = ReadOperand(inst.operands[1], mask, ValueType::Uint32,
                                     inst_idx, 1, ctx);
        WriteOperand(dst, src, inst_idx, 0, false, inst.preciseMask, ctx);
        return true;
      }
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        exprs[p++] = ReadDoublePair(inst.operands[1], slot, inst_idx, 1, ctx);
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DMovC: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        const uint8_t cond_lane = static_cast<uint8_t>(slot * 2u);
        const auto c = ReadOperandLane(inst.operands[1], cond_lane,
                                       ValueType::Bool, inst_idx, 1, ctx);
        const std::string a = ReadDoublePair(inst.operands[2], slot, inst_idx, 2, ctx);
        const std::string b = ReadDoublePair(inst.operands[3], slot, inst_idx, 3, ctx);
        exprs[p++] = "(" + WrapParens(c) + " ? " + a + " : " + b + ")";
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DEq:
    case Op::DGe:
    case Op::DLt:
    case Op::DNe: {
      const char* op_str = "==";
      if (inst.opcode == Op::DGe)
        op_str = ">=";
      else if (inst.opcode == Op::DLt)
        op_str = "<";
      else if (inst.opcode == Op::DNe)
        op_str = "!=";
      std::string expr =
          count == 1 ? "" : (VectorTypeName(ValueType::Bool, count) + "(");
      bool first = true;
      uint8_t pair = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const std::string a = ReadDoublePair(inst.operands[1], pair, inst_idx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], pair, inst_idx, 2, ctx);
        expr += "(" + a + " " + op_str + " " + b + ")";
        ++pair;
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Bool, count, false, false, {}, false},
                   inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::DtoF:
    case Op::DtoI:
    case Op::DtoU: {
      const ValueType dst_t = inst.opcode == Op::DtoF   ? ValueType::Float32
                              : inst.opcode == Op::DtoI ? ValueType::Sint32
                                                        : ValueType::Uint32;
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
      WriteOperand(dst, {expr, dst_t, count, true, false, {}, false}, inst_idx, 0,
                   inst.saturate && dst_t == ValueType::Float32,
                   inst.preciseMask, ctx);
      return true;
    }

    case Op::FtoD:
    case Op::ItoD:
    case Op::UtoD: {
      const ValueType src_t = inst.opcode == Op::FtoD   ? ValueType::Float32
                              : inst.opcode == Op::ItoD ? ValueType::Sint32
                                                        : ValueType::Uint32;
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !do_lo) || (slot == 1 && !do_hi)) continue;
        const auto s = ReadOperandLane(inst.operands[1], p, src_t, inst_idx, 1, ctx);
        exprs[p++] = "(double)" + WrapParens(s);
      }
      EmitDoublePairsWrite(dst, do_lo, do_hi, is_precise, exprs, inst_idx,
                           inst.preciseMask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit
