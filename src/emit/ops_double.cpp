// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string ReadDoublePair(const dxbc::Operand& op, uint8_t pair,
                           uint32_t instIdx, uint32_t opIdx,
                           EmitContext& ctx) {
  std::string expr;
  if (op.type == dxbc::OperandType::Immediate64) {
    const uint64_t bits = op.imm64[pair & 1u];
    const uint32_t lo = static_cast<uint32_t>(bits & 0xFFFFFFFFull);
    const uint32_t hi = static_cast<uint32_t>(bits >> 32);
    expr = "asdouble(" + FormatUint32(lo) + ", " + FormatUint32(hi) + ")";
  } else {
    dxbc::Operand rawOp = op;
    rawOp.modifier = dxbc::OperandModifier::None;
    const auto lo = ReadOperandLane(rawOp, static_cast<uint8_t>(pair * 2u),
                                    ValueType::Uint32, instIdx, opIdx, ctx);
    const auto hi = ReadOperandLane(rawOp, static_cast<uint8_t>(pair * 2u + 1u),
                                    ValueType::Uint32, instIdx, opIdx, ctx);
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

void EmitDoublePairsWrite(const dxbc::Operand& dst, bool doLo, bool doHi,
                          bool isPrecise, const std::string exprs[2],
                          uint32_t instIdx, uint8_t preciseMask,
                          EmitContext& ctx) {
  const std::string pfx = isPrecise ? "precise " : "";
  const uint8_t pairs = static_cast<uint8_t>((doLo ? 1 : 0) + (doHi ? 1 : 0));
  if (pairs == 0) return;

  ctx.Line("{");
  ctx.indent++;
  uint8_t p = 0;
  for (uint8_t slot = 0; slot < 2; ++slot) {
    if ((slot == 0 && !doLo) || (slot == 1 && !doHi)) continue;
    const std::string si = std::to_string(p);
    ctx.Line(pfx + "double _dr" + si + " = " + exprs[p] + ";");
    ctx.Line(pfx + "uint _dl" + si + ", _dh" + si + ";");
    ctx.Line("asuint(_dr" + si + ", _dl" + si + ", _dh" + si + ");");
    ++p;
  }
  if (pairs == 2) {
    WriteOperand(dst,
                 {"uint4(_dl0, _dh0, _dl1, _dh1)", ValueType::Uint32, 4, true,
                  false, {}, false},
                 instIdx, 0, false, preciseMask, ctx);
  } else {
    WriteOperand(
        dst, {"uint2(_dl0, _dh0)", ValueType::Uint32, 2, true, false, {}, false},
        instIdx, 0, false, preciseMask, ctx);
  }
  ctx.indent--;
  ctx.Line("}");
}

}  // namespace

bool EmitDoubleInst(const dxbc::Instruction& inst, uint32_t instIdx,
                    EmitContext& ctx) {
  using Op = dxbc::Opcode;
  const auto& dst = inst.operands[0];
  const uint8_t mask = dst.writeMask & 0xFu;
  const uint8_t count = MaskLaneCount(mask);
  const bool doLo = (mask & 0x3u) == 0x3u;
  const bool doHi = (mask & 0xCu) == 0xCu;
  const bool isPrecise = (inst.preciseMask != 0);

  switch (inst.opcode) {
    case Op::DAdd:
    case Op::DMul:
    case Op::DDiv:
    case Op::DMin:
    case Op::DMax: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !doLo) || (slot == 1 && !doHi)) continue;
        const std::string a = ReadDoublePair(inst.operands[1], slot, instIdx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], slot, instIdx, 2, ctx);
        if (inst.opcode == Op::DAdd)      exprs[p] = a + " + " + b;
        else if (inst.opcode == Op::DMul) exprs[p] = a + " * " + b;
        else if (inst.opcode == Op::DDiv) exprs[p] = a + " / " + b;
        else if (inst.opcode == Op::DMin) exprs[p] = "min(" + a + ", " + b + ")";
        else                              exprs[p] = "max(" + a + ", " + b + ")";
        ++p;
      }
      EmitDoublePairsWrite(dst, doLo, doHi, isPrecise, exprs, instIdx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DRcp: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !doLo) || (slot == 1 && !doHi)) continue;
        exprs[p++] = "rcp(" + ReadDoublePair(inst.operands[1], slot, instIdx, 1, ctx) + ")";
      }
      EmitDoublePairsWrite(dst, doLo, doHi, isPrecise, exprs, instIdx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DFma: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !doLo) || (slot == 1 && !doHi)) continue;
        const std::string a = ReadDoublePair(inst.operands[1], slot, instIdx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], slot, instIdx, 2, ctx);
        const std::string c = ReadDoublePair(inst.operands[3], slot, instIdx, 3, ctx);
        exprs[p++] = "fma(" + a + ", " + b + ", " + c + ")";
      }
      EmitDoublePairsWrite(dst, doLo, doHi, isPrecise, exprs, instIdx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DMov: {
      if (inst.operands[1].modifier == dxbc::OperandModifier::None &&
          inst.operands[1].type != dxbc::OperandType::Immediate64) {
        const auto src = ReadOperand(inst.operands[1], mask, ValueType::Uint32,
                                     instIdx, 1, ctx);
        WriteOperand(dst, src, instIdx, 0, false, inst.preciseMask, ctx);
        return true;
      }
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !doLo) || (slot == 1 && !doHi)) continue;
        exprs[p++] = ReadDoublePair(inst.operands[1], slot, instIdx, 1, ctx);
      }
      EmitDoublePairsWrite(dst, doLo, doHi, isPrecise, exprs, instIdx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DMovC: {
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !doLo) || (slot == 1 && !doHi)) continue;
        const uint8_t condLane = static_cast<uint8_t>(slot * 2u);
        const auto c = ReadOperandLane(inst.operands[1], condLane,
                                       ValueType::Bool, instIdx, 1, ctx);
        const std::string a = ReadDoublePair(inst.operands[2], slot, instIdx, 2, ctx);
        const std::string b = ReadDoublePair(inst.operands[3], slot, instIdx, 3, ctx);
        exprs[p++] = "(" + WrapParens(c) + " ? " + a + " : " + b + ")";
      }
      EmitDoublePairsWrite(dst, doLo, doHi, isPrecise, exprs, instIdx,
                           inst.preciseMask, ctx);
      return true;
    }

    case Op::DEq:
    case Op::DGe:
    case Op::DLt:
    case Op::DNe: {
      const char* opStr = "==";
      if (inst.opcode == Op::DGe)      opStr = ">=";
      else if (inst.opcode == Op::DLt) opStr = "<";
      else if (inst.opcode == Op::DNe) opStr = "!=";
      std::string expr =
          count == 1 ? "" : (VectorTypeName(ValueType::Bool, count) + "(");
      bool first = true;
      uint8_t pair = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const std::string a = ReadDoublePair(inst.operands[1], pair, instIdx, 1, ctx);
        const std::string b = ReadDoublePair(inst.operands[2], pair, instIdx, 2, ctx);
        expr += "(" + a + " " + opStr + " " + b + ")";
        ++pair;
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Bool, count, false, false, {}, false},
                   instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::DtoF:
    case Op::DtoI:
    case Op::DtoU: {
      const ValueType dstT = inst.opcode == Op::DtoF   ? ValueType::Float32
                             : inst.opcode == Op::DtoI ? ValueType::Sint32
                                                       : ValueType::Uint32;
      const char* castT = ScalarTypeName(dstT);
      std::string expr = count == 1 ? "" : (VectorTypeName(dstT, count) + "(");
      bool first = true;
      uint8_t pair = 0;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const std::string d = ReadDoublePair(inst.operands[1], pair, instIdx, 1, ctx);
        expr += "(" + std::string(castT) + ")" + d;
        ++pair;
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, dstT, count, true, false, {}, false}, instIdx, 0,
                   inst.saturate && dstT == ValueType::Float32,
                   inst.preciseMask, ctx);
      return true;
    }

    case Op::FtoD:
    case Op::ItoD:
    case Op::UtoD: {
      const ValueType srcT = inst.opcode == Op::FtoD   ? ValueType::Float32
                             : inst.opcode == Op::ItoD ? ValueType::Sint32
                                                       : ValueType::Uint32;
      std::string exprs[2];
      uint8_t p = 0;
      for (uint8_t slot = 0; slot < 2; ++slot) {
        if ((slot == 0 && !doLo) || (slot == 1 && !doHi)) continue;
        const auto s = ReadOperandLane(inst.operands[1], p, srcT, instIdx, 1, ctx);
        exprs[p++] = "(double)" + WrapParens(s);
      }
      EmitDoublePairsWrite(dst, doLo, doHi, isPrecise, exprs, instIdx,
                           inst.preciseMask, ctx);
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit
