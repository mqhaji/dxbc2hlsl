// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string UavName(const dxbc::Operand& op, uint32_t instIdx, uint32_t opIdx,
                    EmitContext& ctx) {
  if (const auto* u = ctx.layout.FindUav(op.Reg())) {
    return FormatResourceAccess(u->name, op, u->bindSlot, u->upperBound,
                                instIdx, opIdx, ctx);
  }
  return "u" + std::to_string(op.Reg());
}

std::string SrvName(const dxbc::Operand& op, uint32_t instIdx, uint32_t opIdx,
                    EmitContext& ctx) {
  if (const auto* s = ctx.layout.FindSrv(op.Reg())) {
    return FormatResourceAccess(s->name, op, s->bindSlot, s->upperBound,
                                instIdx, opIdx, ctx);
  }
  return "t" + std::to_string(op.Reg());
}

std::string TgsmName(const dxbc::Operand& op, EmitContext& ctx) {
  if (const auto* g = ctx.layout.FindTgsm(op.Reg())) return g->name;
  return "g" + std::to_string(op.Reg());
}

std::string ResOrUavName(const dxbc::Operand& op, uint32_t instIdx,
                         uint32_t opIdx, EmitContext& ctx) {
  if (op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
    return TgsmName(op, ctx);
  }
  if (op.type == dxbc::OperandType::UnorderedAccessView) {
    return UavName(op, instIdx, opIdx, ctx);
  }
  return SrvName(op, instIdx, opIdx, ctx);
}

std::string FormatDwordIndex(const TypedExpr& byteOff, uint32_t laneOff,
                             Mode mode) {
  if (mode == Mode::Readable && byteOff.isImmediate && byteOff.lanes == 1 &&
      (byteOff.immBits[0] % 4u) == 0u) {
    return std::to_string((byteOff.immBits[0] >> 2) + laneOff) + "u";
  }
  const std::string base =
      byteOff.isAtomic ? (byteOff.code + " >> 2") : ("(" + byteOff.code + ") >> 2");
  if (laneOff == 0u) return base;
  return "(" + base + ") + " + std::to_string(laneOff) + "u";
}

std::string LoadSuffix(uint8_t count) {
  return count <= 1 ? "" : std::to_string(count);
}

bool SlotIsSigned(const std::vector<bool>& slots, uint32_t slot) {
  return slot < slots.size() && slots[slot];
}

std::string UavCoordExpr(const dxbc::Operand& addrOp, uint32_t instIdx,
                         uint32_t opIdx, const analysis::UavLayout* uav,
                         EmitContext& ctx) {
  uint8_t lanes = 2;
  if (uav) {
    switch (uav->dim) {
      case dxbc::ResourceDim::Buffer:
      case dxbc::ResourceDim::Texture1D:
        lanes = 1;
        break;
      case dxbc::ResourceDim::Texture1DArray:
      case dxbc::ResourceDim::Texture2D:
        lanes = 2;
        break;
      case dxbc::ResourceDim::Texture2DArray:
      case dxbc::ResourceDim::Texture3D:
        lanes = 3;
        break;
      default:
        lanes = 2;
        break;
    }
  }
  const uint8_t mask = static_cast<uint8_t>((1u << lanes) - 1u);
  const auto expr =
      ReadOperand(addrOp, mask, ValueType::Uint32, instIdx, opIdx, ctx);
  return StripTopLevelNegParens(ForceVectorCode(expr, lanes), ctx.mode);
}

bool IsTypedFieldStruct(const dxbc::Operand& op, EmitContext& ctx,
                        const std::vector<bool>*& outSlots,
                        bool& outRawMixed) {
  outSlots = nullptr;
  outRawMixed = false;
  if (op.type == dxbc::OperandType::UnorderedAccessView) {
    if (const auto* u = ctx.layout.FindUav(op.Reg())) {
      if (u->isStructured && u->hasSignedAtomic) {
        outSlots = &u->signedDwordSlots;
        return true;
      }
    }
  } else if (op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
    if (const auto* g = ctx.layout.FindTgsm(op.Reg())) {
      if (g->mode == analysis::TgsmMode::StructTypedFields) {
        outSlots = &g->signedDwordSlots;
        return true;
      }
      if (g->mode == analysis::TgsmMode::RawMixedStruct) {
        outSlots = &g->signedDwordSlots;
        outRawMixed = true;
        return true;
      }
    }
  }
  return false;
}

std::string FormatAtomicTarget(const dxbc::Operand& dstOp,
                               const dxbc::Operand& addrOp, uint32_t instIdx,
                               uint32_t resOpIdx, uint32_t addrOpIdx,
                               EmitContext& ctx, bool& outIsSignedTarget,
                               bool& outIsRawUav) {
  outIsSignedTarget = false;
  outIsRawUav = false;
  const std::string name = ResOrUavName(dstOp, instIdx, resOpIdx, ctx);

  if (dstOp.type == dxbc::OperandType::ThreadGroupSharedMemory) {
    const auto* g = ctx.layout.FindTgsm(dstOp.Reg());
    if (!g) return name + "[0]";
    if (g->mode == analysis::TgsmMode::StructTypedFields) {
      const auto idx =
          ReadOperandLane(addrOp, 0, ValueType::Uint32, instIdx, addrOpIdx, ctx);
      uint32_t byteOff = 0;
      ctx.layout.TryGetConstAddrOffset(ctx.phaseIdx, instIdx, addrOpIdx, 1, byteOff);
      const uint32_t slot = byteOff / 4u;
      outIsSignedTarget = SlotIsSigned(g->signedDwordSlots, slot);
      return name + "[" + idx.code + "].f" + std::to_string(slot);
    }
    if (g->mode == analysis::TgsmMode::StructUintArray) {
      const auto idx =
          ReadOperandLane(addrOp, 0, ValueType::Uint32, instIdx, addrOpIdx, ctx);
      const auto off =
          ReadOperandLane(addrOp, 1, ValueType::Uint32, instIdx, addrOpIdx, ctx);
      return name + "[" + idx.code + "].d[" + FormatDwordIndex(off, 0, ctx.mode) + "]";
    }
    if (g->mode == analysis::TgsmMode::RawMixedStruct) {
      uint32_t byteOff = 0;
      ctx.layout.TryGetConstAddrOffset(ctx.phaseIdx, instIdx, addrOpIdx, 0, byteOff);
      const uint32_t slot = byteOff / 4u;
      outIsSignedTarget = SlotIsSigned(g->signedDwordSlots, slot);
      return name + ".f" + std::to_string(slot);
    }
    if (g->mode == analysis::TgsmMode::RawSintArray) {
      outIsSignedTarget = true;
    }
    const auto addr =
        ReadOperandLane(addrOp, 0, ValueType::Uint32, instIdx, addrOpIdx, ctx);
    return name + "[" + FormatDwordIndex(addr, 0, ctx.mode) + "]";
  }

  if (const auto* uav = ctx.layout.FindUav(dstOp.Reg())) {
    if (uav->isRaw) {
      outIsRawUav = true;
      return name;
    }
    if (uav->isStructured) {
      const auto idx =
          ReadOperandLane(addrOp, 0, ValueType::Uint32, instIdx, addrOpIdx, ctx);
      if (uav->hasSignedAtomic) {
        uint32_t byteOff = 0;
        ctx.layout.TryGetConstAddrOffset(ctx.phaseIdx, instIdx, addrOpIdx, 1, byteOff);
        const uint32_t slot = byteOff / 4u;
        outIsSignedTarget = SlotIsSigned(uav->signedDwordSlots, slot);
        return name + "[" + idx.code + "].f" + std::to_string(slot);
      }
      const auto off =
          ReadOperandLane(addrOp, 1, ValueType::Uint32, instIdx, addrOpIdx, ctx);
      return name + "[" + idx.code + "].d[" + FormatDwordIndex(off, 0, ctx.mode) + "]";
    }
    outIsSignedTarget = (uav->hasSignedAtomic ||
                         uav->returnType == dxbc::ReturnType::Sint);
    return name + "[" + UavCoordExpr(addrOp, instIdx, addrOpIdx, uav, ctx) + "]";
  }
  return name + "[0]";
}

void GetAtomicInfo(dxbc::Opcode op, const char*& fn, bool& isSigned,
                   bool& isImm, bool& isCmp, bool& isExch) {
  using Op = dxbc::Opcode;
  isSigned = false;
  isImm = false;
  isCmp = false;
  isExch = false;
  fn = "InterlockedAdd";
  switch (op) {
    case Op::AtomicIAdd: fn = "InterlockedAdd"; break;
    case Op::AtomicAnd:  fn = "InterlockedAnd"; break;
    case Op::AtomicOr:   fn = "InterlockedOr"; break;
    case Op::AtomicXor:  fn = "InterlockedXor"; break;
    case Op::AtomicUMax: fn = "InterlockedMax"; break;
    case Op::AtomicUMin: fn = "InterlockedMin"; break;
    case Op::AtomicIMax: fn = "InterlockedMax"; isSigned = true; break;
    case Op::AtomicIMin: fn = "InterlockedMin"; isSigned = true; break;
    case Op::AtomicCmpStore: fn = "InterlockedCompareStore"; isCmp = true; break;
    case Op::ImmAtomicIAdd: fn = "InterlockedAdd"; isImm = true; break;
    case Op::ImmAtomicAnd:  fn = "InterlockedAnd"; isImm = true; break;
    case Op::ImmAtomicOr:   fn = "InterlockedOr"; isImm = true; break;
    case Op::ImmAtomicXor:  fn = "InterlockedXor"; isImm = true; break;
    case Op::ImmAtomicExch: fn = "InterlockedExchange"; isImm = true; isExch = true; break;
    case Op::ImmAtomicCmpExch: fn = "InterlockedCompareExchange"; isImm = true; isCmp = true; break;
    case Op::ImmAtomicUMax: fn = "InterlockedMax"; isImm = true; break;
    case Op::ImmAtomicUMin: fn = "InterlockedMin"; isImm = true; break;
    case Op::ImmAtomicIMax: fn = "InterlockedMax"; isImm = true; isSigned = true; break;
    case Op::ImmAtomicIMin: fn = "InterlockedMin"; isImm = true; isSigned = true; break;
    default: break;
  }
}

}  // namespace

bool EmitMemInst(const dxbc::Instruction& inst, uint32_t instIdx,
                 EmitContext& ctx) {
  using Op = dxbc::Opcode;

  switch (inst.opcode) {
    case Op::Sync: {
      const bool t = (inst.syncFlags & dxbc::SyncFlags::kThreadsInGroup) != 0;
      const bool g = (inst.syncFlags & dxbc::SyncFlags::kTgsmMemory) != 0;
      const bool ug = (inst.syncFlags & dxbc::SyncFlags::kUavMemoryGroup) != 0;
      const bool u = (inst.syncFlags & dxbc::SyncFlags::kUavMemoryGlobal) != 0;
      if (t && (u || ug)) {
        ctx.Line("AllMemoryBarrierWithGroupSync();");
      } else if (t && g) {
        ctx.Line("GroupMemoryBarrierWithGroupSync();");
      } else if (t) {
        ctx.Line("GroupMemoryBarrierWithGroupSync();");
      } else if (u) {
        ctx.Line("DeviceMemoryBarrier();");
      } else if (ug) {
        ctx.Line("AllMemoryBarrier();");
      } else if (g) {
        ctx.Line("GroupMemoryBarrier();");
      }
      return true;
    }

    case Op::LdRaw:
    case Op::LdRawS: {
      const bool isStatus = (inst.opcode == Op::LdRawS);
      const uint32_t shift = isStatus ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t addrIdx = 1u + shift;
      const uint32_t resIdx = 2u + shift;
      const auto& addrOp = inst.operands[addrIdx];
      const auto& resOp = inst.operands[resIdx];
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto addr =
          ReadOperandLane(addrOp, 0, ValueType::Uint32, instIdx, addrIdx, ctx);
      const std::string name = ResOrUavName(resOp, instIdx, resIdx, ctx);
      if (resOp.type == dxbc::OperandType::ThreadGroupSharedMemory) {
        const auto* g = ctx.layout.FindTgsm(resOp.Reg());
        if (g && g->mode == analysis::TgsmMode::RawMixedStruct) {
          uint32_t baseSlot = 0;
          if (addrOp.type == dxbc::OperandType::Immediate32) {
            baseSlot = addrOp.imm32[0] / 4u;
          }
          std::string expr =
              count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
          bool first = true;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            if (!first) expr += ", ";
            first = false;
            const uint32_t sl = baseSlot + resOp.SourceLane(c);
            const std::string f = name + ".f" + std::to_string(sl);
            expr += SlotIsSigned(g->signedDwordSlots, sl) ? ("asuint(" + f + ")") : f;
          }
          if (count > 1) expr.push_back(')');
          WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                       instIdx, 0, false, inst.preciseMask, ctx);
          return true;
        }
        const bool isSignedArr =
            (g && g->mode == analysis::TgsmMode::RawSintArray);
        std::string expr =
            count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const uint32_t laneOff = resOp.SourceLane(c);
          std::string e =
              name + "[" + FormatDwordIndex(addr, laneOff, ctx.mode) + "]";
          expr += isSignedArr ? ("asuint(" + e + ")") : e;
        }
        if (count > 1) expr.push_back(')');
        WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                     instIdx, 0, false, inst.preciseMask, ctx);
      } else {
        uint8_t maxLane = 0;
        std::string swiz;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint8_t sl = resOp.SourceLane(c);
          if (sl > maxLane) maxLane = sl;
          swiz.push_back(LaneChar(sl));
        }
        const uint8_t loadCount =
            count > 0 ? static_cast<uint8_t>(maxLane + 1u) : 1u;
        const bool isIdentity =
            (count == 0) ||
            (loadCount == count &&
             swiz == std::string_view("xyzw").substr(0, count));
        if (isStatus) {
          ctx.Line("{");
          ctx.indent++;
          ctx.Line("uint _ts = 0u;");
          std::string expr =
              name + ".Load" + LoadSuffix(loadCount) + "(" + addr.code + ", _ts)";
          if (dst.type == dxbc::OperandType::Null) {
            ctx.Line(expr + ";");
          } else {
            if (!isIdentity) expr += "." + swiz;
            WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                         instIdx, 0, false, inst.preciseMask, ctx);
          }
          WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                       instIdx, 1, false, inst.preciseMask, ctx);
          ctx.indent--;
          ctx.Line("}");
        } else {
          std::string expr =
              name + ".Load" + LoadSuffix(loadCount) + "(" + addr.code + ")";
          if (!isIdentity) expr += "." + swiz;
          WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                       instIdx, 0, false, inst.preciseMask, ctx);
        }
      }
      return true;
    }

    case Op::StoreRaw: {
      const auto& dstOp = inst.operands[0];
      const auto& addrOp = inst.operands[1];
      const auto& valOp = inst.operands[2];
      const uint8_t mask = dstOp.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto addr =
          ReadOperandLane(addrOp, 0, ValueType::Uint32, instIdx, 1, ctx);
      const auto val =
          ReadOperand(valOp, mask, ValueType::Uint32, instIdx, 2, ctx);
      const std::string name = ResOrUavName(dstOp, instIdx, 0, ctx);
      if (dstOp.type == dxbc::OperandType::ThreadGroupSharedMemory) {
        const auto* g = ctx.layout.FindTgsm(dstOp.Reg());
        if (g && g->mode == analysis::TgsmMode::RawMixedStruct) {
          uint32_t baseSlot = 0;
          if (addrOp.type == dxbc::OperandType::Immediate32) {
            baseSlot = addrOp.imm32[0] / 4u;
          }
          const std::string vt = VectorTypeName(ValueType::Uint32, count);
          ctx.Line("{");
          ctx.indent++;
          ctx.Line(vt + " _rv = " + val.code + ";");
          for (uint8_t i = 0; i < count; ++i) {
            const uint32_t sl = baseSlot + i;
            const std::string rhs = count == 1 ? "_rv" : ("_rv." + std::string(1, LaneChar(i)));
            const bool sg = SlotIsSigned(g->signedDwordSlots, sl);
            ctx.Line(name + ".f" + std::to_string(sl) + " = " +
                     (sg ? ("asint(" + rhs + ")") : rhs) + ";");
          }
          ctx.indent--;
          ctx.Line("}");
          return true;
        }
        const bool isSignedArr =
            (g && g->mode == analysis::TgsmMode::RawSintArray);
        if (count == 1) {
          ctx.Line(name + "[" + FormatDwordIndex(addr, 0, ctx.mode) + "] = " +
                   (isSignedArr ? ("asint(" + val.code + ")") : val.code) + ";");
        } else {
          const std::string vt = VectorTypeName(ValueType::Uint32, count);
          ctx.Line("{");
          ctx.indent++;
          ctx.Line(vt + " _rv = " + val.code + ";");
          ctx.Line("uint _ra = " + FormatDwordIndex(addr, 0, ctx.mode) + ";");
          for (uint8_t i = 0; i < count; ++i) {
            const std::string rhs = std::string("_rv.") + LaneChar(i);
            ctx.Line(name + "[_ra + " + std::to_string(i) + "u] = " +
                     (isSignedArr ? ("asint(" + rhs + ")") : rhs) + ";");
          }
          ctx.indent--;
          ctx.Line("}");
        }
      } else {
        ctx.Line(name + ".Store" + LoadSuffix(count) + "(" + addr.code + ", " +
                 val.code + ");");
      }
      return true;
    }

    case Op::LdStructured:
    case Op::LdStructuredS: {
      const bool isStatus = (inst.opcode == Op::LdStructuredS);
      const uint32_t shift = isStatus ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t idxOpI = 1u + shift;
      const uint32_t offOpI = 2u + shift;
      const uint32_t resOpI = 3u + shift;
      const auto& idxOp = inst.operands[idxOpI];
      const auto& offOp = inst.operands[offOpI];
      const auto& resOp = inst.operands[resOpI];
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto idx =
          ReadOperandLane(idxOp, 0, ValueType::Uint32, instIdx, idxOpI, ctx);
      const auto off =
          ReadOperandLane(offOp, 0, ValueType::Uint32, instIdx, offOpI, ctx);
      const std::string name = ResOrUavName(resOp, instIdx, resOpI, ctx);
      if (isStatus) {
        std::string elemType = "uint";
        if (resOp.type == dxbc::OperandType::UnorderedAccessView) {
          if (const auto* u = ctx.layout.FindUav(resOp.Reg())) elemType = u->elemTypeName;
        } else {
          if (const auto* s = ctx.layout.FindSrv(resOp.Reg())) elemType = s->elemTypeName;
        }
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        ctx.Line(elemType + " _ls = " + name + ".Load(" + idx.code + ", _ts);");
        if (dst.type != dxbc::OperandType::Null && count > 0) {
          std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
          bool first = true;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            if (!first) expr += ", ";
            first = false;
            const uint32_t laneOff = resOp.SourceLane(c);
            expr += "_ls.d[" + FormatDwordIndex(off, laneOff, ctx.mode) + "]";
          }
          if (count > 1) expr.push_back(')');
          WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                       instIdx, 0, false, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     instIdx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
        return true;
      }
      const std::vector<bool>* typedSlots = nullptr;
      bool rawMixed = false;
      if (IsTypedFieldStruct(resOp, ctx, typedSlots, rawMixed) && !rawMixed &&
          offOp.type == dxbc::OperandType::Immediate32) {
        const uint32_t baseSlot = offOp.imm32[0] / 4u;
        std::string expr =
            count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const uint32_t sl = baseSlot + resOp.SourceLane(c);
          const std::string f = name + "[" + idx.code + "].f" + std::to_string(sl);
          expr += SlotIsSigned(*typedSlots, sl) ? ("asuint(" + f + ")") : f;
        }
        if (count > 1) expr.push_back(')');
        WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                     instIdx, 0, false, inst.preciseMask, ctx);
        return true;
      }
      std::string expr =
          count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint32_t laneOff = resOp.SourceLane(c);
        expr += name + "[" + idx.code + "].d[" +
                FormatDwordIndex(off, laneOff, ctx.mode) + "]";
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                   instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::StoreStructured: {
      const auto& dstOp = inst.operands[0];
      const auto& idxOp = inst.operands[1];
      const auto& offOp = inst.operands[2];
      const auto& valOp = inst.operands[3];
      const uint8_t mask = dstOp.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto idx =
          ReadOperandLane(idxOp, 0, ValueType::Uint32, instIdx, 1, ctx);
      const auto off =
          ReadOperandLane(offOp, 0, ValueType::Uint32, instIdx, 2, ctx);
      const auto val =
          ReadOperand(valOp, mask, ValueType::Uint32, instIdx, 3, ctx);
      const std::string name = ResOrUavName(dstOp, instIdx, 0, ctx);
      const std::vector<bool>* typedSlots = nullptr;
      bool rawMixed = false;
      if (IsTypedFieldStruct(dstOp, ctx, typedSlots, rawMixed) && !rawMixed &&
          offOp.type == dxbc::OperandType::Immediate32) {
        const uint32_t baseSlot = offOp.imm32[0] / 4u;
        const std::string vt = VectorTypeName(ValueType::Uint32, count);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _sv = " + val.code + ";");
        ctx.Line("uint _si = " + idx.code + ";");
        for (uint8_t i = 0; i < count; ++i) {
          const uint32_t sl = baseSlot + i;
          const std::string rhs =
              count == 1 ? "_sv" : ("_sv." + std::string(1, LaneChar(i)));
          const bool sg = SlotIsSigned(*typedSlots, sl);
          ctx.Line(name + "[_si].f" + std::to_string(sl) + " = " +
                   (sg ? ("asint(" + rhs + ")") : rhs) + ";");
        }
        ctx.indent--;
        ctx.Line("}");
        return true;
      }
      if (count == 1) {
        ctx.Line(name + "[" + idx.code + "].d[" +
                 FormatDwordIndex(off, 0, ctx.mode) + "] = " + val.code + ";");
      } else {
        const std::string vt = VectorTypeName(ValueType::Uint32, count);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _sv = " + val.code + ";");
        ctx.Line("uint _si = " + idx.code + ";");
        ctx.Line("uint _so = " + FormatDwordIndex(off, 0, ctx.mode) + ";");
        for (uint8_t i = 0; i < count; ++i) {
          ctx.Line(name + "[_si].d[_so + " + std::to_string(i) +
                   "u] = _sv." + LaneChar(i) + ";");
        }
        ctx.indent--;
        ctx.Line("}");
      }
      return true;
    }

    case Op::StoreUavTyped: {
      const auto& uavOp = inst.operands[0];
      const auto& addrOp = inst.operands[1];
      const auto& valOp = inst.operands[2];
      const auto* uav = ctx.layout.FindUav(uavOp.Reg());
      ValueType elemType = ValueType::Float32;
      if (uav) {
        if (uav->returnType == dxbc::ReturnType::Uint) elemType = ValueType::Uint32;
        else if (uav->returnType == dxbc::ReturnType::Sint) elemType = ValueType::Sint32;
        if (uav->isScalar && uav->hasSignedAtomic) elemType = ValueType::Sint32;
      }
      const std::string coord = UavCoordExpr(addrOp, instIdx, 1, uav, ctx);
      const auto val =
          (uav && uav->isScalar)
              ? ReadOperandLane(valOp, 0, elemType, instIdx, 2, ctx)
              : ReadOperand(valOp, 0xFu, elemType, instIdx, 2, ctx);
      ctx.Line(UavName(uavOp, instIdx, 0, ctx) + "[" + coord + "] = " + val.code + ";");
      return true;
    }

    case Op::ImmAtomicAlloc: {
      const auto& dst = inst.operands[0];
      const auto& uavOp = inst.operands[1];
      WriteOperand(dst,
                   {UavName(uavOp, instIdx, 1, ctx) + ".IncrementCounter()",
                    ValueType::Uint32, 1, true, false, {}, false},
                   instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::ImmAtomicConsume: {
      const auto& dst = inst.operands[0];
      const auto& uavOp = inst.operands[1];
      WriteOperand(dst,
                   {UavName(uavOp, instIdx, 1, ctx) + ".DecrementCounter()",
                    ValueType::Uint32, 1, true, false, {}, false},
                   instIdx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::AtomicIAdd:
    case Op::AtomicAnd:
    case Op::AtomicOr:
    case Op::AtomicXor:
    case Op::AtomicUMax:
    case Op::AtomicUMin:
    case Op::AtomicIMax:
    case Op::AtomicIMin:
    case Op::AtomicCmpStore:
    case Op::ImmAtomicIAdd:
    case Op::ImmAtomicAnd:
    case Op::ImmAtomicOr:
    case Op::ImmAtomicXor:
    case Op::ImmAtomicExch:
    case Op::ImmAtomicCmpExch:
    case Op::ImmAtomicUMax:
    case Op::ImmAtomicUMin:
    case Op::ImmAtomicIMax:
    case Op::ImmAtomicIMin: {
      const char* fn = nullptr;
      bool isSigned = false, isImm = false, isCmp = false, isExch = false;
      GetAtomicInfo(inst.opcode, fn, isSigned, isImm, isCmp, isExch);
      (void)isExch;
      const uint32_t resIdx = isImm ? 1u : 0u;
      const uint32_t addrIdx = resIdx + 1u;
      const uint32_t valIdx = addrIdx + 1u;
      const auto& resOp = inst.operands[resIdx];
      bool targetSigned = false, isRawUav = false;
      const std::string target = FormatAtomicTarget(
          resOp, inst.operands[addrIdx], instIdx, resIdx, addrIdx, ctx,
          targetSigned, isRawUav);
      const ValueType argType =
          (isSigned || targetSigned) ? ValueType::Sint32 : ValueType::Uint32;
      const std::string argTypeName = targetSigned ? "int" : "uint";
      const std::string addrStr =
          isRawUav ? ReadOperandLane(inst.operands[addrIdx], 0,
                                     ValueType::Uint32, instIdx, addrIdx, ctx)
                         .code
                   : "";

      auto emitArg = [&](uint32_t opI) {
        const auto a =
            ReadOperandLane(inst.operands[opI], 0, argType, instIdx, opI, ctx);
        if (targetSigned && a.type == ValueType::Uint32) return "asint(" + a.code + ")";
        if (!targetSigned && a.type == ValueType::Sint32) return "asuint(" + a.code + ")";
        return a.code;
      };

      std::string call;
      if (isRawUav) {
        call = target + "." + fn + "(" + addrStr + ", " + emitArg(valIdx);
      } else {
        call = std::string(fn) + "(" + target + ", " + emitArg(valIdx);
      }
      if (isCmp) call += ", " + emitArg(valIdx + 1u);

      if (isImm && inst.operands[0].type != dxbc::OperandType::Null) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(argTypeName + " _ao = 0;");
        ctx.Line(call + ", _ao);");
        TypedExpr orig{"_ao", targetSigned ? ValueType::Sint32 : ValueType::Uint32,
                       1, true, false, {}, false};
        WriteOperand(inst.operands[0], orig, instIdx, 0, false,
                     inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (isImm) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(argTypeName + " _ao = 0;");
        ctx.Line(call + ", _ao);");
        ctx.indent--;
        ctx.Line("}");
      } else {
        ctx.Line(call + ");");
      }
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit
