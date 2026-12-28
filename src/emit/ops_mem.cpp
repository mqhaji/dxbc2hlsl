#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string UavName(const dxbc::Operand& op, EmitContext& ctx) {
  if (const auto* u = ctx.layout.FindUav(op.Reg())) return u->name;
  return "u" + std::to_string(op.Reg());
}

std::string SrvName(const dxbc::Operand& op, EmitContext& ctx) {
  if (const auto* s = ctx.layout.FindSrv(op.Reg())) return s->name;
  return "t" + std::to_string(op.Reg());
}

std::string TgsmName(const dxbc::Operand& op, EmitContext& ctx) {
  if (const auto* g = ctx.layout.FindTgsm(op.Reg())) return g->name;
  return "g" + std::to_string(op.Reg());
}

std::string ResOrUavName(const dxbc::Operand& op, EmitContext& ctx) {
  if (op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
    return TgsmName(op, ctx);
  }
  if (op.type == dxbc::OperandType::UnorderedAccessView) {
    return UavName(op, ctx);
  }
  return SrvName(op, ctx);
}

std::string LoadSuffix(uint8_t count) {
  return count <= 1 ? "" : std::to_string(count);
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
  return ReadOperand(addrOp, mask, ValueType::Uint32, instIdx, opIdx, ctx).code;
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

    case Op::LdRaw: {
      const auto& dst = inst.operands[0];
      const auto& addrOp = inst.operands[1];
      const auto& resOp = inst.operands[2];
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto addr =
          ReadOperandLane(addrOp, 0, ValueType::Uint32, instIdx, 1, ctx);
      const std::string name = ResOrUavName(resOp, ctx);
      if (resOp.type == dxbc::OperandType::ThreadGroupSharedMemory) {
        if (count == 1) {
          WriteOperand(dst,
                       {name + "[(" + addr.code + ") >> 2]", ValueType::Uint32,
                        1, true, false, {}, false},
                       instIdx, 0, false, inst.preciseMask, ctx);
        } else {
          std::string expr = VectorTypeName(ValueType::Uint32, count) + "(";
          for (uint8_t i = 0; i < count; ++i) {
            if (i > 0) expr += ", ";
            expr += name + "[((" + addr.code + ") >> 2) + " + std::to_string(i) + "u]";
          }
          expr += ")";
          WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                       instIdx, 0, false, inst.preciseMask, ctx);
        }
      } else {
        const std::string expr =
            name + ".Load" + LoadSuffix(count) + "(" + addr.code + ")";
        WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                     instIdx, 0, false, inst.preciseMask, ctx);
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
      const std::string name = ResOrUavName(dstOp, ctx);
      if (dstOp.type == dxbc::OperandType::ThreadGroupSharedMemory) {
        if (count == 1) {
          ctx.Line(name + "[(" + addr.code + ") >> 2] = " + val.code + ";");
        } else {
          const std::string vt = VectorTypeName(ValueType::Uint32, count);
          ctx.Line("{ " + vt + " _rv = " + val.code + "; uint _ra = (" +
                   addr.code + ") >> 2;");
          for (uint8_t i = 0; i < count; ++i) {
            ctx.Line("  " + name + "[_ra + " + std::to_string(i) + "u] = _rv." +
                     LaneChar(i) + ";");
          }
          ctx.Line("}");
        }
      } else {
        ctx.Line(name + ".Store" + LoadSuffix(count) + "(" + addr.code + ", " +
                 val.code + ");");
      }
      return true;
    }

    case Op::LdStructured: {
      const auto& dst = inst.operands[0];
      const auto& idxOp = inst.operands[1];
      const auto& offOp = inst.operands[2];
      const auto& resOp = inst.operands[3];
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto idx =
          ReadOperandLane(idxOp, 0, ValueType::Uint32, instIdx, 1, ctx);
      const auto off =
          ReadOperandLane(offOp, 0, ValueType::Uint32, instIdx, 2, ctx);
      const std::string name = ResOrUavName(resOp, ctx);
      std::string expr;
      if (count == 1) {
        expr = name + "[" + idx.code + "].d[(" + off.code + ") >> 2]";
      } else {
        expr = VectorTypeName(ValueType::Uint32, count) + "(";
        for (uint8_t i = 0; i < count; ++i) {
          if (i > 0) expr += ", ";
          expr += name + "[" + idx.code + "].d[((" + off.code + ") >> 2) + " +
                  std::to_string(i) + "u]";
        }
        expr += ")";
      }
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
      const std::string name = ResOrUavName(dstOp, ctx);
      if (count == 1) {
        ctx.Line(name + "[" + idx.code + "].d[(" + off.code + ") >> 2] = " +
                 val.code + ";");
      } else {
        const std::string vt = VectorTypeName(ValueType::Uint32, count);
        ctx.Line("{ " + vt + " _sv = " + val.code + "; uint _si = " + idx.code +
                 "; uint _so = (" + off.code + ") >> 2;");
        for (uint8_t i = 0; i < count; ++i) {
          ctx.Line("  " + name + "[_si].d[_so + " + std::to_string(i) +
                   "u] = _sv." + LaneChar(i) + ";");
        }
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
      }
      const std::string coord = UavCoordExpr(addrOp, instIdx, 1, uav, ctx);
      const auto val =
          ReadOperand(valOp, 0xFu, elemType, instIdx, 2, ctx);
      ctx.Line(UavName(uavOp, ctx) + "[" + coord + "] = " + val.code + ";");
      return true;
    }

    case Op::AtomicIAdd:
    case Op::AtomicAnd:
    case Op::AtomicOr:
    case Op::AtomicXor:
    case Op::AtomicUMax:
    case Op::AtomicUMin:
    case Op::AtomicIMax:
    case Op::AtomicIMin: {
      const char* fn = "InterlockedAdd";
      ValueType valType = ValueType::Uint32;
      switch (inst.opcode) {
        case Op::AtomicIAdd: fn = "InterlockedAdd"; break;
        case Op::AtomicAnd:  fn = "InterlockedAnd"; break;
        case Op::AtomicOr:   fn = "InterlockedOr"; break;
        case Op::AtomicXor:  fn = "InterlockedXor"; break;
        case Op::AtomicUMax: fn = "InterlockedMax"; break;
        case Op::AtomicUMin: fn = "InterlockedMin"; break;
        case Op::AtomicIMax: fn = "InterlockedMax"; valType = ValueType::Sint32; break;
        case Op::AtomicIMin: fn = "InterlockedMin"; valType = ValueType::Sint32; break;
        default: break;
      }
      const auto& dstOp = inst.operands[0];
      const std::string name = ResOrUavName(dstOp, ctx);
      std::string target;
      uint32_t valOpIdx = 2;
      if (dstOp.type == dxbc::OperandType::ThreadGroupSharedMemory) {
        const auto* g = ctx.layout.FindTgsm(dstOp.Reg());
        if (g && g->isStructured) {
          const auto idx = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, instIdx, 1, ctx);
          const auto off = ReadOperandLane(inst.operands[1], 1, ValueType::Uint32, instIdx, 1, ctx);
          target = name + "[" + idx.code + "].d[(" + off.code + ") >> 2]";
        } else {
          const auto addr = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, instIdx, 1, ctx);
          target = name + "[(" + addr.code + ") >> 2]";
        }
      } else if (const auto* uav = ctx.layout.FindUav(dstOp.Reg())) {
        if (uav->isStructured) {
          const auto idx = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, instIdx, 1, ctx);
          const auto off = ReadOperandLane(inst.operands[1], 1, ValueType::Uint32, instIdx, 1, ctx);
          target = name + "[" + idx.code + "].d[(" + off.code + ") >> 2]";
        } else if (uav->isRaw) {
          const auto addr = ReadOperandLane(inst.operands[1], 0, ValueType::Uint32, instIdx, 1, ctx);
          ctx.Line(name + "." + fn + "(" + addr.code + ", " +
                   ReadOperandLane(inst.operands[valOpIdx], 0, valType, instIdx, valOpIdx, ctx).code + ");");
          return true;
        } else {
          target = name + "[" + UavCoordExpr(inst.operands[1], instIdx, 1, uav, ctx) + "]";
        }
      }
      const auto val = ReadOperandLane(inst.operands[valOpIdx], 0, valType, instIdx, valOpIdx, ctx);
      if (valType == ValueType::Sint32) {
        ctx.Line(std::string(fn) + "(asint(" + target + "), " + val.code + ");");
      } else {
        ctx.Line(std::string(fn) + "(" + target + ", " + val.code + ");");
      }
      return true;
    }

    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::emit
