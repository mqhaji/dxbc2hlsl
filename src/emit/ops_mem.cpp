// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string UavName(const dxbc::Operand& op, uint32_t inst_idx, uint32_t op_idx,
                    EmitContext& ctx) {
  if (const auto* u = ctx.layout.FindUav(op.Reg())) {
    return FormatResourceAccess(u->name, op, u->bindSlot, u->upperBound,
                                inst_idx, op_idx, ctx);
  }
  return "u" + std::to_string(op.Reg());
}

std::string SrvName(const dxbc::Operand& op, uint32_t inst_idx, uint32_t op_idx,
                    EmitContext& ctx) {
  if (const auto* s = ctx.layout.FindSrv(op.Reg())) {
    return FormatResourceAccess(s->name, op, s->bindSlot, s->upperBound,
                                inst_idx, op_idx, ctx);
  }
  return "t" + std::to_string(op.Reg());
}

std::string TgsmName(const dxbc::Operand& op, EmitContext& ctx) {
  if (const auto* g = ctx.layout.FindTgsm(op.Reg())) return g->name;
  return "g" + std::to_string(op.Reg());
}

std::string ResOrUavName(const dxbc::Operand& op, uint32_t inst_idx,
                         uint32_t op_idx, EmitContext& ctx) {
  if (op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
    return TgsmName(op, ctx);
  }
  if (op.type == dxbc::OperandType::UnorderedAccessView) {
    return UavName(op, inst_idx, op_idx, ctx);
  }
  return SrvName(op, inst_idx, op_idx, ctx);
}

std::string FormatDwordIndex(const TypedExpr& byte_off, uint32_t lane_off,
                             Mode mode) {
  if (mode == Mode::Readable && byte_off.isImmediate && byte_off.lanes == 1 && (byte_off.immBits[0] % 4u) == 0u) {
    return std::to_string((byte_off.immBits[0] >> 2) + lane_off) + "u";
  }
  const std::string base =
      byte_off.isAtomic ? (byte_off.code + " >> 2") : ("(" + byte_off.code + ") >> 2");
  if (lane_off == 0u) return base;
  return "(" + base + ") + " + std::to_string(lane_off) + "u";
}

std::string LoadSuffix(uint8_t count) {
  return count <= 1 ? "" : std::to_string(count);
}

bool SlotIsSigned(const std::vector<bool>& slots, uint32_t slot) {
  return slot < slots.size() && slots[slot];
}

std::string UavCoordExpr(const dxbc::Operand& addr_op, uint32_t inst_idx,
                         uint32_t op_idx, const analysis::UavLayout* uav,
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
      ReadOperand(addr_op, mask, ValueType::Uint32, inst_idx, op_idx, ctx);
  return StripTopLevelNegParens(ForceVectorCode(expr, lanes), ctx.mode);
}

bool IsTypedFieldStruct(const dxbc::Operand& op, EmitContext& ctx,
                        const std::vector<bool>*& out_slots,
                        bool& out_raw_mixed) {
  out_slots = nullptr;
  out_raw_mixed = false;
  if (op.type == dxbc::OperandType::UnorderedAccessView) {
    if (const auto* u = ctx.layout.FindUav(op.Reg())) {
      if (u->isStructured && u->hasSignedAtomic) {
        out_slots = &u->signedDwordSlots;
        return true;
      }
    }
  } else if (op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
    if (const auto* g = ctx.layout.FindTgsm(op.Reg())) {
      if (g->mode == analysis::TgsmMode::StructTypedFields) {
        out_slots = &g->signedDwordSlots;
        return true;
      }
      if (g->mode == analysis::TgsmMode::RawMixedStruct) {
        out_slots = &g->signedDwordSlots;
        out_raw_mixed = true;
        return true;
      }
    }
  }
  return false;
}

std::string FormatAtomicTarget(const dxbc::Operand& dst_op,
                               const dxbc::Operand& addr_op, uint32_t inst_idx,
                               uint32_t res_op_idx, uint32_t addr_op_idx,
                               EmitContext& ctx, bool& out_is_signed_target,
                               bool& out_is_raw_uav) {
  out_is_signed_target = false;
  out_is_raw_uav = false;
  const std::string name = ResOrUavName(dst_op, inst_idx, res_op_idx, ctx);

  if (dst_op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
    const auto* g = ctx.layout.FindTgsm(dst_op.Reg());
    if (!g) return name + "[0]";
    if (g->mode == analysis::TgsmMode::StructTypedFields) {
      const auto idx =
          ReadOperandLane(addr_op, 0, ValueType::Uint32, inst_idx, addr_op_idx, ctx);
      uint32_t byte_off = 0;
      ctx.layout.TryGetConstAddrOffset(ctx.phaseIdx, inst_idx, addr_op_idx, 1, byte_off);
      const uint32_t slot = byte_off / 4u;
      out_is_signed_target = SlotIsSigned(g->signedDwordSlots, slot);
      return name + "[" + idx.code + "].f" + std::to_string(slot);
    }
    if (g->mode == analysis::TgsmMode::StructUintArray) {
      const auto idx =
          ReadOperandLane(addr_op, 0, ValueType::Uint32, inst_idx, addr_op_idx, ctx);
      const auto off =
          ReadOperandLane(addr_op, 1, ValueType::Uint32, inst_idx, addr_op_idx, ctx);
      return name + "[" + idx.code + "].d[" + FormatDwordIndex(off, 0, ctx.mode) + "]";
    }
    if (g->mode == analysis::TgsmMode::RawMixedStruct) {
      uint32_t byte_off = 0;
      ctx.layout.TryGetConstAddrOffset(ctx.phaseIdx, inst_idx, addr_op_idx, 0, byte_off);
      const uint32_t slot = byte_off / 4u;
      out_is_signed_target = SlotIsSigned(g->signedDwordSlots, slot);
      return name + ".f" + std::to_string(slot);
    }
    if (g->mode == analysis::TgsmMode::RawSintArray) {
      out_is_signed_target = true;
    }
    const auto addr =
        ReadOperandLane(addr_op, 0, ValueType::Uint32, inst_idx, addr_op_idx, ctx);
    return name + "[" + FormatDwordIndex(addr, 0, ctx.mode) + "]";
  }

  if (const auto* uav = ctx.layout.FindUav(dst_op.Reg())) {
    if (uav->isRaw) {
      out_is_raw_uav = true;
      return name;
    }
    if (uav->isStructured) {
      const auto idx =
          ReadOperandLane(addr_op, 0, ValueType::Uint32, inst_idx, addr_op_idx, ctx);
      if (uav->hasSignedAtomic) {
        uint32_t byte_off = 0;
        ctx.layout.TryGetConstAddrOffset(ctx.phaseIdx, inst_idx, addr_op_idx, 1, byte_off);
        const uint32_t slot = byte_off / 4u;
        out_is_signed_target = SlotIsSigned(uav->signedDwordSlots, slot);
        return name + "[" + idx.code + "].f" + std::to_string(slot);
      }
      const auto off =
          ReadOperandLane(addr_op, 1, ValueType::Uint32, inst_idx, addr_op_idx, ctx);
      return name + "[" + idx.code + "].d[" + FormatDwordIndex(off, 0, ctx.mode) + "]";
    }
    out_is_signed_target = (uav->hasSignedAtomic || uav->returnType == dxbc::ReturnType::Sint);
    return name + "[" + UavCoordExpr(addr_op, inst_idx, addr_op_idx, uav, ctx) + "]";
  }
  return name + "[0]";
}

void GetAtomicInfo(dxbc::Opcode op, const char*& fn, bool& is_signed,
                   bool& is_imm, bool& is_cmp, bool& is_exch) {
  using Op = dxbc::Opcode;
  is_signed = false;
  is_imm = false;
  is_cmp = false;
  is_exch = false;
  fn = "InterlockedAdd";
  switch (op) {
    case Op::AtomicIAdd: fn = "InterlockedAdd"; break;
    case Op::AtomicAnd:  fn = "InterlockedAnd"; break;
    case Op::AtomicOr:   fn = "InterlockedOr"; break;
    case Op::AtomicXor:  fn = "InterlockedXor"; break;
    case Op::AtomicUMax: fn = "InterlockedMax"; break;
    case Op::AtomicUMin: fn = "InterlockedMin"; break;
    case Op::AtomicIMax:
      fn = "InterlockedMax";
      is_signed = true;
      break;
    case Op::AtomicIMin:
      fn = "InterlockedMin";
      is_signed = true;
      break;
    case Op::AtomicCmpStore:
      fn = "InterlockedCompareStore";
      is_cmp = true;
      break;
    case Op::ImmAtomicIAdd:
      fn = "InterlockedAdd";
      is_imm = true;
      break;
    case Op::ImmAtomicAnd:
      fn = "InterlockedAnd";
      is_imm = true;
      break;
    case Op::ImmAtomicOr:
      fn = "InterlockedOr";
      is_imm = true;
      break;
    case Op::ImmAtomicXor:
      fn = "InterlockedXor";
      is_imm = true;
      break;
    case Op::ImmAtomicExch:
      fn = "InterlockedExchange";
      is_imm = true;
      is_exch = true;
      break;
    case Op::ImmAtomicCmpExch:
      fn = "InterlockedCompareExchange";
      is_imm = true;
      is_cmp = true;
      break;
    case Op::ImmAtomicUMax:
      fn = "InterlockedMax";
      is_imm = true;
      break;
    case Op::ImmAtomicUMin:
      fn = "InterlockedMin";
      is_imm = true;
      break;
    case Op::ImmAtomicIMax:
      fn = "InterlockedMax";
      is_imm = true;
      is_signed = true;
      break;
    case Op::ImmAtomicIMin:
      fn = "InterlockedMin";
      is_imm = true;
      is_signed = true;
      break;
    default: break;
  }
}

}  // namespace

bool EmitMemInst(const dxbc::Instruction& inst, uint32_t inst_idx,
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
      const bool is_status = (inst.opcode == Op::LdRawS);
      const uint32_t shift = is_status ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t addr_idx = 1u + shift;
      const uint32_t res_idx = 2u + shift;
      const auto& addr_op = inst.operands[addr_idx];
      const auto& res_op = inst.operands[res_idx];
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto addr =
          ReadOperandLane(addr_op, 0, ValueType::Uint32, inst_idx, addr_idx, ctx);
      const std::string name = ResOrUavName(res_op, inst_idx, res_idx, ctx);
      if (res_op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
        const auto* g = ctx.layout.FindTgsm(res_op.Reg());
        if (g && g->mode == analysis::TgsmMode::RawMixedStruct) {
          uint32_t base_slot = 0;
          if (addr_op.type == dxbc::OperandType::Immediate32) {
            base_slot = addr_op.imm32[0] / 4u;
          }
          std::string expr =
              count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
          bool first = true;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            if (!first) expr += ", ";
            first = false;
            const uint32_t sl = base_slot + res_op.SourceLane(c);
            const std::string f = name + ".f" + std::to_string(sl);
            expr += SlotIsSigned(g->signedDwordSlots, sl) ? ("asuint(" + f + ")") : f;
          }
          if (count > 1) expr.push_back(')');
          WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                       inst_idx, 0, false, inst.preciseMask, ctx);
          return true;
        }
        const bool is_signed_arr =
            (g && g->mode == analysis::TgsmMode::RawSintArray);
        std::string expr =
            count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const uint32_t lane_off = res_op.SourceLane(c);
          std::string e =
              name + "[" + FormatDwordIndex(addr, lane_off, ctx.mode) + "]";
          expr += is_signed_arr ? ("asuint(" + e + ")") : e;
        }
        if (count > 1) expr.push_back(')');
        WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                     inst_idx, 0, false, inst.preciseMask, ctx);
      } else {
        uint8_t max_lane = 0;
        std::string swiz;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint8_t sl = res_op.SourceLane(c);
          if (sl > max_lane) max_lane = sl;
          swiz.push_back(LaneChar(sl));
        }
        const uint8_t load_count =
            count > 0 ? static_cast<uint8_t>(max_lane + 1u) : 1u;
        const bool is_identity =
            (count == 0) || (load_count == count && swiz == std::string_view("xyzw").substr(0, count));
        if (is_status) {
          ctx.Line("{");
          ctx.indent++;
          ctx.Line("uint _ts = 0u;");
          std::string expr =
              name + ".Load" + LoadSuffix(load_count) + "(" + addr.code + ", _ts)";
          if (dst.type == dxbc::OperandType::Null) {
            ctx.Line(expr + ";");
          } else {
            if (!is_identity) expr += "." + swiz;
            WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                         inst_idx, 0, false, inst.preciseMask, ctx);
          }
          WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                       inst_idx, 1, false, inst.preciseMask, ctx);
          ctx.indent--;
          ctx.Line("}");
        } else {
          std::string expr =
              name + ".Load" + LoadSuffix(load_count) + "(" + addr.code + ")";
          if (!is_identity) expr += "." + swiz;
          WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                       inst_idx, 0, false, inst.preciseMask, ctx);
        }
      }
      return true;
    }

    case Op::StoreRaw: {
      const auto& dst_op = inst.operands[0];
      const auto& addr_op = inst.operands[1];
      const auto& val_op = inst.operands[2];
      const uint8_t mask = dst_op.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto addr =
          ReadOperandLane(addr_op, 0, ValueType::Uint32, inst_idx, 1, ctx);
      const auto val =
          ReadOperand(val_op, mask, ValueType::Uint32, inst_idx, 2, ctx);
      const std::string name = ResOrUavName(dst_op, inst_idx, 0, ctx);
      if (dst_op.type == dxbc::OperandType::ThreadGroupSharedMemory) {
        const auto* g = ctx.layout.FindTgsm(dst_op.Reg());
        if (g && g->mode == analysis::TgsmMode::RawMixedStruct) {
          uint32_t base_slot = 0;
          if (addr_op.type == dxbc::OperandType::Immediate32) {
            base_slot = addr_op.imm32[0] / 4u;
          }
          const std::string vt = VectorTypeName(ValueType::Uint32, count);
          ctx.Line("{");
          ctx.indent++;
          ctx.Line(vt + " _rv = " + val.code + ";");
          for (uint8_t i = 0; i < count; ++i) {
            const uint32_t sl = base_slot + i;
            const std::string rhs = count == 1 ? "_rv" : ("_rv." + std::string(1, LaneChar(i)));
            const bool sg = SlotIsSigned(g->signedDwordSlots, sl);
            ctx.Line(name + ".f" + std::to_string(sl) + " = " + (sg ? ("asint(" + rhs + ")") : rhs) + ";");
          }
          ctx.indent--;
          ctx.Line("}");
          return true;
        }
        const bool is_signed_arr =
            (g && g->mode == analysis::TgsmMode::RawSintArray);
        if (count == 1) {
          ctx.Line(name + "[" + FormatDwordIndex(addr, 0, ctx.mode) + "] = " + (is_signed_arr ? ("asint(" + val.code + ")") : val.code) + ";");
        } else {
          const std::string vt = VectorTypeName(ValueType::Uint32, count);
          ctx.Line("{");
          ctx.indent++;
          ctx.Line(vt + " _rv = " + val.code + ";");
          ctx.Line("uint _ra = " + FormatDwordIndex(addr, 0, ctx.mode) + ";");
          for (uint8_t i = 0; i < count; ++i) {
            const std::string rhs = std::string("_rv.") + LaneChar(i);
            ctx.Line(name + "[_ra + " + std::to_string(i) + "u] = " + (is_signed_arr ? ("asint(" + rhs + ")") : rhs) + ";");
          }
          ctx.indent--;
          ctx.Line("}");
        }
      } else {
        ctx.Line(name + ".Store" + LoadSuffix(count) + "(" + addr.code + ", " + val.code + ");");
      }
      return true;
    }

    case Op::LdStructured:
    case Op::LdStructuredS: {
      const bool is_status = (inst.opcode == Op::LdStructuredS);
      const uint32_t shift = is_status ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t idx_op_i = 1u + shift;
      const uint32_t off_op_i = 2u + shift;
      const uint32_t res_op_i = 3u + shift;
      const auto& idx_op = inst.operands[idx_op_i];
      const auto& off_op = inst.operands[off_op_i];
      const auto& res_op = inst.operands[res_op_i];
      const uint8_t mask = dst.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto idx =
          ReadOperandLane(idx_op, 0, ValueType::Uint32, inst_idx, idx_op_i, ctx);
      const auto off =
          ReadOperandLane(off_op, 0, ValueType::Uint32, inst_idx, off_op_i, ctx);
      const std::string name = ResOrUavName(res_op, inst_idx, res_op_i, ctx);
      if (is_status) {
        std::string elem_type = "uint";
        if (res_op.type == dxbc::OperandType::UnorderedAccessView) {
          if (const auto* u = ctx.layout.FindUav(res_op.Reg())) elem_type = u->elemTypeName;
        } else {
          if (const auto* s = ctx.layout.FindSrv(res_op.Reg())) elem_type = s->elemTypeName;
        }
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        ctx.Line(elem_type + " _ls = " + name + ".Load(" + idx.code + ", _ts);");
        if (dst.type != dxbc::OperandType::Null && count > 0) {
          std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
          bool first = true;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            if (!first) expr += ", ";
            first = false;
            const uint32_t lane_off = res_op.SourceLane(c);
            expr += "_ls.d[" + FormatDwordIndex(off, lane_off, ctx.mode) + "]";
          }
          if (count > 1) expr.push_back(')');
          WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                       inst_idx, 0, false, inst.preciseMask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::Uint32, 1, true, false, {}, false},
                     inst_idx, 1, false, inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
        return true;
      }
      const std::vector<bool>* typed_slots = nullptr;
      bool raw_mixed = false;
      if (IsTypedFieldStruct(res_op, ctx, typed_slots, raw_mixed) && !raw_mixed && off_op.type == dxbc::OperandType::Immediate32) {
        const uint32_t base_slot = off_op.imm32[0] / 4u;
        std::string expr =
            count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const uint32_t sl = base_slot + res_op.SourceLane(c);
          const std::string f = name + "[" + idx.code + "].f" + std::to_string(sl);
          expr += SlotIsSigned(*typed_slots, sl) ? ("asuint(" + f + ")") : f;
        }
        if (count > 1) expr.push_back(')');
        WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                     inst_idx, 0, false, inst.preciseMask, ctx);
        return true;
      }
      std::string expr =
          count == 1 ? "" : (VectorTypeName(ValueType::Uint32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint32_t lane_off = res_op.SourceLane(c);
        expr += name + "[" + idx.code + "].d[" + FormatDwordIndex(off, lane_off, ctx.mode) + "]";
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::Uint32, count, true, false, {}, false},
                   inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::StoreStructured: {
      const auto& dst_op = inst.operands[0];
      const auto& idx_op = inst.operands[1];
      const auto& off_op = inst.operands[2];
      const auto& val_op = inst.operands[3];
      const uint8_t mask = dst_op.writeMask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto idx =
          ReadOperandLane(idx_op, 0, ValueType::Uint32, inst_idx, 1, ctx);
      const auto off =
          ReadOperandLane(off_op, 0, ValueType::Uint32, inst_idx, 2, ctx);
      const auto val =
          ReadOperand(val_op, mask, ValueType::Uint32, inst_idx, 3, ctx);
      const std::string name = ResOrUavName(dst_op, inst_idx, 0, ctx);
      const std::vector<bool>* typed_slots = nullptr;
      bool raw_mixed = false;
      if (IsTypedFieldStruct(dst_op, ctx, typed_slots, raw_mixed) && !raw_mixed && off_op.type == dxbc::OperandType::Immediate32) {
        const uint32_t base_slot = off_op.imm32[0] / 4u;
        const std::string vt = VectorTypeName(ValueType::Uint32, count);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _sv = " + val.code + ";");
        ctx.Line("uint _si = " + idx.code + ";");
        for (uint8_t i = 0; i < count; ++i) {
          const uint32_t sl = base_slot + i;
          const std::string rhs =
              count == 1 ? "_sv" : ("_sv." + std::string(1, LaneChar(i)));
          const bool sg = SlotIsSigned(*typed_slots, sl);
          ctx.Line(name + "[_si].f" + std::to_string(sl) + " = " + (sg ? ("asint(" + rhs + ")") : rhs) + ";");
        }
        ctx.indent--;
        ctx.Line("}");
        return true;
      }
      if (count == 1) {
        ctx.Line(name + "[" + idx.code + "].d[" + FormatDwordIndex(off, 0, ctx.mode) + "] = " + val.code + ";");
      } else {
        const std::string vt = VectorTypeName(ValueType::Uint32, count);
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(vt + " _sv = " + val.code + ";");
        ctx.Line("uint _si = " + idx.code + ";");
        ctx.Line("uint _so = " + FormatDwordIndex(off, 0, ctx.mode) + ";");
        for (uint8_t i = 0; i < count; ++i) {
          ctx.Line(name + "[_si].d[_so + " + std::to_string(i) + "u] = _sv." + LaneChar(i) + ";");
        }
        ctx.indent--;
        ctx.Line("}");
      }
      return true;
    }

    case Op::StoreUavTyped: {
      const auto& uav_op = inst.operands[0];
      const auto& addr_op = inst.operands[1];
      const auto& val_op = inst.operands[2];
      const auto* uav = ctx.layout.FindUav(uav_op.Reg());
      ValueType elem_type = ValueType::Float32;
      if (uav) {
        if (uav->returnType == dxbc::ReturnType::Uint)
          elem_type = ValueType::Uint32;
        else if (uav->returnType == dxbc::ReturnType::Sint)
          elem_type = ValueType::Sint32;
        if (uav->isScalar && uav->hasSignedAtomic) elem_type = ValueType::Sint32;
      }
      const std::string coord = UavCoordExpr(addr_op, inst_idx, 1, uav, ctx);
      const auto val =
          (uav && uav->isScalar)
              ? ReadOperandLane(val_op, 0, elem_type, inst_idx, 2, ctx)
              : ReadOperand(val_op, 0xFu, elem_type, inst_idx, 2, ctx);
      ctx.Line(UavName(uav_op, inst_idx, 0, ctx) + "[" + coord + "] = " + val.code + ";");
      return true;
    }

    case Op::ImmAtomicAlloc: {
      const auto& dst = inst.operands[0];
      const auto& uav_op = inst.operands[1];
      WriteOperand(dst,
                   {UavName(uav_op, inst_idx, 1, ctx) + ".IncrementCounter()",
                    ValueType::Uint32,
                    1,
                    true,
                    false,
                    {},
                    false},
                   inst_idx, 0, false, inst.preciseMask, ctx);
      return true;
    }

    case Op::ImmAtomicConsume: {
      const auto& dst = inst.operands[0];
      const auto& uav_op = inst.operands[1];
      WriteOperand(dst,
                   {UavName(uav_op, inst_idx, 1, ctx) + ".DecrementCounter()",
                    ValueType::Uint32,
                    1,
                    true,
                    false,
                    {},
                    false},
                   inst_idx, 0, false, inst.preciseMask, ctx);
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
    case Op::ImmAtomicIMin:    {
      const char* fn = nullptr;
      bool is_signed = false, is_imm = false, is_cmp = false, is_exch = false;
      GetAtomicInfo(inst.opcode, fn, is_signed, is_imm, is_cmp, is_exch);
      (void)is_exch;
      const uint32_t res_idx = is_imm ? 1u : 0u;
      const uint32_t addr_idx = res_idx + 1u;
      const uint32_t val_idx = addr_idx + 1u;
      const auto& res_op = inst.operands[res_idx];
      bool target_signed = false, is_raw_uav = false;
      const std::string target = FormatAtomicTarget(
          res_op, inst.operands[addr_idx], inst_idx, res_idx, addr_idx, ctx,
          target_signed, is_raw_uav);
      const ValueType arg_type =
          (is_signed || target_signed) ? ValueType::Sint32 : ValueType::Uint32;
      const std::string arg_type_name = target_signed ? "int" : "uint";
      const std::string addr_str =
          is_raw_uav ? ReadOperandLane(inst.operands[addr_idx], 0,
                                       ValueType::Uint32, inst_idx, addr_idx, ctx)
                           .code
                     : "";

      auto emit_arg = [&](uint32_t op_i) {
        const auto a =
            ReadOperandLane(inst.operands[op_i], 0, arg_type, inst_idx, op_i, ctx);
        if (target_signed && a.type == ValueType::Uint32) return "asint(" + a.code + ")";
        if (!target_signed && a.type == ValueType::Sint32) return "asuint(" + a.code + ")";
        return a.code;
      };

      std::string call;
      if (is_raw_uav) {
        call = target + "." + fn + "(" + addr_str + ", " + emit_arg(val_idx);
      } else {
        call = std::string(fn) + "(" + target + ", " + emit_arg(val_idx);
      }
      if (is_cmp) call += ", " + emit_arg(val_idx + 1u);

      if (is_imm && inst.operands[0].type != dxbc::OperandType::Null) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(arg_type_name + " _ao = 0;");
        ctx.Line(call + ", _ao);");
        TypedExpr orig{"_ao", target_signed ? ValueType::Sint32 : ValueType::Uint32, 1, true, false, {}, false};
        WriteOperand(inst.operands[0], orig, inst_idx, 0, false,
                     inst.preciseMask, ctx);
        ctx.indent--;
        ctx.Line("}");
      } else if (is_imm) {
        ctx.Line("{");
        ctx.indent++;
        ctx.Line(arg_type_name + " _ao = 0;");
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
