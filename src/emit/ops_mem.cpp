// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

namespace dxbc2hlsl::emit {

namespace {

std::string UavName(const dxbc::Operand& op, uint32_t inst_idx, uint32_t op_idx,
                    EmitContext& ctx) {
  if (const auto* u = ctx.layout.FindUav(op.Reg())) {
    return FormatResourceAccess(u->name, op, u->bind_slot, u->upper_bound,
                                inst_idx, op_idx, ctx);
  }
  return "u" + std::to_string(op.Reg());
}

std::string SrvName(const dxbc::Operand& op, uint32_t inst_idx, uint32_t op_idx,
                    EmitContext& ctx) {
  if (const auto* s = ctx.layout.FindSrv(op.Reg())) {
    return FormatResourceAccess(s->name, op, s->bind_slot, s->upper_bound,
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
  if (op.type == dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY) {
    return TgsmName(op, ctx);
  }
  if (op.type == dxbc::OperandType::UNORDERED_ACCESS_VIEW) {
    return UavName(op, inst_idx, op_idx, ctx);
  }
  return SrvName(op, inst_idx, op_idx, ctx);
}

bool IsSimpleUintStoreValue(const dxbc::Operand& val_op, uint8_t mask,
                            uint32_t inst_idx, uint32_t val_op_idx,
                            const EmitContext& ctx) {
  if (ctx.mode != Mode::READABLE) return false;
  if (val_op.type == dxbc::OperandType::IMMEDIATE32 && val_op.modifier == dxbc::OperandModifier::NONE) {
    return true;
  }
  if (val_op.type != dxbc::OperandType::TEMP || val_op.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  const auto& pt = ctx.PhaseTypes();
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    const uint8_t sl = val_op.SourceLane(c);
    if (pt.GetFusedDefInst(inst_idx, val_op_idx, sl) >= 0) return false;
    if (pt.GetUseBank(inst_idx, val_op_idx, sl) != StorageBank::UINT32) {
      return false;
    }
  }
  return true;
}

bool IsConstDwordOffset(const TypedExpr& off, Mode mode) {
  return mode == Mode::READABLE && off.is_immediate && off.lanes == 1 && (off.imm_bits[0] % 4u) == 0u;
}

std::string FormatDwordIndex(const TypedExpr& byte_off, uint32_t lane_off,
                             Mode mode) {
  if (IsConstDwordOffset(byte_off, mode)) {
    return std::to_string((byte_off.imm_bits[0] >> 2) + lane_off) + "u";
  }
  std::string base =
      byte_off.is_atomic ? (byte_off.code + " >> 2") : ("(" + byte_off.code + ") >> 2");
  if (lane_off == 0u) return base;
  return "(" + base + ") + " + std::to_string(lane_off) + "u";
}

// Bit-exact simplification for dword index operands when byte_off is a fused
// `x << 2u` where the top 2 bits of `x` are provably zero:
//   - `((a >> k) << 2u) >> 2` == `a >> k` (for k >= 2, unsigned shift)
//   - `((a & m) << 2u) >> 2`  == `a & m`  (for m <= 0x3FFFFFFFu)
bool TryFormatProvablyDwordIndex(const dxbc::Operand& byte_off_op,
                                 uint32_t inst_idx, uint32_t op_idx,
                                 uint8_t addr_lane, uint32_t lane_off,
                                 EmitContext& ctx, std::string& out) {
  if (ctx.mode != Mode::READABLE || byte_off_op.type != dxbc::OperandType::TEMP || byte_off_op.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  const auto& pt = ctx.PhaseTypes();
  const auto& insts = ctx.shader.phases[ctx.phase_idx].insts;
  const uint8_t sl = byte_off_op.SourceLane(addr_lane);
  const int32_t shl_idx = pt.GetFusedDefInst(inst_idx, op_idx, sl);
  if (shl_idx < 0) return false;
  const auto& shl_i = insts[shl_idx];
  if (shl_i.opcode != dxbc::Opcode::I_SHL || shl_i.num_operands < 3) return false;
  if (shl_i.operands[2].type != dxbc::OperandType::IMMEDIATE32 || shl_i.operands[2].modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  const uint8_t shl_lane = shl_i.operands[0].write_mask & 1   ? 0
                           : shl_i.operands[0].write_mask & 2 ? 1
                           : shl_i.operands[0].write_mask & 4 ? 2
                                                              : 3;
  if ((shl_i.operands[2].imm32[shl_i.operands[2].SourceLane(shl_lane)] & 31u) != 2u) {
    return false;
  }
  const auto& x_op = shl_i.operands[1];
  if (x_op.type != dxbc::OperandType::TEMP || x_op.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  const int32_t inner_idx = pt.GetFusedDefInst(static_cast<uint32_t>(shl_idx), 1, x_op.SourceLane(shl_lane));
  if (inner_idx < 0) return false;
  const auto& inner_i = insts[inner_idx];
  bool safe = false;
  if (inner_i.opcode == dxbc::Opcode::U_SHR && inner_i.num_operands >= 3 && inner_i.operands[2].type == dxbc::OperandType::IMMEDIATE32 && inner_i.operands[2].modifier == dxbc::OperandModifier::NONE) {
    const uint8_t il = inner_i.operands[0].write_mask & 1   ? 0
                       : inner_i.operands[0].write_mask & 2 ? 1
                       : inner_i.operands[0].write_mask & 4 ? 2
                                                            : 3;
    const uint32_t k = inner_i.operands[2].imm32[inner_i.operands[2].SourceLane(il)] & 31u;
    safe = (k >= 2u);
  } else if (inner_i.opcode == dxbc::Opcode::AND && inner_i.num_operands >= 3) {
    const uint8_t il = inner_i.operands[0].write_mask & 1   ? 0
                       : inner_i.operands[0].write_mask & 2 ? 1
                       : inner_i.operands[0].write_mask & 4 ? 2
                                                            : 3;
    for (int s = 1; s <= 2; ++s) {
      if (inner_i.operands[s].type == dxbc::OperandType::IMMEDIATE32 && inner_i.operands[s].modifier == dxbc::OperandModifier::NONE && inner_i.operands[s].imm32[inner_i.operands[s].SourceLane(il)] <= 0x3FFFFFFFu) {
        safe = true;
        break;
      }
    }
  }
  if (!safe) return false;
  const auto inner_expr = FormatFusedExpr(static_cast<uint32_t>(inner_idx), ctx, x_op.SourceLane(shl_lane), ValueType::UINT32);
  const std::string base = StripOuterBalancedParens(inner_expr.code, ctx.mode);
  if (lane_off == 0u) {
    out = base;
  } else {
    out = "(" + base + ") + " + std::to_string(lane_off) + "u";
  }
  return true;
}

std::string FormatDwordIndexForOp(const dxbc::Operand& byte_off_op,
                                  const TypedExpr& byte_off, uint32_t inst_idx,
                                  uint32_t op_idx, uint8_t addr_lane,
                                  uint32_t lane_off, EmitContext& ctx) {
  std::string simplified;
  if (TryFormatProvablyDwordIndex(byte_off_op, inst_idx, op_idx, addr_lane, lane_off, ctx, simplified)) {
    return simplified;
  }
  return FormatDwordIndex(byte_off, lane_off, ctx.mode);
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
      case dxbc::ResourceDim::BUFFER:
      case dxbc::ResourceDim::TEXTURE1_D:
        lanes = 1;
        break;
      case dxbc::ResourceDim::TEXTURE1_D_ARRAY:
      case dxbc::ResourceDim::TEXTURE2_D:
        lanes = 2;
        break;
      case dxbc::ResourceDim::TEXTURE2_D_ARRAY:
      case dxbc::ResourceDim::TEXTURE3_D:
        lanes = 3;
        break;
      default:
        lanes = 2;
        break;
    }
  }
  const uint8_t mask = static_cast<uint8_t>((1u << lanes) - 1u);
  const auto expr =
      ReadOperand(addr_op, mask, ValueType::UINT32, inst_idx, op_idx, ctx);
  return StripTopLevelNegParens(ForceVectorCode(expr, lanes), ctx.mode);
}

bool IsTypedFieldStruct(const dxbc::Operand& op, EmitContext& ctx,
                        const std::vector<bool>*& out_slots,
                        bool& out_raw_mixed) {
  out_slots = nullptr;
  out_raw_mixed = false;
  if (op.type == dxbc::OperandType::UNORDERED_ACCESS_VIEW) {
    if (const auto* u = ctx.layout.FindUav(op.Reg())) {
      if (u->is_structured && u->has_signed_atomic) {
        out_slots = &u->signed_dword_slots;
        return true;
      }
    }
  } else if (op.type == dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY) {
    if (const auto* g = ctx.layout.FindTgsm(op.Reg())) {
      if (g->mode == analysis::TgsmMode::STRUCT_TYPED_FIELDS) {
        out_slots = &g->signed_dword_slots;
        return true;
      }
      if (g->mode == analysis::TgsmMode::RAW_MIXED_STRUCT) {
        out_slots = &g->signed_dword_slots;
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
  std::string name = ResOrUavName(dst_op, inst_idx, res_op_idx, ctx);

  if (dst_op.type == dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY) {
    const auto* g = ctx.layout.FindTgsm(dst_op.Reg());
    if (!g) return name + "[0]";
    if (g->mode == analysis::TgsmMode::STRUCT_TYPED_FIELDS) {
      const auto idx =
          ReadOperandLane(addr_op, 0, ValueType::UINT32, inst_idx, addr_op_idx, ctx);
      uint32_t byte_off = 0;
      ctx.layout.TryGetConstAddrOffset(ctx.phase_idx, inst_idx, addr_op_idx, 1, byte_off);
      const uint32_t slot = byte_off / 4u;
      out_is_signed_target = SlotIsSigned(g->signed_dword_slots, slot);
      return name + "[" + idx.code + "].f" + std::to_string(slot);
    }
    if (g->mode == analysis::TgsmMode::STRUCT_UINT_ARRAY) {
      const auto idx =
          ReadOperandLane(addr_op, 0, ValueType::UINT32, inst_idx, addr_op_idx, ctx);
      const auto off =
          ReadOperandLane(addr_op, 1, ValueType::UINT32, inst_idx, addr_op_idx, ctx);
      return name + "[" + idx.code + "].d[" + FormatDwordIndexForOp(addr_op, off, inst_idx, addr_op_idx, 1, 0, ctx) + "]";
    }
    if (g->mode == analysis::TgsmMode::RAW_MIXED_STRUCT) {
      uint32_t byte_off = 0;
      ctx.layout.TryGetConstAddrOffset(ctx.phase_idx, inst_idx, addr_op_idx, 0, byte_off);
      const uint32_t slot = byte_off / 4u;
      out_is_signed_target = SlotIsSigned(g->signed_dword_slots, slot);
      return name + ".f" + std::to_string(slot);
    }
    if (g->mode == analysis::TgsmMode::RAW_SINT_ARRAY) {
      out_is_signed_target = true;
    }
    const auto addr =
        ReadOperandLane(addr_op, 0, ValueType::UINT32, inst_idx, addr_op_idx, ctx);
    return name + "[" + FormatDwordIndexForOp(addr_op, addr, inst_idx, addr_op_idx, 0, 0, ctx) + "]";
  }

  if (const auto* uav = ctx.layout.FindUav(dst_op.Reg())) {
    if (uav->is_raw) {
      out_is_raw_uav = true;
      return name;
    }
    if (uav->is_structured) {
      const auto idx =
          ReadOperandLane(addr_op, 0, ValueType::UINT32, inst_idx, addr_op_idx, ctx);
      if (uav->has_signed_atomic) {
        uint32_t byte_off = 0;
        ctx.layout.TryGetConstAddrOffset(ctx.phase_idx, inst_idx, addr_op_idx, 1, byte_off);
        const uint32_t slot = byte_off / 4u;
        out_is_signed_target = SlotIsSigned(uav->signed_dword_slots, slot);
        return name + "[" + idx.code + "].f" + std::to_string(slot);
      }
      const auto off =
          ReadOperandLane(addr_op, 1, ValueType::UINT32, inst_idx, addr_op_idx, ctx);
      return name + "[" + idx.code + "].d[" + FormatDwordIndexForOp(addr_op, off, inst_idx, addr_op_idx, 1, 0, ctx) + "]";
    }
    out_is_signed_target = (uav->has_signed_atomic || uav->return_type == dxbc::ReturnType::SINT);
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
    case Op::ATOMIC_I_ADD: fn = "InterlockedAdd"; break;
    case Op::ATOMIC_AND:   fn = "InterlockedAnd"; break;
    case Op::ATOMIC_OR:    fn = "InterlockedOr"; break;
    case Op::ATOMIC_XOR:   fn = "InterlockedXor"; break;
    case Op::ATOMIC_U_MAX: fn = "InterlockedMax"; break;
    case Op::ATOMIC_U_MIN: fn = "InterlockedMin"; break;
    case Op::ATOMIC_I_MAX:
      fn = "InterlockedMax";
      is_signed = true;
      break;
    case Op::ATOMIC_I_MIN:
      fn = "InterlockedMin";
      is_signed = true;
      break;
    case Op::ATOMIC_CMP_STORE:
      fn = "InterlockedCompareStore";
      is_cmp = true;
      break;
    case Op::IMM_ATOMIC_I_ADD:
      fn = "InterlockedAdd";
      is_imm = true;
      break;
    case Op::IMM_ATOMIC_AND:
      fn = "InterlockedAnd";
      is_imm = true;
      break;
    case Op::IMM_ATOMIC_OR:
      fn = "InterlockedOr";
      is_imm = true;
      break;
    case Op::IMM_ATOMIC_XOR:
      fn = "InterlockedXor";
      is_imm = true;
      break;
    case Op::IMM_ATOMIC_EXCH:
      fn = "InterlockedExchange";
      is_imm = true;
      is_exch = true;
      break;
    case Op::IMM_ATOMIC_CMP_EXCH:
      fn = "InterlockedCompareExchange";
      is_imm = true;
      is_cmp = true;
      break;
    case Op::IMM_ATOMIC_U_MAX:
      fn = "InterlockedMax";
      is_imm = true;
      break;
    case Op::IMM_ATOMIC_U_MIN:
      fn = "InterlockedMin";
      is_imm = true;
      break;
    case Op::IMM_ATOMIC_I_MAX:
      fn = "InterlockedMax";
      is_imm = true;
      is_signed = true;
      break;
    case Op::IMM_ATOMIC_I_MIN:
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
    case Op::SYNC: {
      const bool t = (inst.sync_flags & dxbc::sync_flags::THREADS_IN_GROUP) != 0;
      const bool g = (inst.sync_flags & dxbc::sync_flags::TGSM_MEMORY) != 0;
      const bool ug = (inst.sync_flags & dxbc::sync_flags::UAV_MEMORY_GROUP) != 0;
      const bool u = (inst.sync_flags & dxbc::sync_flags::UAV_MEMORY_GLOBAL) != 0;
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

    case Op::LD_RAW:
    case Op::LD_RAW_S: {
      const bool is_status = (inst.opcode == Op::LD_RAW_S);
      const uint32_t shift = is_status ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t addr_idx = 1u + shift;
      const uint32_t res_idx = 2u + shift;
      const auto& addr_op = inst.operands[addr_idx];
      const auto& res_op = inst.operands[res_idx];
      const uint8_t mask = dst.write_mask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto addr =
          ReadOperandLane(addr_op, 0, ValueType::UINT32, inst_idx, addr_idx, ctx);
      const std::string name = ResOrUavName(res_op, inst_idx, res_idx, ctx);
      if (res_op.type == dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY) {
        const auto* g = ctx.layout.FindTgsm(res_op.Reg());
        if (g && g->mode == analysis::TgsmMode::RAW_MIXED_STRUCT) {
          uint32_t base_slot = 0;
          if (addr_op.type == dxbc::OperandType::IMMEDIATE32) {
            base_slot = addr_op.imm32[0] / 4u;
          }
          std::string expr =
              count == 1 ? "" : (VectorTypeName(ValueType::UINT32, count) + "(");
          bool first = true;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            if (!first) expr += ", ";
            first = false;
            const uint32_t sl = base_slot + res_op.SourceLane(c);
            const std::string f = name + ".f" + std::to_string(sl);
            expr += SlotIsSigned(g->signed_dword_slots, sl) ? ("asuint(" + f + ")") : f;
          }
          if (count > 1) expr.push_back(')');
          WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}},
                       inst_idx, 0, false, inst.precise_mask, ctx);
          return true;
        }
        const bool is_signed_arr =
            (g && g->mode == analysis::TgsmMode::RAW_SINT_ARRAY);
        std::string expr =
            count == 1 ? "" : (VectorTypeName(ValueType::UINT32, count) + "(");
        bool first = true;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          if (!first) expr += ", ";
          first = false;
          const uint32_t lane_off = res_op.SourceLane(c);
          std::string e =
              name + "[" + FormatDwordIndexForOp(addr_op, addr, inst_idx, addr_idx, 0, lane_off, ctx) + "]";
          expr += is_signed_arr ? ("asuint(" + e + ")") : e;
        }
        if (count > 1) expr.push_back(')');
        WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}},
                     inst_idx, 0, false, inst.precise_mask, ctx);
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
            WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}},
                         inst_idx, 0, false, inst.precise_mask, ctx);
          }
          WriteOperand(inst.operands[1], {"_ts", ValueType::UINT32, 1, true, false, {}},
                       inst_idx, 1, false, inst.precise_mask, ctx);
          ctx.indent--;
          ctx.Line("}");
        } else {
          std::string expr =
              name + ".Load" + LoadSuffix(load_count) + "(" + addr.code + ")";
          if (!is_identity) expr += "." + swiz;
          WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}},
                       inst_idx, 0, false, inst.precise_mask, ctx);
        }
      }
      return true;
    }

    case Op::STORE_RAW: {
      const auto& dst_op = inst.operands[0];
      const auto& addr_op = inst.operands[1];
      const auto& val_op = inst.operands[2];
      const uint8_t mask = dst_op.write_mask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto addr =
          ReadOperandLane(addr_op, 0, ValueType::UINT32, inst_idx, 1, ctx);
      const auto val =
          ReadOperand(val_op, mask, ValueType::UINT32, inst_idx, 2, ctx);
      const std::string name = ResOrUavName(dst_op, inst_idx, 0, ctx);
      if (dst_op.type == dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY) {
        const auto* g = ctx.layout.FindTgsm(dst_op.Reg());
        if (g && g->mode == analysis::TgsmMode::RAW_MIXED_STRUCT) {
          uint32_t base_slot = 0;
          if (addr_op.type == dxbc::OperandType::IMMEDIATE32) {
            base_slot = addr_op.imm32[0] / 4u;
          }
          const bool simple_val =
              IsSimpleUintStoreValue(val_op, mask, inst_idx, 2, ctx);
          std::vector<std::string> lane_vals;
          if (simple_val) {
            for (uint8_t c = 0; c < 4; ++c) {
              if ((mask & (1u << c)) == 0) continue;
              lane_vals.push_back(
                  ReadOperandLane(val_op, c, ValueType::UINT32, inst_idx, 2, ctx).code);
            }
          } else {
            const std::string vt = VectorTypeName(ValueType::UINT32, count);
            ctx.Line("{");
            ctx.indent++;
            ctx.Line(vt + " _rv = " + val.code + ";");
          }
          for (uint8_t i = 0; i < count; ++i) {
            const uint32_t sl = base_slot + i;
            const std::string rhs =
                simple_val
                    ? lane_vals[i]
                    : (count == 1 ? "_rv" : ("_rv." + std::string(1, LaneChar(i))));
            const bool sg = SlotIsSigned(g->signed_dword_slots, sl);
            ctx.Line(name + ".f" + std::to_string(sl) + " = " + (sg ? ("asint(" + rhs + ")") : rhs) + ";");
          }
          if (!simple_val) {
            ctx.indent--;
            ctx.Line("}");
          }
          return true;
        }
        const bool is_signed_arr =
            (g && g->mode == analysis::TgsmMode::RAW_SINT_ARRAY);
        if (count == 1) {
          ctx.Line(name + "[" + FormatDwordIndexForOp(addr_op, addr, inst_idx, 1, 0, 0, ctx) + "] = " + (is_signed_arr ? ("asint(" + val.code + ")") : val.code) + ";");
        } else {
          const bool simple_val =
              IsSimpleUintStoreValue(val_op, mask, inst_idx, 2, ctx);
          const bool simple_addr = IsConstDwordOffset(addr, ctx.mode);
          const bool need_block = (!simple_val || !simple_addr);
          std::vector<std::string> lane_vals;
          if (simple_val) {
            for (uint8_t c = 0; c < 4; ++c) {
              if ((mask & (1u << c)) == 0) continue;
              lane_vals.push_back(
                  ReadOperandLane(val_op, c, ValueType::UINT32, inst_idx, 2, ctx).code);
            }
          }
          if (need_block) {
            ctx.Line("{");
            ctx.indent++;
          }
          if (!simple_val) {
            const std::string vt = VectorTypeName(ValueType::UINT32, count);
            ctx.Line(vt + " _rv = " + val.code + ";");
          }
          if (!simple_addr) {
            ctx.Line("uint _ra = " + FormatDwordIndexForOp(addr_op, addr, inst_idx, 1, 0, 0, ctx) + ";");
          }
          for (uint8_t i = 0; i < count; ++i) {
            const std::string rhs =
                simple_val ? lane_vals[i] : (std::string("_rv.") + LaneChar(i));
            const std::string dst_idx =
                simple_addr ? FormatDwordIndex(addr, i, ctx.mode)
                            : (i == 0 ? std::string("_ra") : ("_ra + " + std::to_string(i) + "u"));
            std::string line = name;
            line.push_back('[');
            line += dst_idx;
            line += "] = ";
            if (is_signed_arr) {
              line += "asint(";
              line += rhs;
              line.push_back(')');
            } else {
              line += rhs;
            }
            line.push_back(';');
            ctx.Line(line);
          }
          if (need_block) {
            ctx.indent--;
            ctx.Line("}");
          }
        }
      } else {
        ctx.Line(name + ".Store" + LoadSuffix(count) + "(" + addr.code + ", " + val.code + ");");
      }
      return true;
    }

    case Op::LD_STRUCTURED:
    case Op::LD_STRUCTURED_S: {
      const bool is_status = (inst.opcode == Op::LD_STRUCTURED_S);
      const uint32_t shift = is_status ? 1u : 0u;
      const auto& dst = inst.operands[0];
      const uint32_t idx_op_i = 1u + shift;
      const uint32_t off_op_i = 2u + shift;
      const uint32_t res_op_i = 3u + shift;
      const auto& idx_op = inst.operands[idx_op_i];
      const auto& off_op = inst.operands[off_op_i];
      const auto& res_op = inst.operands[res_op_i];
      const uint8_t mask = dst.write_mask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto idx =
          ReadOperandLane(idx_op, 0, ValueType::UINT32, inst_idx, idx_op_i, ctx);
      const auto off =
          ReadOperandLane(off_op, 0, ValueType::UINT32, inst_idx, off_op_i, ctx);
      const std::string name = ResOrUavName(res_op, inst_idx, res_op_i, ctx);
      if (is_status) {
        std::string elem_type = "uint";
        if (res_op.type == dxbc::OperandType::UNORDERED_ACCESS_VIEW) {
          if (const auto* u = ctx.layout.FindUav(res_op.Reg())) elem_type = u->elem_type_name;
        } else {
          if (const auto* s = ctx.layout.FindSrv(res_op.Reg())) elem_type = s->elem_type_name;
        }
        ctx.Line("{");
        ctx.indent++;
        ctx.Line("uint _ts = 0u;");
        ctx.Line(elem_type + " _ls = " + name + ".Load(" + idx.code + ", _ts);");
        if (dst.type != dxbc::OperandType::Null && count > 0) {
          std::string expr = count == 1 ? "" : (VectorTypeName(ValueType::UINT32, count) + "(");
          bool first = true;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            if (!first) expr += ", ";
            first = false;
            const uint32_t lane_off = res_op.SourceLane(c);
            expr += "_ls.d[" + FormatDwordIndexForOp(off_op, off, inst_idx, off_op_i, 0, lane_off, ctx) + "]";
          }
          if (count > 1) expr.push_back(')');
          WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}},
                       inst_idx, 0, false, inst.precise_mask, ctx);
        }
        WriteOperand(inst.operands[1], {"_ts", ValueType::UINT32, 1, true, false, {}},
                     inst_idx, 1, false, inst.precise_mask, ctx);
        ctx.indent--;
        ctx.Line("}");
        return true;
      }
      const std::vector<bool>* typed_slots = nullptr;
      bool raw_mixed = false;
      if (IsTypedFieldStruct(res_op, ctx, typed_slots, raw_mixed) && !raw_mixed && off_op.type == dxbc::OperandType::IMMEDIATE32) {
        const uint32_t base_slot = off_op.imm32[0] / 4u;
        std::string expr =
            count == 1 ? "" : (VectorTypeName(ValueType::UINT32, count) + "(");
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
        WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}},
                     inst_idx, 0, false, inst.precise_mask, ctx);
        return true;
      }
      std::string expr =
          count == 1 ? "" : (VectorTypeName(ValueType::UINT32, count) + "(");
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        if (!first) expr += ", ";
        first = false;
        const uint32_t lane_off = res_op.SourceLane(c);
        expr += name + "[" + idx.code + "].d[" + FormatDwordIndexForOp(off_op, off, inst_idx, off_op_i, 0, lane_off, ctx) + "]";
      }
      if (count > 1) expr.push_back(')');
      WriteOperand(dst, {expr, ValueType::UINT32, count, true, false, {}},
                   inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }

    case Op::STORE_STRUCTURED: {
      const auto& dst_op = inst.operands[0];
      const auto& idx_op = inst.operands[1];
      const auto& off_op = inst.operands[2];
      const auto& val_op = inst.operands[3];
      const uint8_t mask = dst_op.write_mask & 0xFu;
      const uint8_t count = MaskLaneCount(mask);
      const auto idx =
          ReadOperandLane(idx_op, 0, ValueType::UINT32, inst_idx, 1, ctx);
      const auto off =
          ReadOperandLane(off_op, 0, ValueType::UINT32, inst_idx, 2, ctx);
      const auto val =
          ReadOperand(val_op, mask, ValueType::UINT32, inst_idx, 3, ctx);
      const std::string name = ResOrUavName(dst_op, inst_idx, 0, ctx);
      const std::vector<bool>* typed_slots = nullptr;
      bool raw_mixed = false;
      if (IsTypedFieldStruct(dst_op, ctx, typed_slots, raw_mixed) && !raw_mixed && off_op.type == dxbc::OperandType::IMMEDIATE32) {
        const uint32_t base_slot = off_op.imm32[0] / 4u;
        const bool simple_val =
            IsSimpleUintStoreValue(val_op, mask, inst_idx, 3, ctx);
        const bool simple_idx = (ctx.mode == Mode::READABLE && idx.is_atomic);
        const bool need_block = (!simple_val || !simple_idx);
        std::vector<std::string> lane_vals;
        if (simple_val) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            lane_vals.push_back(
                ReadOperandLane(val_op, c, ValueType::UINT32, inst_idx, 3, ctx).code);
          }
        }
        if (need_block) {
          ctx.Line("{");
          ctx.indent++;
        }
        if (!simple_val) {
          const std::string vt = VectorTypeName(ValueType::UINT32, count);
          ctx.Line(vt + " _sv = " + val.code + ";");
        }
        if (!simple_idx) {
          ctx.Line("uint _si = " + idx.code + ";");
        }
        const std::string idx_expr = simple_idx ? idx.code : "_si";
        for (uint8_t i = 0; i < count; ++i) {
          const uint32_t sl = base_slot + i;
          const std::string rhs =
              simple_val
                  ? lane_vals[i]
                  : (count == 1 ? "_sv" : ("_sv." + std::string(1, LaneChar(i))));
          const bool sg = SlotIsSigned(*typed_slots, sl);
          std::string line = name;
          line.push_back('[');
          line += idx_expr;
          line += "].f";
          line += std::to_string(sl);
          line += " = ";
          if (sg) {
            line += "asint(";
            line += rhs;
            line.push_back(')');
          } else {
            line += rhs;
          }
          line.push_back(';');
          ctx.Line(line);
        }
        if (need_block) {
          ctx.indent--;
          ctx.Line("}");
        }
        return true;
      }
      if (count == 1) {
        ctx.Line(name + "[" + idx.code + "].d[" + FormatDwordIndexForOp(off_op, off, inst_idx, 2, 0, 0, ctx) + "] = " + val.code + ";");
      } else {
        const bool simple_val =
            IsSimpleUintStoreValue(val_op, mask, inst_idx, 3, ctx);
        const bool simple_idx = (ctx.mode == Mode::READABLE && idx.is_atomic);
        const bool simple_off = IsConstDwordOffset(off, ctx.mode);
        const bool need_block = (!simple_val || !simple_idx || !simple_off);
        std::vector<std::string> lane_vals;
        if (simple_val) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            lane_vals.push_back(
                ReadOperandLane(val_op, c, ValueType::UINT32, inst_idx, 3, ctx).code);
          }
        }
        if (need_block) {
          ctx.Line("{");
          ctx.indent++;
        }
        if (!simple_val) {
          const std::string vt = VectorTypeName(ValueType::UINT32, count);
          ctx.Line(vt + " _sv = " + val.code + ";");
        }
        if (!simple_idx) {
          ctx.Line("uint _si = " + idx.code + ";");
        }
        if (!simple_off) {
          ctx.Line("uint _so = " + FormatDwordIndexForOp(off_op, off, inst_idx, 2, 0, 0, ctx) + ";");
        }
        const std::string idx_expr = simple_idx ? idx.code : "_si";
        for (uint8_t i = 0; i < count; ++i) {
          const std::string rhs =
              simple_val ? lane_vals[i] : (std::string("_sv.") + LaneChar(i));
          const std::string off_expr =
              simple_off ? FormatDwordIndex(off, i, ctx.mode)
                         : (i == 0 ? std::string("_so") : ("_so + " + std::to_string(i) + "u"));
          std::string line = name;
          line.push_back('[');
          line += idx_expr;
          line += "].d[";
          line += off_expr;
          line += "] = ";
          line += rhs;
          line.push_back(';');
          ctx.Line(line);
        }
        if (need_block) {
          ctx.indent--;
          ctx.Line("}");
        }
      }
      return true;
    }

    case Op::STORE_UAV_TYPED: {
      const auto& uav_op = inst.operands[0];
      const auto& addr_op = inst.operands[1];
      const auto& val_op = inst.operands[2];
      const auto* uav = ctx.layout.FindUav(uav_op.Reg());
      ValueType elem_type = ValueType::FLOAT32;
      if (uav) {
        if (uav->return_type == dxbc::ReturnType::UINT)
          elem_type = ValueType::UINT32;
        else if (uav->return_type == dxbc::ReturnType::SINT)
          elem_type = ValueType::SINT32;
        if (uav->is_scalar && uav->has_signed_atomic) elem_type = ValueType::SINT32;
      }
      const std::string coord = UavCoordExpr(addr_op, inst_idx, 1, uav, ctx);
      const auto val =
          (uav && uav->is_scalar)
              ? ReadOperandLane(val_op, 0, elem_type, inst_idx, 2, ctx)
              : ReadOperand(val_op, 0xFu, elem_type, inst_idx, 2, ctx);
      ctx.Line(UavName(uav_op, inst_idx, 0, ctx) + "[" + coord + "] = " + val.code + ";");
      return true;
    }

    case Op::IMM_ATOMIC_ALLOC: {
      const auto& dst = inst.operands[0];
      const auto& uav_op = inst.operands[1];
      WriteOperand(dst,
                   {UavName(uav_op, inst_idx, 1, ctx) + ".IncrementCounter()",
                    ValueType::UINT32,
                    1,
                    true,
                    false,
                    {}},
                   inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }

    case Op::IMM_ATOMIC_CONSUME: {
      const auto& dst = inst.operands[0];
      const auto& uav_op = inst.operands[1];
      WriteOperand(dst,
                   {UavName(uav_op, inst_idx, 1, ctx) + ".DecrementCounter()",
                    ValueType::UINT32,
                    1,
                    true,
                    false,
                    {}},
                   inst_idx, 0, false, inst.precise_mask, ctx);
      return true;
    }

    case Op::ATOMIC_I_ADD:
    case Op::ATOMIC_AND:
    case Op::ATOMIC_OR:
    case Op::ATOMIC_XOR:
    case Op::ATOMIC_U_MAX:
    case Op::ATOMIC_U_MIN:
    case Op::ATOMIC_I_MAX:
    case Op::ATOMIC_I_MIN:
    case Op::ATOMIC_CMP_STORE:
    case Op::IMM_ATOMIC_I_ADD:
    case Op::IMM_ATOMIC_AND:
    case Op::IMM_ATOMIC_OR:
    case Op::IMM_ATOMIC_XOR:
    case Op::IMM_ATOMIC_EXCH:
    case Op::IMM_ATOMIC_CMP_EXCH:
    case Op::IMM_ATOMIC_U_MAX:
    case Op::IMM_ATOMIC_U_MIN:
    case Op::IMM_ATOMIC_I_MAX:
    case Op::IMM_ATOMIC_I_MIN:    {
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
          (is_signed || target_signed) ? ValueType::SINT32 : ValueType::UINT32;
      const std::string arg_type_name = target_signed ? "int" : "uint";
      const std::string addr_str =
          is_raw_uav ? ReadOperandLane(inst.operands[addr_idx], 0,
                                       ValueType::UINT32, inst_idx, addr_idx, ctx)
                           .code
                     : "";

      auto emit_arg = [&](uint32_t op_i) {
        const auto a =
            ReadOperandLane(inst.operands[op_i], 0, arg_type, inst_idx, op_i, ctx);
        if (target_signed && a.type == ValueType::UINT32) return "asint(" + a.code + ")";
        if (!target_signed && a.type == ValueType::SINT32) return "asuint(" + a.code + ")";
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
        TypedExpr orig{"_ao", target_signed ? ValueType::SINT32 : ValueType::UINT32, 1, true, false, {}};
        WriteOperand(inst.operands[0], orig, inst_idx, 0, false,
                     inst.precise_mask, ctx);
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
