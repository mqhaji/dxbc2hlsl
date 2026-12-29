// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/resources.h"
#include "analysis/types.h"

#include <algorithm>
#include <unordered_map>

namespace dxbc2hlsl::analysis {

namespace {

bool IsIntegerOpcodeUse(dxbc::Opcode op, uint32_t operand_idx) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::I_ADD:
    case Op::I_MAD:
    case Op::I_MAX:
    case Op::I_MIN:
    case Op::I_MUL:
    case Op::I_NEG:
    case Op::I_SHL:
    case Op::I_SHR:
    case Op::I_EQ:
    case Op::I_NE:
    case Op::I_GE:
    case Op::I_LT:
    case Op::ITO_F:
    case Op::U_ADD_C:
    case Op::U_SUB_B:
    case Op::U_DIV:
    case Op::U_MUL:
    case Op::U_MAD:
    case Op::U_MAX:
    case Op::U_MIN:
    case Op::U_SHR:
    case Op::U_LT:
    case Op::U_GE:
    case Op::UTO_F:
    case Op::AND:
    case Op::OR:
    case Op::XOR:
    case Op::NOT:
    case Op::COUNT_BITS:
    case Op::BF_REV:
    case Op::FIRST_BIT_HI:
    case Op::FIRST_BIT_LO:
    case Op::FIRST_BIT_S_HI:
    case Op::U_BFE:
    case Op::I_BFE:
    case Op::BFI:
    case Op::MSAD:
    case Op::F16TO_F32:
      return operand_idx >= 1;
    case Op::LD_RAW:
    case Op::STORE_RAW:
    case Op::LD_STRUCTURED:
    case Op::STORE_STRUCTURED:
    case Op::LD_UAV_TYPED:
    case Op::STORE_UAV_TYPED:
      return operand_idx >= 1;
    default:
      return false;
  }
}

bool IsIntegerOpcodeDef(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::I_ADD:
    case Op::I_MAD:
    case Op::I_MAX:
    case Op::I_MIN:
    case Op::I_MUL:
    case Op::I_NEG:
    case Op::I_SHL:
    case Op::I_SHR:
    case Op::I_EQ:
    case Op::I_NE:
    case Op::I_GE:
    case Op::I_LT:
    case Op::FTO_I:
    case Op::FTO_U:
    case Op::F32TO_F16:
    case Op::U_ADD_C:
    case Op::U_SUB_B:
    case Op::U_DIV:
    case Op::U_MUL:
    case Op::U_MAD:
    case Op::U_MAX:
    case Op::U_MIN:
    case Op::U_SHR:
    case Op::U_LT:
    case Op::U_GE:
    case Op::AND:
    case Op::OR:
    case Op::XOR:
    case Op::NOT:
    case Op::COUNT_BITS:
    case Op::BF_REV:
    case Op::FIRST_BIT_HI:
    case Op::FIRST_BIT_LO:
    case Op::FIRST_BIT_S_HI:
    case Op::U_BFE:
    case Op::I_BFE:
    case Op::BFI:
    case Op::MSAD:
    case Op::EQ:
    case Op::NE:
    case Op::GE:
    case Op::LT:
    case Op::LD_RAW:
    case Op::ATOMIC_AND:
    case Op::ATOMIC_OR:
    case Op::ATOMIC_XOR:
    case Op::ATOMIC_I_ADD:
    case Op::ATOMIC_I_MAX:
    case Op::ATOMIC_I_MIN:
    case Op::ATOMIC_U_MAX:
    case Op::ATOMIC_U_MIN:
    case Op::IMM_ATOMIC_ALLOC:
    case Op::IMM_ATOMIC_CONSUME:
    case Op::IMM_ATOMIC_I_ADD:
    case Op::IMM_ATOMIC_AND:
    case Op::IMM_ATOMIC_OR:
    case Op::IMM_ATOMIC_XOR:
    case Op::IMM_ATOMIC_EXCH:
    case Op::IMM_ATOMIC_CMP_EXCH:
    case Op::IMM_ATOMIC_I_MAX:
    case Op::IMM_ATOMIC_I_MIN:
    case Op::IMM_ATOMIC_U_MAX:
    case Op::IMM_ATOMIC_U_MIN:
    case Op::BUF_INFO:
    case Op::SAMPLE_INFO:
      return true;
    default:
      return false;
  }
}

bool IsAnyAtomicOpcode(dxbc::Opcode op, bool& is_imm, bool& is_signed_min_max,
                       bool& is_unsigned_min_max) {
  using Op = dxbc::Opcode;
  is_imm = false;
  is_signed_min_max = false;
  is_unsigned_min_max = false;
  switch (op) {
    case Op::ATOMIC_I_MIN:
    case Op::ATOMIC_I_MAX:
      is_signed_min_max = true;
      return true;
    case Op::ATOMIC_U_MIN:
    case Op::ATOMIC_U_MAX:
      is_unsigned_min_max = true;
      return true;
    case Op::ATOMIC_AND:
    case Op::ATOMIC_OR:
    case Op::ATOMIC_XOR:
    case Op::ATOMIC_I_ADD:
    case Op::ATOMIC_CMP_STORE:
      return true;
    case Op::IMM_ATOMIC_I_MIN:
    case Op::IMM_ATOMIC_I_MAX:
      is_imm = true;
      is_signed_min_max = true;
      return true;
    case Op::IMM_ATOMIC_U_MIN:
    case Op::IMM_ATOMIC_U_MAX:
      is_imm = true;
      is_unsigned_min_max = true;
      return true;
    case Op::IMM_ATOMIC_I_ADD:
    case Op::IMM_ATOMIC_AND:
    case Op::IMM_ATOMIC_OR:
    case Op::IMM_ATOMIC_XOR:
    case Op::IMM_ATOMIC_EXCH:
    case Op::IMM_ATOMIC_CMP_EXCH:
    case Op::IMM_ATOMIC_ALLOC:
    case Op::IMM_ATOMIC_CONSUME:
      is_imm = true;
      return true;
    default:
      return false;
  }
}

}  // namespace

void AnalyzeIcbAndIndexableTemps(const dxbc::DecodedShader& shader,
                                 ShaderLayout& layout) {
  for (const auto& v : shader.icb) {
    for (uint32_t w : v) {
      if (IsSubnormalOrRawIntBits(w)) {
        layout.icb_storage_type = ValueType::UINT32;
        break;
      }
    }
  }

  for (size_t p_idx = 0; p_idx < shader.phases.size(); ++p_idx) {
    const auto& phase = shader.phases[p_idx];
    for (const auto& inst : phase.insts) {
      for (uint32_t i = 0; i < inst.num_operands; ++i) {
        const auto& op = inst.operands[i];
        if (op.type == dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER) {
          if (IsIntegerOpcodeUse(inst.opcode, i)) {
            layout.icb_storage_type = ValueType::UINT32;
          }
        }
        if (op.type == dxbc::OperandType::INDEXABLE_TEMP) {
          const uint32_t reg = op.Reg();
          for (auto& xt : layout.indexable_temps) {
            if (xt.reg != reg || xt.phase_idx != p_idx) continue;
            if (i == 0 && IsIntegerOpcodeDef(inst.opcode)) {
              xt.storage_type = ValueType::UINT32;
            } else if (i == 0 && inst.opcode == dxbc::Opcode::MOV && inst.num_operands >= 2) {
              const auto& src = inst.operands[1];
              if (src.type == dxbc::OperandType::IMMEDIATE32) {
                for (int c = 0; c < 4; ++c) {
                  if (IsSubnormalOrRawIntBits(src.imm32[c])) {
                    xt.storage_type = ValueType::UINT32;
                  }
                }
              }
            } else if (IsIntegerOpcodeUse(inst.opcode, i)) {
              xt.storage_type = ValueType::UINT32;
            }
          }
        }
      }
    }
  }
}

void MarkShadowSamplers(const dxbc::DecodedShader& shader,
                        ShaderLayout& layout) {
  for (const auto& phase : shader.phases) {
    for (const auto& inst : phase.insts) {
      if (inst.opcode == dxbc::Opcode::SAMPLE_C || inst.opcode == dxbc::Opcode::SAMPLE_C_LZ || inst.opcode == dxbc::Opcode::SAMPLE_C_LZ_S || inst.opcode == dxbc::Opcode::SAMPLE_C_CL_S || inst.opcode == dxbc::Opcode::GATHER4_C || inst.opcode == dxbc::Opcode::GATHER4_CS || inst.opcode == dxbc::Opcode::GATHER4_PO_C || inst.opcode == dxbc::Opcode::GATHER4_PO_CS) {
        for (uint32_t i = 0; i < inst.num_operands; ++i) {
          if (inst.operands[i].type == dxbc::OperandType::RESOURCE) {
            const uint32_t rid = inst.operands[i].Reg();
            for (auto& srv : layout.srvs) {
              if (srv.range_id == rid) srv.is_shadow = true;
            }
          }
        }
      }
    }
  }
}

void AnalyzeUavAndTgsmAtomics(const dxbc::DecodedShader& shader,
                              ShaderLayout& layout) {
  constexpr uint64_t k_max_slot_count = 16384ull;
  for (auto& u : layout.uavs) {
    if (u.is_structured) {
      const uint64_t raw_dwords = (static_cast<uint64_t>(u.stride) + 3ull) / 4ull;
      const uint32_t dwords = static_cast<uint32_t>(std::clamp<uint64_t>(raw_dwords, 1ull, k_max_slot_count));
      u.signed_dword_slots.assign(dwords, false);
    }
  }
  for (auto& g : layout.tgsm) {
    const uint64_t raw_dwords =
        g.is_structured
            ? (static_cast<uint64_t>(g.stride) + 3ull) / 4ull
            : (static_cast<uint64_t>(g.stride) * static_cast<uint64_t>(g.count) + 3ull) / 4ull;
    const uint32_t dwords = static_cast<uint32_t>(std::clamp<uint64_t>(raw_dwords, 1ull, k_max_slot_count));
    g.signed_dword_slots.assign(dwords, false);
  }

  auto make_key = [](size_t p_idx, uint32_t i_idx, uint32_t op_idx, uint8_t lane) {
    return (static_cast<uint64_t>(p_idx) << 32) | (static_cast<uint64_t>(i_idx) << 8) | (static_cast<uint64_t>(op_idx & 0xFu) << 2) | static_cast<uint64_t>(lane & 3u);
  };

  for (size_t p_idx = 0; p_idx < shader.phases.size(); ++p_idx) {
    const auto& phase = shader.phases[p_idx];
    std::unordered_map<uint64_t, uint32_t> temp_const;

    auto resolve_const = [&](const dxbc::Operand& addr_op, uint8_t lane,
                             uint32_t& out_byte_off) -> bool {
      if (addr_op.type == dxbc::OperandType::IMMEDIATE32) {
        out_byte_off = addr_op.imm32[addr_op.SourceLane(lane)];
        return true;
      }
      if (addr_op.type == dxbc::OperandType::TEMP) {
        const uint64_t tk =
            (static_cast<uint64_t>(addr_op.Reg()) << 2) | static_cast<uint64_t>(addr_op.SourceLane(lane) & 3u);
        const auto it = temp_const.find(tk);
        if (it != temp_const.end()) {
          out_byte_off = it->second;
          return true;
        }
      }
      return false;
    };

    for (uint32_t i_idx = 0; i_idx < phase.insts.size(); ++i_idx) {
      const auto& inst = phase.insts[i_idx];

      switch (inst.opcode) {
        case dxbc::Opcode::ELSE:
        case dxbc::Opcode::END_IF:
        case dxbc::Opcode::LOOP:
        case dxbc::Opcode::END_LOOP:
        case dxbc::Opcode::SWITCH:
        case dxbc::Opcode::CASE:
        case dxbc::Opcode::DEFAULT:
        case dxbc::Opcode::END_SWITCH:
        case dxbc::Opcode::LABEL:
          temp_const.clear();
          break;
        default:
          break;
      }

      bool is_imm = false, is_signed = false, is_unsigned = false;
      if (IsAnyAtomicOpcode(inst.opcode, is_imm, is_signed, is_unsigned)) {
        const uint32_t res_idx = is_imm ? 1u : 0u;
        if (res_idx < inst.num_operands) {
          const auto& target_op = inst.operands[res_idx];
          if (inst.opcode == dxbc::Opcode::IMM_ATOMIC_ALLOC || inst.opcode == dxbc::Opcode::IMM_ATOMIC_CONSUME) {
            if (target_op.type == dxbc::OperandType::UNORDERED_ACCESS_VIEW) {
              for (auto& u : layout.uavs) {
                if (u.range_id == target_op.Reg()) u.has_counter = true;
              }
            }
          } else {
            const uint32_t addr_idx = res_idx + 1u;
            if (target_op.type == dxbc::OperandType::UNORDERED_ACCESS_VIEW) {
              for (auto& u : layout.uavs) {
                if (u.range_id != target_op.Reg()) continue;
                if (!u.is_raw && !u.is_structured) u.is_scalar = true;
                if (u.is_structured && addr_idx < inst.num_operands) {
                  uint32_t byte_off = 0;
                  if (resolve_const(inst.operands[addr_idx], 1, byte_off)) {
                    layout.const_addr_offsets[make_key(p_idx, i_idx, addr_idx, 1)] = byte_off;
                    if (is_signed) {
                      u.has_signed_atomic = true;
                      const uint32_t slot = byte_off / 4u;
                      if (slot < u.signed_dword_slots.size()) {
                        u.signed_dword_slots[slot] = true;
                      }
                    }
                  } else if (is_signed) {
                    u.has_signed_atomic = true;
                  }
                } else if (is_signed) {
                  u.has_signed_atomic = true;
                }
              }
            } else if (target_op.type == dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY) {
              for (auto& g : layout.tgsm) {
                if (g.reg != target_op.Reg()) continue;
                if (addr_idx < inst.num_operands) {
                  uint32_t byte_off = 0;
                  const uint8_t lane = g.is_structured ? 1 : 0;
                  if (resolve_const(inst.operands[addr_idx], lane, byte_off)) {
                    layout.const_addr_offsets[make_key(p_idx, i_idx, addr_idx, lane)] = byte_off;
                    if (is_signed) {
                      g.has_signed_atomic = true;
                      const uint32_t slot = byte_off / 4u;
                      if (slot < g.signed_dword_slots.size()) {
                        g.signed_dword_slots[slot] = true;
                      }
                    }
                  } else if (is_signed) {
                    g.has_signed_atomic = true;
                  }
                } else if (is_signed) {
                  g.has_signed_atomic = true;
                }
                if (is_unsigned) g.has_unsigned_min_max = true;
              }
            }
          }
        }
      }

      if (inst.num_operands > 0 && inst.operands[0].type == dxbc::OperandType::TEMP) {
        const auto& dst = inst.operands[0];
        const uint8_t mask = dst.write_mask & 0xFu;
        if (inst.opcode == dxbc::Opcode::MOV && inst.num_operands >= 2 && inst.operands[1].type == dxbc::OperandType::IMMEDIATE32) {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const uint64_t tk =
                (static_cast<uint64_t>(dst.Reg()) << 2) | c;
            temp_const[tk] = inst.operands[1].imm32[inst.operands[1].SourceLane(c)];
          }
        } else {
          for (uint8_t c = 0; c < 4; ++c) {
            if ((mask & (1u << c)) == 0) continue;
            const uint64_t tk =
                (static_cast<uint64_t>(dst.Reg()) << 2) | c;
            temp_const.erase(tk);
          }
        }
      }
      if (inst.num_operands > 1 && inst.operands[1].type == dxbc::OperandType::TEMP && (inst.opcode == dxbc::Opcode::SIN_COS || inst.opcode == dxbc::Opcode::U_DIV || inst.opcode == dxbc::Opcode::U_MUL || inst.opcode == dxbc::Opcode::I_MUL || inst.opcode == dxbc::Opcode::U_ADD_C || inst.opcode == dxbc::Opcode::U_SUB_B || inst.opcode == dxbc::Opcode::SWAP_C)) {
        const auto& dst = inst.operands[1];
        const uint8_t mask = dst.write_mask & 0xFu;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          temp_const.erase((static_cast<uint64_t>(dst.Reg()) << 2) | c);
        }
      }
    }
  }

  for (auto& g : layout.tgsm) {
    if (g.is_structured) {
      g.mode = g.has_signed_atomic ? TgsmMode::STRUCT_TYPED_FIELDS
                                   : TgsmMode::STRUCT_UINT_ARRAY;
    } else if (g.has_signed_atomic && g.has_unsigned_min_max) {
      g.mode = TgsmMode::RAW_MIXED_STRUCT;
    } else if (g.has_signed_atomic) {
      g.mode = TgsmMode::RAW_SINT_ARRAY;
    } else {
      g.mode = TgsmMode::RAW_UINT_ARRAY;
    }
  }

  for (auto& u : layout.uavs) {
    if (u.is_structured && u.has_signed_atomic) {
      bool any_marked = false;
      for (bool b : u.signed_dword_slots) any_marked |= b;
      if (!any_marked && u.rdef_struct) {
        for (const auto& v : u.rdef_struct->vars) {
          if (v.type.var_type == dxbc::ShaderVarType::INT) {
            const uint32_t slot = v.start_offset / 4u;
            if (slot < u.signed_dword_slots.size()) u.signed_dword_slots[slot] = true;
          }
        }
      }
    }
  }
}

}  // namespace dxbc2hlsl::analysis
