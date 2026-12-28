// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/types_internal.h"

#include <limits>
#include <vector>

namespace dxbc2hlsl::analysis {

namespace {

uint8_t AnyDestWriteMask(const dxbc::Operand& op) {
  if (op.type == dxbc::OperandType::Null) return 0;
  if (op.num_components == 1) return 1;
  if (op.sel_mode == dxbc::OperandSelectionMode::MASK) {
    return op.write_mask & 0xFu;
  }
  return 0xFu;
}

uint32_t CountLaneReadsInInst(const dxbc::Instruction& inst,
                              const dxbc::DecodedShader& shader,
                              uint32_t reg, uint8_t lane) {
  uint32_t total = 0;
  const uint32_t num_dst = NumDestOperands(inst);
  const auto hints = ClassifyOpcode(inst.opcode);
  const bool scalar_op =
      hints.is_bool_cond_op || inst.opcode == dxbc::Opcode::SWITCH;
  const uint8_t dst_mask = [&]() -> uint8_t {
    if (num_dst == 0) return 0xFu;
    uint8_t m = MaskForOperandWrite(inst.operands[0]);
    if (num_dst > 1) m |= MaskForOperandWrite(inst.operands[1]);
    return m == 0 ? 0xFu : m;
  }();
  const bool multi_lane = IsMultiLaneReadOpcode(inst.opcode);

  for (uint32_t oi = num_dst; oi < inst.num_operands; ++oi) {
    const auto& src = inst.operands[oi];
    if (src.type == dxbc::OperandType::TEMP && src.Reg() == reg) {
      const bool is_scalar =
          scalar_op || src.num_components == 1 || src.sel_mode == dxbc::OperandSelectionMode::SELECT1 || (hints.is_mov_c && oi == 1 && src.sel_mode == dxbc::OperandSelectionMode::SELECT1);
      if (is_scalar) {
        if (src.SourceLane(0) == lane) ++total;
      } else {
        const uint8_t rm = multi_lane ? 0xFu : dst_mask;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((rm & (1u << c)) != 0 && src.SourceLane(c) == lane) ++total;
        }
      }
    }
    for (uint32_t d = 0; d < src.index_dims && d < 3; ++d) {
      const int32_t ridx = src.indices[d].rel_operand_idx;
      if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relative_operands.size()) {
        const auto& rel = shader.relative_operands[ridx];
        if (rel.type == dxbc::OperandType::TEMP && rel.Reg() == reg && rel.SourceLane(0) == lane) {
          ++total;
        }
      }
    }
  }
  for (uint32_t di = 0; di < num_dst; ++di) {
    const auto& dst = inst.operands[di];
    for (uint32_t d = 0; d < dst.index_dims && d < 3; ++d) {
      const int32_t ridx = dst.indices[d].rel_operand_idx;
      if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relative_operands.size()) {
        const auto& rel = shader.relative_operands[ridx];
        if (rel.type == dxbc::OperandType::TEMP && rel.Reg() == reg && rel.SourceLane(0) == lane) {
          ++total;
        }
      }
    }
  }
  return total;
}

bool HasInterveningClobber(const dxbc::Phase& phase,
                           const PhaseTypeInfo& info,
                           const dxbc::DecodedShader& shader,
                           uint32_t root_def_idx, uint32_t use_idx,
                           uint32_t cur_inst_idx) {
  const auto& expr_inst = phase.insts[cur_inst_idx];
  const uint32_t num_dst = NumDestOperands(expr_inst);
  const bool multi_lane = IsMultiLaneReadOpcode(expr_inst.opcode);
  const uint8_t dst_mask = [&]() -> uint8_t {
    if (num_dst == 0) return 0xFu;
    uint8_t m = MaskForOperandWrite(expr_inst.operands[0]);
    if (num_dst > 1) m |= MaskForOperandWrite(expr_inst.operands[1]);
    return m == 0 ? 0xFu : m;
  }();
  for (uint32_t k = root_def_idx + 1; k < use_idx; ++k) {
    const auto& mid = phase.insts[k];
    if (mid.opcode == dxbc::Opcode::DISCARD || mid.opcode == dxbc::Opcode::SYNC || mid.opcode == dxbc::Opcode::INTERFACE_CALL) {
      return true;
    }
    for (uint32_t si = num_dst; si < expr_inst.num_operands; ++si) {
      const auto& src = expr_inst.operands[si];
      if (src.type == dxbc::OperandType::TEMP || src.type == dxbc::OperandType::OUTPUT || src.type == dxbc::OperandType::INDEXABLE_TEMP) {
        const uint8_t rm =
            ReadLaneMaskForOperand(src, multi_lane ? 0xFu : dst_mask, false);
        if (InstructionClobbersOperand(mid, src, rm)) return true;
      }
      for (uint32_t d = 0; d < src.index_dims && d < 3; ++d) {
        const int32_t ridx = src.indices[d].rel_operand_idx;
        if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relative_operands.size()) {
          const auto& rel = shader.relative_operands[ridx];
          if (rel.type == dxbc::OperandType::TEMP && InstructionClobbersOperand(mid, rel, ReadLaneMaskForOperand(rel, 1u, true))) {
            return true;
          }
        }
      }
    }
  }
  if (info.inst_has_fused_use[cur_inst_idx]) {
    for (uint32_t si = num_dst; si < expr_inst.num_operands; ++si) {
      const auto& src = expr_inst.operands[si];
      if (src.type != dxbc::OperandType::TEMP) continue;
      for (uint8_t c = 0; c < 4; ++c) {
        const int32_t sub_def = info.GetFusedDefInst(cur_inst_idx, si, src.SourceLane(c));
        if (sub_def >= 0) {
          if (HasInterveningClobber(phase, info, shader, root_def_idx, use_idx,
                                    static_cast<uint32_t>(sub_def))) {
            return true;
          }
        }
      }
    }
  }
  return false;
}

bool IsSafeMovToFuse(const dxbc::DecodedShader& shader,
                     const dxbc::Instruction& def_inst, uint32_t def_idx,
                     uint8_t def_mask, StorageBank bank,
                     const dxbc::Instruction& use_inst, uint32_t use_op_idx,
                     const PhaseTypeInfo& info, const ShaderLayout& layout,
                     const SignatureLayout& sigs) {
  using Op = dxbc::Opcode;
  if (def_inst.opcode != Op::MOV || def_inst.saturate || def_inst.precise_mask != 0) {
    return false;
  }
  if (info.inst_has_fused_use[def_idx]) return false;
  if (bank != StorageBank::FLOAT32 && bank != StorageBank::UINT32 && bank != StorageBank::SINT32) {
    return false;
  }
  if (def_inst.num_operands < 2 || def_inst.operands[0].type != dxbc::OperandType::TEMP) {
    return false;
  }
  if (info.IsTempBankPrecise(def_inst.operands[0].Reg(), bank)) return false;
  for (uint32_t oi = 0; oi < def_inst.num_operands; ++oi) {
    if (def_inst.operands[oi].min_precision != dxbc::MinPrecision::DEFAULT) {
      return false;
    }
  }
  if (use_inst.opcode == Op::MOV && use_inst.num_operands > 0 && use_inst.operands[0].type == dxbc::OperandType::INDEXABLE_TEMP) {
    return false;
  }
  const auto& src = def_inst.operands[1];
  if (src.modifier != dxbc::OperandModifier::NONE && src.modifier != dxbc::OperandModifier::NEG) {
    return false;
  }
  if (src.modifier == dxbc::OperandModifier::NEG && bank != StorageBank::FLOAT32) {
    return false;
  }
  if (use_inst.operands[use_op_idx].modifier != dxbc::OperandModifier::NONE && src.modifier != dxbc::OperandModifier::NONE) {
    return false;
  }
  const ValueType bank_vt = bank == StorageBank::FLOAT32  ? ValueType::FLOAT32
                            : bank == StorageBank::UINT32 ? ValueType::UINT32
                                                          : ValueType::SINT32;
  switch (src.type) {
    case dxbc::OperandType::TEMP: {
      bool is_noop_self_mov = (src.Reg() == def_inst.operands[0].Reg() && src.modifier == dxbc::OperandModifier::NONE);
      for (uint8_t c = 0; c < 4; ++c) {
        if ((def_mask & (1u << c)) == 0) continue;
        if (info.GetUseBank(def_idx, 1, src.SourceLane(c)) != bank) return false;
        if (src.SourceLane(c) != c) is_noop_self_mov = false;
      }
      if (is_noop_self_mov) return false;
      return true;
    }
    case dxbc::OperandType::IMMEDIATE32:
      if (bank == StorageBank::FLOAT32) {
        for (uint8_t c = 0; c < 4; ++c) {
          if ((def_mask & (1u << c)) == 0) continue;
          if (IsSubnormalOrRawIntBits(src.imm32[src.SourceLane(c)])) return false;
        }
      }
      return true;
    case dxbc::OperandType::INPUT:
      if (src.index_dims != 1 || (shader.stage != dxbc::ShaderStage::VERTEX && shader.stage != dxbc::ShaderStage::PIXEL)) {
        return false;
      }
      for (uint8_t c = 0; c < 4; ++c) {
        if ((def_mask & (1u << c)) == 0) continue;
        const auto* f = sigs.FindInput(src.Reg(), src.SourceLane(c));
        if (!f || f->sys_val == dxbc::SystemValue::IS_FRONT_FACE || f->type != bank_vt) {
          return false;
        }
      }
      return true;
    case dxbc::OperandType::CONSTANT_BUFFER: {
      const uint32_t range_id = src.Reg();
      const auto* cb = layout.FindCBuffer(range_id);
      if (!cb || !cb->can_use_named_members) {
        return bank == StorageBank::FLOAT32;
      }
      const uint32_t idx_dim = shader.IsSm51() ? 2u : 1u;
      if (src.index_dims <= idx_dim) return false;
      const auto& r_idx = src.indices[idx_dim];
      if (r_idx.rep != dxbc::IndexRep::IMM32 && r_idx.rep != dxbc::IndexRep::IMM64) {
        return false;
      }
      for (uint8_t c = 0; c < 4; ++c) {
        if ((def_mask & (1u << c)) == 0) continue;
        const uint32_t byte_off =
            static_cast<uint32_t>(r_idx.imm) * 16u + static_cast<uint32_t>(src.SourceLane(c)) * 4u;
        uint32_t elem_idx = 0;
        uint8_t local_lane = 0;
        const auto* nv = cb->FindNamedVarAt(byte_off, elem_idx, local_lane);
        if (nv) {
          if (nv->type != bank_vt) return false;
        } else if (bank != StorageBank::FLOAT32) {
          return false;
        }
      }
      return true;
    }
    default:
      return false;
  }
}

bool WouldReassociateOrContractFp(dxbc::Opcode def_op, dxbc::Opcode use_op) {
  using Op = dxbc::Opcode;
  const bool def_add_mul = (def_op == Op::ADD || def_op == Op::MUL);
  const bool use_add_mul_mad =
      (use_op == Op::ADD || use_op == Op::MUL || use_op == Op::MAD);
  if (def_add_mul && use_add_mul_mad) return true;
  if ((def_op == Op::DIV || def_op == Op::RCP) && (use_op == Op::DIV || use_op == Op::MUL || use_op == Op::MAD)) {
    return true;
  }
  return false;
}

}  // namespace

void RunFusionPass(const dxbc::DecodedShader& shader, const dxbc::Phase& phase,
                   const ShaderLayout& layout, const SignatureLayout& sigs,
                   const std::vector<FusionDefInfo>& defs,
                   const std::vector<FusionUseInfo>& uses, Mode mode,
                   PhaseTypeInfo& info) {
  if (info.has_subroutines) return;
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  std::vector<uint8_t> fold_depth(n, 0);

  for (const auto& u : uses) {
    if (u.is_rel_index || u.reaching_def_count != 1) continue;
    const auto& dr = defs[u.single_def_id];
    if (dr.use_count != 1 || dr.block_idx != u.block_idx || dr.inst_idx >= u.inst_idx) {
      continue;
    }
    if (info.fused_def_skip[dr.inst_idx]) continue;
    const auto& def_inst = phase.insts[dr.inst_idx];
    const auto& use_inst = phase.insts[u.inst_idx];
    const uint8_t def_mask = MaskForOperandWrite(def_inst.operands[0]);
    if (def_mask != (1u << dr.lane)) continue;

    const bool is_cmp_fuse =
        u.bool_only_use && dr.is_cmp && IsComparisonOpcode(def_inst.opcode) && dr.bank == StorageBank::BOOL;
    const bool is_mov_fuse =
        !is_cmp_fuse && (mode == Mode::READABLE) && IsSafeMovToFuse(shader, def_inst, dr.inst_idx, def_mask, dr.bank, use_inst, u.op_idx, info, layout, sigs);
    const bool is_alu_fuse =
        !is_cmp_fuse && !is_mov_fuse && (mode == Mode::READABLE) && IsFoldableAluOpcode(def_inst.opcode) && def_inst.precise_mask == 0 && def_inst.operands[0].min_precision == dxbc::MinPrecision::DEFAULT && !(use_inst.opcode == dxbc::Opcode::MOV && use_inst.num_operands > 0 && use_inst.operands[0].type == dxbc::OperandType::INDEXABLE_TEMP);

    if (!is_cmp_fuse && !is_mov_fuse && !is_alu_fuse) continue;
    if (is_alu_fuse) {
      bool any_min_prec = false;
      for (uint32_t si = 1; si < def_inst.num_operands; ++si) {
        if (def_inst.operands[si].min_precision != dxbc::MinPrecision::DEFAULT) {
          any_min_prec = true;
          break;
        }
      }
      if (any_min_prec) continue;
      if (WouldReassociateOrContractFp(def_inst.opcode, use_inst.opcode)) continue;
      if (CountLaneReadsInInst(use_inst, shader, u.reg, u.lane) != 1) continue;
      if (fold_depth[dr.inst_idx] >= 2) continue;
      const StorageBank u_bank = info.GetUseBank(u.inst_idx, u.op_idx, u.lane);
      if (dr.bank != u_bank) continue;
    } else if (is_mov_fuse) {
      if (IsMultiLaneReadOpcode(use_inst.opcode)) continue;
      if (CountLaneReadsInInst(use_inst, shader, u.reg, u.lane) != 1) continue;
      const auto& use_src = use_inst.operands[u.op_idx];
      if (use_src.sel_mode != dxbc::OperandSelectionMode::SELECT1 && use_inst.num_operands > 0) {
        const uint8_t um = AnyDestWriteMask(use_inst.operands[0]);
        if (MaskLaneCount(um) > 1) {
          bool all_same = true;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((um & (1u << c)) != 0 && use_src.SourceLane(c) != u.lane) {
              all_same = false;
              break;
            }
          }
          if (!all_same) continue;
        }
      }
      const StorageBank u_bank = info.GetUseBank(u.inst_idx, u.op_idx, u.lane);
      if (dr.bank != u_bank) continue;
    } else {
      if (info.inst_has_fused_use[dr.inst_idx]) continue;
    }

    if (HasInterveningClobber(phase, info, shader, dr.inst_idx, u.inst_idx,
                              dr.inst_idx)) {
      continue;
    }

    info.fused_def_skip[dr.inst_idx] = 1;
    info.inst_has_fused_use[u.inst_idx] = 1;
    info.fused_use_to_def[FuseKey(u.inst_idx, u.op_idx, u.lane)] = dr.inst_idx;
    if (!is_mov_fuse) {
      const uint8_t new_depth = static_cast<uint8_t>(fold_depth[dr.inst_idx] + 1);
      if (new_depth > fold_depth[u.inst_idx]) fold_depth[u.inst_idx] = new_depth;
    }
  }

  // Whole-vector fusion in READABLE mode: vector bool comparisons into movc/swapc,
  // and pure vector MOV copies into matching-mask single-use consumers.
  if (mode == Mode::READABLE) {
    constexpr uint32_t k_no_use = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> def_single_use(defs.size(), k_no_use);
    std::vector<uint8_t> def_use_count(defs.size(), 0);
    for (uint32_t ui = 0; ui < uses.size(); ++ui) {
      const auto& u = uses[ui];
      if (!u.is_rel_index && u.reaching_def_count == 1) {
        const uint32_t did = u.single_def_id;
        if (def_use_count[did] == 0) {
          def_single_use[did] = ui;
          def_use_count[did] = 1;
        } else {
          def_use_count[did] = 2;
        }
      }
    }

    // `defs` is collected in ascending `inst_idx` order; slice each instruction contiguously.
    const uint32_t num_defs = static_cast<uint32_t>(defs.size());
    uint32_t d_begin = 0;
    while (d_begin < num_defs) {
      const uint32_t def_idx = defs[d_begin].inst_idx;
      uint32_t d_end = d_begin + 1u;
      while (d_end < num_defs && defs[d_end].inst_idx == def_idx) ++d_end;
      const uint32_t d_count = d_end - d_begin;
      const uint32_t range_begin = d_begin;
      d_begin = d_end;

      if (d_count < 2) continue;
      if (info.fused_def_skip[def_idx] || info.inst_has_fused_use[def_idx]) continue;
      const auto& def_inst = phase.insts[def_idx];
      if (def_inst.num_operands == 0 || def_inst.operands[0].type != dxbc::OperandType::TEMP) {
        continue;
      }
      const uint8_t def_mask = MaskForOperandWrite(def_inst.operands[0]);
      if (MaskLaneCount(def_mask) < 2 || d_count != MaskLaneCount(def_mask)) {
        continue;
      }
      const bool is_vec_cmp =
          IsComparisonOpcode(def_inst.opcode) && def_inst.opcode != dxbc::Opcode::CHECK_ACCESS_FULLY_MAPPED && def_inst.precise_mask == 0;
      const bool is_vec_mov = (def_inst.opcode == dxbc::Opcode::MOV);
      if (!is_vec_cmp && !is_vec_mov) continue;

      bool ok = true;
      const StorageBank common_bank = defs[range_begin].bank;
      uint32_t use_idx = 0;
      uint8_t use_op_idx = 0;
      bool have_use = false;
      uint8_t seen_lanes = 0;
      for (uint32_t did = range_begin; did < d_end; ++did) {
        const auto& dr = defs[did];
        if (dr.bank != common_bank || dr.use_count != 1 || def_use_count[did] != 1) {
          ok = false;
          break;
        }
        const auto& u = uses[def_single_use[did]];
        if (u.is_rel_index || u.reaching_def_count != 1 || dr.block_idx != u.block_idx || dr.inst_idx >= u.inst_idx) {
          ok = false;
          break;
        }
        if (is_vec_cmp && (!u.bool_only_use || common_bank != StorageBank::BOOL)) {
          ok = false;
          break;
        }
        if (!have_use) {
          use_idx = u.inst_idx;
          use_op_idx = u.op_idx;
          have_use = true;
        } else if (u.inst_idx != use_idx || u.op_idx != use_op_idx) {
          ok = false;
          break;
        }
        if (info.GetUseBank(u.inst_idx, u.op_idx, u.lane) != common_bank) {
          ok = false;
          break;
        }
        seen_lanes |= static_cast<uint8_t>(1u << dr.lane);
      }
      if (!ok || !have_use || seen_lanes != def_mask) continue;

      const auto& use_inst = phase.insts[use_idx];
      if (is_vec_cmp) {
        if (use_inst.opcode != dxbc::Opcode::MOV_C && use_inst.opcode != dxbc::Opcode::SWAP_C) {
          continue;
        }
        bool any_min_prec = false;
        for (uint32_t oi = 0; oi < def_inst.num_operands; ++oi) {
          if (def_inst.operands[oi].min_precision != dxbc::MinPrecision::DEFAULT) {
            any_min_prec = true;
            break;
          }
        }
        if (any_min_prec) continue;
      } else {
        if (!IsSafeMovToFuse(shader, def_inst, def_idx, def_mask, common_bank,
                             use_inst, use_op_idx, info, layout, sigs)) {
          continue;
        }
      }

      if (IsMultiLaneReadOpcode(use_inst.opcode)) continue;
      const uint32_t num_dst = NumDestOperands(use_inst);
      uint8_t use_dst_mask = 0;
      if (num_dst == 1) {
        use_dst_mask = AnyDestWriteMask(use_inst.operands[0]);
      } else if (use_inst.opcode == dxbc::Opcode::SWAP_C && num_dst == 2) {
        const auto& d0 = use_inst.operands[0];
        const auto& d1 = use_inst.operands[1];
        const uint8_t m0 = d0.type != dxbc::OperandType::Null ? AnyDestWriteMask(d0) : 0u;
        const uint8_t m1 = d1.type != dxbc::OperandType::Null ? AnyDestWriteMask(d1) : 0u;
        if (m0 != 0 && m1 != 0 && m0 != m1) continue;
        use_dst_mask = m0 != 0 ? m0 : m1;
      } else {
        continue;
      }
      if (use_dst_mask != def_mask) continue;

      const auto& use_src = use_inst.operands[use_op_idx];
      const uint32_t def_reg = def_inst.operands[0].Reg();
      if (use_src.type != dxbc::OperandType::TEMP || use_src.Reg() != def_reg) {
        continue;
      }
      bool swiz_ok = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((def_mask & (1u << c)) == 0) continue;
        if (use_src.SourceLane(c) != c || CountLaneReadsInInst(use_inst, shader, def_reg, c) != 1) {
          swiz_ok = false;
          break;
        }
      }
      if (!swiz_ok) continue;

      if (HasInterveningClobber(phase, info, shader, def_idx, use_idx, def_idx)) {
        continue;
      }

      info.fused_def_skip[def_idx] = 1;
      info.inst_has_fused_use[use_idx] = 1;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((def_mask & (1u << c)) == 0) continue;
        info.fused_use_to_def[FuseKey(use_idx, use_op_idx, c)] = def_idx;
      }
    }
  }
}

bool IsSubnormalOrRawIntBits(uint32_t bits) {
  const uint32_t exp = bits & 0x7F800000u;
  const uint32_t mant = bits & 0x007FFFFFu;
  if (exp == 0 && mant != 0) return true;
  if (bits == 0xFFFFFFFFu) return true;
  if (exp == 0x7F800000u && mant != 0) return true;
  return false;
}

bool IsComparisonOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::EQ:
    case Op::NE:
    case Op::GE:
    case Op::LT:
    case Op::I_EQ:
    case Op::I_NE:
    case Op::I_GE:
    case Op::I_LT:
    case Op::U_GE:
    case Op::U_LT:
    case Op::CHECK_ACCESS_FULLY_MAPPED:
      return true;
    default:
      return false;
  }
}

bool IsFoldableAluOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::ADD:
    case Op::MUL:
    case Op::DIV:
    case Op::MIN:
    case Op::MAX:
    case Op::RCP:
    case Op::RSQ:
    case Op::SQRT:
    case Op::EXP:
    case Op::LOG:
    case Op::FRC:
    case Op::ROUND_NE:
    case Op::ROUND_NI:
    case Op::ROUND_PI:
    case Op::ROUND_Z:
    case Op::I_ADD:
    case Op::I_NEG:
    case Op::AND:
    case Op::OR:
    case Op::XOR:
    case Op::NOT:
    case Op::I_SHL:
    case Op::U_SHR:
    case Op::I_SHR:
    case Op::ITO_F:
    case Op::UTO_F:
    case Op::FTO_I:
    case Op::FTO_U:
    case Op::F16TO_F32:
    case Op::F32TO_F16:
    case Op::DP2:
    case Op::DP3:
    case Op::DP4:
      return true;
    default:
      return false;
  }
}

}  // namespace dxbc2hlsl::analysis
