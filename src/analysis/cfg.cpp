// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/cfg.h"

#include <algorithm>
#include <unordered_map>

namespace dxbc2hlsl::analysis {

uint8_t MinPrecToFlag(dxbc::MinPrecision mp) {
  switch (mp) {
    case dxbc::MinPrecision::FLOAT16:
    case dxbc::MinPrecision::FLOAT2_8:
      return FLAG_MF;
    case dxbc::MinPrecision::SINT16:
      return FLAG_MI;
    case dxbc::MinPrecision::UINT16:
      return FLAG_MU;
    default:
      return 0;
  }
}

bool IsTiledStatusOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::GATHER4_S:
    case Op::GATHER4_CS:
    case Op::GATHER4_PO_S:
    case Op::GATHER4_PO_CS:
    case Op::LD_S:
    case Op::LD_MS_S:
    case Op::LD_UAV_TYPED_S:
    case Op::LD_RAW_S:
    case Op::LD_STRUCTURED_S:
    case Op::SAMPLE_LS:
    case Op::SAMPLE_C_LZ_S:
    case Op::SAMPLE_CL_S:
    case Op::SAMPLE_B_CL_S:
    case Op::SAMPLE_D_CL_S:
    case Op::SAMPLE_C_CL_S:
      return true;
    default:
      return false;
  }
}

bool IsTwoDestOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::SIN_COS:
    case Op::U_DIV:
    case Op::U_MUL:
    case Op::I_MUL:
    case Op::U_ADD_C:
    case Op::U_SUB_B:
    case Op::SWAP_C:
      return true;
    default:
      return IsTiledStatusOpcode(op);
  }
}

bool IsMultiLaneReadOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  switch (op) {
    case Op::DP2:
    case Op::DP3:
    case Op::DP4:
    case Op::MSAD:
    case Op::SAMPLE:
    case Op::SAMPLE_B:
    case Op::SAMPLE_C:
    case Op::SAMPLE_C_LZ:
    case Op::SAMPLE_D:
    case Op::SAMPLE_L:
    case Op::SAMPLE_LS:
    case Op::SAMPLE_C_LZ_S:
    case Op::SAMPLE_CL_S:
    case Op::SAMPLE_B_CL_S:
    case Op::SAMPLE_D_CL_S:
    case Op::SAMPLE_C_CL_S:
    case Op::GATHER4:
    case Op::GATHER4_C:
    case Op::GATHER4_PO:
    case Op::GATHER4_PO_C:
    case Op::GATHER4_S:
    case Op::GATHER4_CS:
    case Op::GATHER4_PO_S:
    case Op::GATHER4_PO_CS:
    case Op::LD:
    case Op::LD_MS:
    case Op::LD_S:
    case Op::LD_MS_S:
    case Op::LD_UAV_TYPED:
    case Op::LD_UAV_TYPED_S:
    case Op::LD_RAW:
    case Op::LD_RAW_S:
    case Op::LD_STRUCTURED:
    case Op::LD_STRUCTURED_S:
    case Op::STORE_RAW:
    case Op::STORE_STRUCTURED:
    case Op::STORE_UAV_TYPED:
    case Op::ATOMIC_AND:
    case Op::ATOMIC_OR:
    case Op::ATOMIC_XOR:
    case Op::ATOMIC_CMP_STORE:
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
    case Op::RES_INFO:
    case Op::BUF_INFO:
    case Op::LOD:
    case Op::SAMPLE_POS:
    case Op::SAMPLE_INFO:
    case Op::EVAL_CENTROID:
    case Op::EVAL_SAMPLE_INDEX:
    case Op::EVAL_SNAPPED:
    case Op::DTO_F:
    case Op::D_MOV:
    case Op::D_ADD:
    case Op::D_MUL:
    case Op::D_MIN:
    case Op::D_MAX:
    case Op::D_DIV:
    case Op::D_RCP:
    case Op::D_FMA:
    case Op::D_EQ:
    case Op::D_GE:
    case Op::D_LT:
    case Op::D_NE:
    case Op::D_MOV_C:
    case Op::DTO_I:
    case Op::DTO_U:
    case Op::FTO_D:
    case Op::ITO_D:
    case Op::UTO_D:
      return true;
    default:
      return false;
  }
}

uint32_t NumDestOperands(const dxbc::Instruction& inst) {
  if (inst.num_operands == 0) return 0;
  using Op = dxbc::Opcode;
  switch (inst.opcode) {
    case Op::IF:
    case Op::BREAK:
    case Op::BREAK_C:
    case Op::CONTINUE:
    case Op::CONTINUE_C:
    case Op::ELSE:
    case Op::END_IF:
    case Op::LOOP:
    case Op::END_LOOP:
    case Op::SWITCH:
    case Op::CASE:
    case Op::DEFAULT:
    case Op::END_SWITCH:
    case Op::DISCARD:
    case Op::RET:
    case Op::RET_C:
    case Op::CALL:
    case Op::CALL_C:
    case Op::LABEL:
    case Op::INTERFACE_CALL:
    case Op::NOP:
    case Op::ABORT:
    case Op::DEBUG_BREAK:
    case Op::SYNC:
    case Op::EMIT:
    case Op::CUT:
    case Op::EMIT_THEN_CUT:
    case Op::EMIT_STREAM:
    case Op::CUT_STREAM:
    case Op::EMIT_THEN_CUT_STREAM:
    case Op::STORE_RAW:
    case Op::STORE_STRUCTURED:
    case Op::STORE_UAV_TYPED:
    case Op::ATOMIC_AND:
    case Op::ATOMIC_OR:
    case Op::ATOMIC_XOR:
    case Op::ATOMIC_CMP_STORE:
    case Op::ATOMIC_I_ADD:
    case Op::ATOMIC_I_MAX:
    case Op::ATOMIC_I_MIN:
    case Op::ATOMIC_U_MAX:
    case Op::ATOMIC_U_MIN:
      return 0;
    default:
      break;
  }
  if (IsTwoDestOpcode(inst.opcode) && inst.num_operands >= 2) return 2;
  return 1;
}

uint8_t MaskForOperandWrite(const dxbc::Operand& op) {
  if (op.type != dxbc::OperandType::TEMP) return 0;
  if (op.num_components == 1) return 1;
  if (op.sel_mode == dxbc::OperandSelectionMode::MASK) return op.write_mask & 0xFu;
  if (op.sel_mode == dxbc::OperandSelectionMode::SELECT1) {
    return static_cast<uint8_t>(1u << (op.swizzle[0] & 3u));
  }
  return 0xFu;
}

uint8_t ReadLaneMaskForOperand(const dxbc::Operand& op, uint8_t dst_mask,
                               bool scalar_op) {
  if (op.type != dxbc::OperandType::TEMP) return 0;
  if (op.num_components == 1) return 1;
  if (scalar_op || op.sel_mode == dxbc::OperandSelectionMode::SELECT1) {
    return static_cast<uint8_t>(1u << (op.swizzle[0] & 3u));
  }
  uint8_t mask = 0;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dst_mask & (1u << c)) != 0) {
      mask |= static_cast<uint8_t>(1u << (op.SourceLane(c) & 3u));
    }
  }
  return mask;
}

OpTypeHints ClassifyOpcode(dxbc::Opcode op) {
  using Op = dxbc::Opcode;
  OpTypeHints h;
  switch (op) {
    case Op::ADD:
    case Op::MUL:
    case Op::MAD:
    case Op::DIV:
    case Op::DP2:
    case Op::DP3:
    case Op::DP4:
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
    case Op::SIN_COS:
    case Op::DERIV_RTX:
    case Op::DERIV_RTY:
    case Op::DERIV_RTX_COARSE:
    case Op::DERIV_RTX_FINE:
    case Op::DERIV_RTY_COARSE:
    case Op::DERIV_RTY_FINE:
    case Op::F16TO_F32:
      h.def_flags = FLAG_F;
      h.use_flags = (op == Op::F16TO_F32) ? FLAG_U : FLAG_F;
      break;
    case Op::ITO_F:
      h.def_flags = FLAG_F;
      h.use_flags = FLAG_S;
      break;
    case Op::UTO_F:
      h.def_flags = FLAG_F;
      h.use_flags = FLAG_U;
      break;
    case Op::FTO_I:
      h.def_flags = FLAG_S;
      h.use_flags = FLAG_F;
      break;
    case Op::FTO_U:
    case Op::F32TO_F16:
      h.def_flags = FLAG_U;
      h.use_flags = FLAG_F;
      break;
    case Op::EQ:
    case Op::NE:
    case Op::GE:
    case Op::LT:
      h.def_flags = FLAG_B;
      h.use_flags = FLAG_F;
      h.is_cmp = true;
      break;
    case Op::I_EQ:
    case Op::I_NE:
    case Op::I_GE:
    case Op::I_LT:
      h.def_flags = FLAG_B;
      h.use_flags = FLAG_S;
      h.is_cmp = true;
      break;
    case Op::U_GE:
    case Op::U_LT:
      h.def_flags = FLAG_B;
      h.use_flags = FLAG_U;
      h.is_cmp = true;
      break;
    case Op::I_ADD:
    case Op::I_MAD:
    case Op::I_MAX:
    case Op::I_MIN:
    case Op::I_MUL:
    case Op::I_NEG:
    case Op::I_SHR:
    case Op::I_BFE:
    case Op::FIRST_BIT_S_HI:
      h.def_flags = FLAG_S;
      h.use_flags = FLAG_S;
      break;
    case Op::I_SHL:
    case Op::U_ADD_C:
    case Op::U_SUB_B:
    case Op::U_DIV:
    case Op::U_MUL:
    case Op::U_MAD:
    case Op::U_MAX:
    case Op::U_MIN:
    case Op::U_SHR:
    case Op::AND:
    case Op::OR:
    case Op::XOR:
    case Op::NOT:
    case Op::COUNT_BITS:
    case Op::BF_REV:
    case Op::FIRST_BIT_HI:
    case Op::FIRST_BIT_LO:
    case Op::U_BFE:
    case Op::BFI:
    case Op::MSAD:
    case Op::BUF_INFO:
    case Op::SAMPLE_INFO:
      h.def_flags = FLAG_U;
      h.use_flags = FLAG_U;
      break;
    case Op::CHECK_ACCESS_FULLY_MAPPED:
      h.def_flags = FLAG_B;
      h.use_flags = FLAG_U;
      h.is_cmp = true;
      break;
    case Op::D_ADD:
    case Op::D_MUL:
    case Op::D_MIN:
    case Op::D_MAX:
    case Op::D_DIV:
    case Op::D_RCP:
    case Op::D_FMA:
    case Op::D_MOV:
    case Op::UTO_D:
      h.def_flags = FLAG_U;
      h.use_flags = FLAG_U;
      break;
    case Op::FTO_D:
      h.def_flags = FLAG_U;
      h.use_flags = FLAG_F;
      break;
    case Op::ITO_D:
      h.def_flags = FLAG_U;
      h.use_flags = FLAG_S;
      break;
    case Op::DTO_I:
      h.def_flags = FLAG_S;
      h.use_flags = FLAG_U;
      break;
    case Op::DTO_U:
      h.def_flags = FLAG_U;
      h.use_flags = FLAG_U;
      break;
    case Op::D_MOV_C:
      h.def_flags = FLAG_U;
      h.use_flags = FLAG_U;
      h.is_mov_c = true;
      break;
    case Op::D_EQ:
    case Op::D_GE:
    case Op::D_LT:
    case Op::D_NE:
      h.def_flags = FLAG_B;
      h.use_flags = FLAG_U;
      h.is_cmp = true;
      break;
    case Op::MOV:
      h.is_copy = true;
      break;
    case Op::MOV_C:
    case Op::SWAP_C:
      h.is_copy = true;
      h.is_mov_c = true;
      break;
    case Op::IF:
    case Op::BREAK_C:
    case Op::CONTINUE_C:
    case Op::RET_C:
    case Op::DISCARD:
    case Op::CALL_C:
      h.is_bool_cond_op = true;
      h.use_flags = FLAG_B;
      break;
    case Op::SWITCH:
    case Op::LD_RAW:
    case Op::LD_RAW_S:
    case Op::STORE_RAW:
    case Op::ATOMIC_AND:
    case Op::ATOMIC_OR:
    case Op::ATOMIC_XOR:
    case Op::ATOMIC_CMP_STORE:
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
      h.def_flags = (op == Op::SWITCH) ? 0 : FLAG_U;
      h.use_flags = FLAG_U;
      break;
    case Op::SAMPLE:
    case Op::SAMPLE_B:
    case Op::SAMPLE_C:
    case Op::SAMPLE_C_LZ:
    case Op::SAMPLE_D:
    case Op::SAMPLE_L:
    case Op::SAMPLE_LS:
    case Op::SAMPLE_C_LZ_S:
    case Op::SAMPLE_CL_S:
    case Op::SAMPLE_B_CL_S:
    case Op::SAMPLE_D_CL_S:
    case Op::SAMPLE_C_CL_S:
    case Op::GATHER4:
    case Op::GATHER4_C:
    case Op::GATHER4_PO:
    case Op::GATHER4_PO_C:
    case Op::GATHER4_S:
    case Op::GATHER4_CS:
    case Op::GATHER4_PO_S:
    case Op::GATHER4_PO_CS:
    case Op::LOD:
    case Op::SAMPLE_POS:
    case Op::EVAL_CENTROID:
    case Op::EVAL_SAMPLE_INDEX:
    case Op::EVAL_SNAPPED:
      h.def_flags = FLAG_F;
      h.use_flags = FLAG_F;
      break;
    case Op::LD:
    case Op::LD_MS:
    case Op::LD_S:
    case Op::LD_MS_S:
    case Op::LD_UAV_TYPED:
    case Op::LD_UAV_TYPED_S:
      h.def_flags = FLAG_F;
      h.use_flags = FLAG_S;
      break;
    case Op::STORE_UAV_TYPED:
      h.use_flags = FLAG_F;
      break;
    case Op::DTO_F:
      h.def_flags = FLAG_F;
      h.use_flags = FLAG_U;
      break;
    case Op::LD_STRUCTURED:
    case Op::LD_STRUCTURED_S:
    case Op::STORE_STRUCTURED:
    case Op::RES_INFO:
      h.use_flags = FLAG_U;
      break;
    default:
      break;
  }
  return h;
}

bool InstructionReadsFrom(const dxbc::Instruction& inst, uint32_t reg,
                          uint8_t lane) {
  const uint32_t num_dst = NumDestOperands(inst);
  for (uint32_t i = num_dst; i < inst.num_operands; ++i) {
    const auto& op = inst.operands[i];
    if (op.type != dxbc::OperandType::TEMP || op.Reg() != reg) continue;
    if (op.num_components == 1 && lane == 0) return true;
    if (op.sel_mode == dxbc::OperandSelectionMode::SELECT1 && op.swizzle[0] == lane) {
      return true;
    }
    for (int c = 0; c < 4; ++c) {
      if (op.SourceLane(static_cast<uint8_t>(c)) == lane) return true;
    }
  }
  return false;
}

bool InstructionWritesTo(const dxbc::Instruction& inst, uint32_t reg,
                         uint8_t lane) {
  const uint32_t num_dst = NumDestOperands(inst);
  for (uint32_t d = 0; d < num_dst; ++d) {
    const auto& op = inst.operands[d];
    if (op.type == dxbc::OperandType::TEMP && op.Reg() == reg) {
      if ((MaskForOperandWrite(op) & (1u << lane)) != 0) return true;
    }
  }
  return false;
}

Cfg BuildCfg(const std::vector<dxbc::Instruction>& insts) {
  Cfg cfg;
  const uint32_t n = static_cast<uint32_t>(insts.size());
  if (n == 0) return cfg;

  std::vector<bool> is_leader(n, false);
  is_leader[0] = true;
  auto mark_leader = [&](uint32_t idx) {
    if (idx < n) is_leader[idx] = true;
  };
  for (uint32_t i = 0; i < n; ++i) {
    switch (insts[i].opcode) {
      case dxbc::Opcode::ELSE:
      case dxbc::Opcode::END_IF:
      case dxbc::Opcode::LOOP:
      case dxbc::Opcode::END_LOOP:
      case dxbc::Opcode::SWITCH:
      case dxbc::Opcode::CASE:
      case dxbc::Opcode::DEFAULT:
      case dxbc::Opcode::END_SWITCH:
      case dxbc::Opcode::LABEL:
        mark_leader(i);
        mark_leader(i + 1);
        break;
      case dxbc::Opcode::IF:
      case dxbc::Opcode::BREAK:
      case dxbc::Opcode::BREAK_C:
      case dxbc::Opcode::CONTINUE:
      case dxbc::Opcode::CONTINUE_C:
      case dxbc::Opcode::RET:
      case dxbc::Opcode::RET_C:
        mark_leader(i + 1);
        break;
      default:
        break;
    }
  }

  cfg.inst_to_block.assign(n, 0);
  auto& blocks = cfg.blocks;
  for (uint32_t i = 0; i < n; ++i) {
    if (is_leader[i]) {
      if (!blocks.empty()) blocks.back().end = i;
      blocks.push_back({i, n, {}, {}});
    }
    cfg.inst_to_block[i] = static_cast<uint32_t>(blocks.size() - 1);
  }

  auto add_edge = [&](uint32_t from, uint32_t to) {
    if (from >= blocks.size() || to >= blocks.size()) return;
    auto& s = blocks[from].succ;
    if (std::find(s.begin(), s.end(), to) == s.end()) {
      s.push_back(to);
      blocks[to].pred.push_back(from);
    }
  };

  std::vector<uint32_t> match_else(n, n), match_end(n, n), match_start(n, n);
  std::vector<uint32_t> match_end_of_else(n, n);
  std::vector<uint32_t> stack;
  std::unordered_map<uint32_t, std::vector<uint32_t>> switch_targets;
  std::vector<uint32_t> sws;
  for (uint32_t i = 0; i < n; ++i) {
    switch (insts[i].opcode) {
      case dxbc::Opcode::IF:
      case dxbc::Opcode::LOOP:
        stack.push_back(i);
        break;
      case dxbc::Opcode::ELSE:
        if (!stack.empty()) match_else[stack.back()] = i;
        break;
      case dxbc::Opcode::END_IF:
        if (!stack.empty()) {
          const uint32_t s = stack.back();
          stack.pop_back();
          match_end[s] = i;
          match_start[i] = s;
          if (match_else[s] < n) {
            match_end_of_else[match_else[s]] = i;
          }
        }
        break;
      case dxbc::Opcode::END_LOOP:
        if (!stack.empty()) {
          const uint32_t s = stack.back();
          stack.pop_back();
          match_end[s] = i;
          match_start[i] = s;
        }
        break;
      case dxbc::Opcode::SWITCH:
        stack.push_back(i);
        sws.push_back(i);
        switch_targets[i] = {};
        break;
      case dxbc::Opcode::CASE:
      case dxbc::Opcode::DEFAULT:
        if (!sws.empty()) switch_targets[sws.back()].push_back(i);
        break;
      case dxbc::Opcode::END_SWITCH:
        if (!stack.empty()) {
          const uint32_t s = stack.back();
          stack.pop_back();
          match_end[s] = i;
          match_start[i] = s;
        }
        if (!sws.empty()) sws.pop_back();
        break;
      default:
        break;
    }
  }

  auto resolve_non_else_target = [&](uint32_t inst_idx) -> uint32_t {
    while (inst_idx < n && insts[inst_idx].opcode == dxbc::Opcode::ELSE) {
      inst_idx = match_end_of_else[inst_idx];
    }
    return inst_idx;
  };

  struct CtrlFrame {
    dxbc::Opcode op;
    uint32_t start;
    uint32_t end;
  };
  std::vector<CtrlFrame> ctrl;

  for (uint32_t b = 0; b < blocks.size(); ++b) {
    const uint32_t last = blocks[b].end - 1;
    const auto op = insts[last].opcode;
    const bool has_next = (b + 1 < blocks.size());

    if (op == dxbc::Opcode::IF) {
      const uint32_t true_target = resolve_non_else_target(blocks[b].end);
      if (true_target < n) add_edge(b, cfg.inst_to_block[true_target]);
      if (match_else[last] < n) {
        add_edge(b, cfg.inst_to_block[match_else[last]]);
      } else if (match_end[last] < n) {
        add_edge(b, cfg.inst_to_block[match_end[last]]);
      }
      ctrl.push_back({op, last, match_end[last]});
    } else if (op == dxbc::Opcode::ELSE) {
      // Redirected cleanly below to b + 1 (else body).
    } else if (op == dxbc::Opcode::LOOP) {
      if (has_next) add_edge(b, b + 1);
      ctrl.push_back({op, last, match_end[last]});
    } else if (op == dxbc::Opcode::SWITCH) {
      auto it = switch_targets.find(last);
      if (it != switch_targets.end()) {
        for (uint32_t t : it->second) add_edge(b, cfg.inst_to_block[t]);
      }
      if (match_end[last] < n) add_edge(b, cfg.inst_to_block[match_end[last]]);
      ctrl.push_back({op, last, match_end[last]});
    } else if (op == dxbc::Opcode::END_LOOP) {
      if (match_start[last] < n) add_edge(b, cfg.inst_to_block[match_start[last]]);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::LOOP) ctrl.pop_back();
    } else if (op == dxbc::Opcode::END_IF) {
      const uint32_t ft = resolve_non_else_target(blocks[b].end);
      if (ft < n) add_edge(b, cfg.inst_to_block[ft]);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::IF) ctrl.pop_back();
    } else if (op == dxbc::Opcode::END_SWITCH) {
      const uint32_t ft = resolve_non_else_target(blocks[b].end);
      if (ft < n) add_edge(b, cfg.inst_to_block[ft]);
      if (!ctrl.empty() && ctrl.back().op == dxbc::Opcode::SWITCH) {
        ctrl.pop_back();
      }
    } else if (op == dxbc::Opcode::BREAK || op == dxbc::Opcode::BREAK_C) {
      for (auto it = ctrl.rbegin(); it != ctrl.rend(); ++it) {
        if (it->op == dxbc::Opcode::LOOP || it->op == dxbc::Opcode::SWITCH) {
          const uint32_t target = resolve_non_else_target(it->end + 1);
          if (target < n) add_edge(b, cfg.inst_to_block[target]);
          break;
        }
      }
      if (op == dxbc::Opcode::BREAK_C) {
        const uint32_t ft = resolve_non_else_target(blocks[b].end);
        if (ft < n) add_edge(b, cfg.inst_to_block[ft]);
      }
    } else if (op == dxbc::Opcode::CONTINUE || op == dxbc::Opcode::CONTINUE_C) {
      for (auto it = ctrl.rbegin(); it != ctrl.rend(); ++it) {
        if (it->op == dxbc::Opcode::LOOP) {
          add_edge(b, cfg.inst_to_block[it->start]);
          break;
        }
      }
      if (op == dxbc::Opcode::CONTINUE_C) {
        const uint32_t ft = resolve_non_else_target(blocks[b].end);
        if (ft < n) add_edge(b, cfg.inst_to_block[ft]);
      }
    } else if (op == dxbc::Opcode::RET) {
      // Terminates path
    } else if (op == dxbc::Opcode::RET_C) {
      const uint32_t ft = resolve_non_else_target(blocks[b].end);
      if (ft < n) add_edge(b, cfg.inst_to_block[ft]);
    } else {
      const uint32_t ft = resolve_non_else_target(blocks[b].end);
      if (ft < n) add_edge(b, cfg.inst_to_block[ft]);
    }
  }

  for (uint32_t b = 0; b < blocks.size(); ++b) {
    const uint32_t last = blocks[b].end - 1;
    if (insts[last].opcode == dxbc::Opcode::ELSE && b + 1 < blocks.size()) {
      for (uint32_t s : blocks[b].succ) {
        auto& p = blocks[s].pred;
        p.erase(std::remove(p.begin(), p.end(), b), p.end());
      }
      blocks[b].succ.clear();
      add_edge(b, b + 1);
    }
  }

  return cfg;
}

}  // namespace dxbc2hlsl::analysis
