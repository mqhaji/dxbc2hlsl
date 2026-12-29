// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/types_internal.h"

#include <algorithm>
#include <bit>
#include <limits>

namespace dxbc2hlsl::analysis {

void SolveReachingDefsAndMadPrecise(
    const dxbc::Phase& phase, const Cfg& cfg, uint32_t num_lanes,
    const std::vector<std::vector<uint32_t>>& lane_defs,
    const std::vector<std::vector<uint32_t>>& upward_uses,
    std::vector<TypeDefRec>& defs, std::vector<TypeUseRec>& uses,
    PhaseTypeInfo& info) {
  constexpr uint32_t k_invalid_id = std::numeric_limits<uint32_t>::max();
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  const uint32_t num_blocks = static_cast<uint32_t>(cfg.blocks.size());

  // Fast flat-bitset reaching definitions ONLY for lanes with upward-exposed uses.
  std::vector<uint32_t> block_gen_local(num_blocks, k_invalid_id);
  std::vector<uint64_t> in_bits;
  std::vector<uint64_t> out_bits;
  std::vector<uint64_t> tmp_in;

  for (uint32_t l = 0; l < num_lanes; ++l) {
    if (upward_uses[l].empty()) continue;
    const auto& ldefs = lane_defs[l];
    const size_t k_count = ldefs.size();
    const size_t words = (k_count + 63u) / 64u;

    std::fill(block_gen_local.begin(), block_gen_local.end(), k_invalid_id);
    for (size_t k = 0; k < k_count; ++k) {
      block_gen_local[defs[ldefs[k]].block_idx] = static_cast<uint32_t>(k);
    }

    if (words == 1) {
      in_bits.assign(num_blocks, 0ULL);
      out_bits.assign(num_blocks, 0ULL);
      bool changed = true;
      int iter = 0;
      while (changed && iter < 64) {
        changed = false;
        ++iter;
        for (uint32_t b = 0; b < num_blocks; ++b) {
          uint64_t new_in = 0ULL;
          for (uint32_t p : cfg.blocks[b].pred) new_in |= out_bits[p];
          if (new_in != in_bits[b]) {
            in_bits[b] = new_in;
            changed = true;
          }
          const uint32_t gen = block_gen_local[b];
          const uint64_t new_out =
              (gen != k_invalid_id) ? (1ULL << gen) : new_in;
          if (new_out != out_bits[b]) {
            out_bits[b] = new_out;
            changed = true;
          }
        }
      }
      for (uint32_t use_idx : upward_uses[l]) {
        auto& ur = uses[use_idx];
        uint64_t bits = in_bits[ur.block_idx];
        while (bits != 0) {
          const int tz = std::countr_zero(bits);
          const uint32_t did = ldefs[static_cast<size_t>(tz)];
          ur.reaching_defs.push_back(did);
          defs[did].use_count++;
          bits &= (bits - 1ULL);
        }
      }
    } else {
      in_bits.assign(static_cast<size_t>(num_blocks) * words, 0ULL);
      out_bits.assign(static_cast<size_t>(num_blocks) * words, 0ULL);
      tmp_in.assign(words, 0ULL);
      bool changed = true;
      int iter = 0;
      while (changed && iter < 64) {
        changed = false;
        ++iter;
        for (uint32_t b = 0; b < num_blocks; ++b) {
          const size_t base = static_cast<size_t>(b) * words;
          std::fill(tmp_in.begin(), tmp_in.end(), 0ULL);
          for (uint32_t p : cfg.blocks[b].pred) {
            const size_t p_base = static_cast<size_t>(p) * words;
            for (size_t w = 0; w < words; ++w) tmp_in[w] |= out_bits[p_base + w];
          }
          for (size_t w = 0; w < words; ++w) {
            if (tmp_in[w] != in_bits[base + w]) {
              in_bits[base + w] = tmp_in[w];
              changed = true;
            }
          }
          const uint32_t gen = block_gen_local[b];
          if (gen != k_invalid_id) {
            const size_t gw = gen / 64u;
            const uint64_t gm = 1ULL << (gen & 63u);
            for (size_t w = 0; w < words; ++w) {
              const uint64_t nw = (w == gw) ? gm : 0ULL;
              if (nw != out_bits[base + w]) {
                out_bits[base + w] = nw;
                changed = true;
              }
            }
          } else {
            for (size_t w = 0; w < words; ++w) {
              if (tmp_in[w] != out_bits[base + w]) {
                out_bits[base + w] = tmp_in[w];
                changed = true;
              }
            }
          }
        }
      }
      for (uint32_t use_idx : upward_uses[l]) {
        auto& ur = uses[use_idx];
        const size_t base = static_cast<size_t>(ur.block_idx) * words;
        for (size_t w = 0; w < words; ++w) {
          uint64_t bits = in_bits[base + w];
          while (bits != 0) {
            const int tz = std::countr_zero(bits);
            const uint32_t did = ldefs[w * 64u + static_cast<size_t>(tz)];
            ur.reaching_defs.push_back(did);
            defs[did].use_count++;
            bits &= (bits - 1ULL);
          }
        }
      }
    }
  }

  // Narrow `precise` guard on Op::Mad to cases where operand 3 (c) may come
  // from a preceding Mul/Mad, a multi-def phi, or explicit precise.
  for (uint32_t i = 0; i < n; ++i) {
    const auto& inst = phase.insts[i];
    if (inst.opcode != dxbc::Opcode::MAD) continue;
    if (inst.precise_mask != 0) {
      info.mad_needs_precise[i] = 1;
      continue;
    }
    if (inst.num_operands >= 4 && inst.operands[3].type == dxbc::OperandType::TEMP && info.has_subroutines) {
      info.mad_needs_precise[i] = 1;
    }
  }
  for (const auto& u : uses) {
    if (u.is_rel_index || u.op_idx != 3) continue;
    const auto& inst = phase.insts[u.inst_idx];
    if (inst.opcode != dxbc::Opcode::MAD) continue;
    if (info.mad_needs_precise[u.inst_idx]) continue;
    if (u.reaching_defs.size() >= 2) {
      info.mad_needs_precise[u.inst_idx] = 1;
      continue;
    }
    for (uint32_t rd : u.reaching_defs) {
      const auto def_op = phase.insts[defs[rd].inst_idx].opcode;
      if (def_op == dxbc::Opcode::MUL || def_op == dxbc::Opcode::MAD || defs[rd].is_precise) {
        info.mad_needs_precise[u.inst_idx] = 1;
        break;
      }
    }
  }
}

namespace {

bool IsSkippedNoOpSelfMov(const dxbc::Instruction& inst, uint32_t inst_idx,
                          const PhaseTypeInfo& info) {
  if (inst.opcode != dxbc::Opcode::MOV || inst.saturate || inst.precise_mask != 0 || inst.num_operands < 2) {
    return false;
  }
  const auto& dst = inst.operands[0];
  const auto& src = inst.operands[1];
  if (dst.type != dxbc::OperandType::TEMP || src.type != dxbc::OperandType::TEMP || dst.Reg() != src.Reg() || src.modifier != dxbc::OperandModifier::NONE || dst.min_precision != dxbc::MinPrecision::DEFAULT || src.min_precision != dxbc::MinPrecision::DEFAULT) {
    return false;
  }
  const uint8_t mask = MaskForOperandWrite(dst);
  if (mask == 0) return false;
  for (uint8_t c = 0; c < 4; ++c) {
    if ((mask & (1u << c)) == 0) continue;
    if (src.SourceLane(c) != c || info.GetFusedDefInst(inst_idx, 1, c) >= 0 || info.GetDefBank(inst_idx, 0, c) != info.GetUseBank(inst_idx, 1, c)) {
      return false;
    }
  }
  return true;
}

bool MapOutputOperandBit(dxbc::OperandType t, uint32_t& out_bit) {
  switch (t) {
    case dxbc::OperandType::OUTPUT_DEPTH:               out_bit = 32; return true;
    case dxbc::OperandType::OUTPUT_DEPTH_GREATER_EQUAL: out_bit = 33; return true;
    case dxbc::OperandType::OUTPUT_DEPTH_LESS_EQUAL:    out_bit = 34; return true;
    case dxbc::OperandType::OUTPUT_COVERAGE_MASK:       out_bit = 35; return true;
    case dxbc::OperandType::OUTPUT_STENCIL_REF:         out_bit = 36; return true;
    default:                                            return false;
  }
}

bool MapOutputSysValBit(dxbc::SystemValue sv, uint32_t& out_bit) {
  switch (sv) {
    case dxbc::SystemValue::DEPTH:               out_bit = 32; return true;
    case dxbc::SystemValue::DEPTH_GREATER_EQUAL: out_bit = 33; return true;
    case dxbc::SystemValue::DEPTH_LESS_EQUAL:    out_bit = 34; return true;
    case dxbc::SystemValue::COVERAGE:            out_bit = 35; return true;
    case dxbc::SystemValue::STENCIL_REF:         out_bit = 36; return true;
    default:                                     return false;
  }
}

}  // namespace

void ComputeDefiniteInit(
    const dxbc::DecodedShader& shader, const dxbc::Phase& phase, const Cfg& cfg,
    const SignatureLayout& sigs, const std::vector<TypeDefRec>& defs,
    const std::vector<TypeUseRec>& uses,
    const std::vector<StorageBank>& def_banks,
    const std::vector<uint8_t>& collapse_claimed,
    const std::vector<uint64_t>& collapse_arg_keys, uint32_t temp_count,
    PhaseTypeInfo& info) {
  info.temp_bank_needs_init.assign(temp_count, 0);
  info.output_needs_init = true;
  const uint32_t num_blocks = static_cast<uint32_t>(cfg.blocks.size());
  if (info.has_subroutines || num_blocks == 0) {
    info.temp_bank_needs_init = info.temp_bank_used;
    return;
  }

  // Forward reachability from entry block 0.
  std::vector<uint8_t> reachable(num_blocks, 0);
  std::vector<uint32_t> stack;
  stack.reserve(num_blocks);
  reachable[0] = 1;
  stack.push_back(0);
  while (!stack.empty()) {
    const uint32_t b = stack.back();
    stack.pop_back();
    for (uint32_t s : cfg.blocks[b].succ) {
      if (s < num_blocks && !reachable[s]) {
        reachable[s] = 1;
        stack.push_back(s);
      }
    }
  }

  // Build flat CSR of emitted uses per instruction.
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  auto is_emitted_use = [&](const TypeUseRec& u) -> bool {
    if (!u.is_rel_index && info.GetFusedDefInst(u.inst_idx, u.op_idx, u.lane) >= 0) {
      return false;
    }
    if (u.inst_idx < collapse_claimed.size() && collapse_claimed[u.inst_idx]) {
      const uint64_t arg_key =
          (static_cast<uint64_t>(u.inst_idx) << 8) | u.op_idx;
      if (!std::binary_search(collapse_arg_keys.begin(), collapse_arg_keys.end(),
                              arg_key)) {
        return false;
      }
    }
    return u.reg < temp_count;
  };
  std::vector<uint32_t> use_off(n + 1u, 0);
  for (const auto& u : uses) {
    if (is_emitted_use(u)) use_off[u.inst_idx + 1u]++;
  }
  for (uint32_t i = 0; i < n; ++i) use_off[i + 1u] += use_off[i];
  std::vector<uint32_t> use_csr(use_off[n]);
  std::vector<uint32_t> cursor = use_off;
  for (uint32_t ui = 0; ui < uses.size(); ++ui) {
    if (is_emitted_use(uses[ui])) {
      use_csr[cursor[uses[ui].inst_idx]++] = ui;
    }
  }

  // Build flat CSR of emitted defs per instruction.
  std::vector<uint32_t> def_off(n + 1u, 0);
  std::vector<uint8_t> skip_noop_mov(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    if (!info.fused_def_skip[i] && IsSkippedNoOpSelfMov(phase.insts[i], i, info)) {
      skip_noop_mov[i] = 1;
    }
  }
  for (uint32_t di = 0; di < defs.size(); ++di) {
    const uint32_t ii = defs[di].inst_idx;
    if (!info.fused_def_skip[ii] && !skip_noop_mov[ii] && defs[di].reg < temp_count) {
      def_off[ii + 1u]++;
    }
  }
  for (uint32_t i = 0; i < n; ++i) def_off[i + 1u] += def_off[i];
  std::vector<uint32_t> def_csr(def_off[n]);
  cursor = def_off;
  for (uint32_t di = 0; di < defs.size(); ++di) {
    const uint32_t ii = defs[di].inst_idx;
    if (!info.fused_def_skip[ii] && !skip_noop_mov[ii] && defs[di].reg < temp_count) {
      def_csr[cursor[ii]++] = di;
    }
  }

  // Which banks actually have any used temp register?
  uint8_t used_bank_mask = 0;
  for (uint8_t m : info.temp_bank_used) used_bank_mask |= m;

  const uint32_t num_lanes = temp_count * 4u;
  const size_t words = (static_cast<size_t>(num_lanes) + 63u) / 64u;
  const uint64_t tail_mask =
      (num_lanes & 63u) == 0 ? ~0ULL : ((1ULL << (num_lanes & 63u)) - 1ULL);

  struct UpwardRead {
    uint32_t block;
    uint32_t lane;
  };
  std::vector<uint64_t> block_gen;
  std::vector<uint64_t> def_in;
  std::vector<uint64_t> def_out;
  std::vector<uint64_t> local_def(words, 0ULL);
  std::vector<uint64_t> tmp_in(words, 0ULL);
  std::vector<UpwardRead> upward_reads;

  // FXC conservatively warns X4000 on variables initialized in one branch of an
  // if/else whose sibling branch terminates early (return/break/continue). Add
  // the enclosing if-header block as an extra predecessor of the merge block so
  // those variables keep `= 0`.
  std::vector<std::vector<uint32_t>> fxc_extra_preds(num_blocks);
  {
    struct IfEntry {
      uint32_t if_idx;
      uint32_t else_idx;
    };
    std::vector<IfEntry> if_stack;
    std::vector<uint32_t> loop_stack;
    for (uint32_t i = 0; i < n; ++i) {
      const auto op = phase.insts[i].opcode;
      if (op == dxbc::Opcode::IF) {
        if_stack.push_back({i, n});
      } else if (op == dxbc::Opcode::ELSE && !if_stack.empty()) {
        if_stack.back().else_idx = i;
      } else if (op == dxbc::Opcode::END_IF && !if_stack.empty()) {
        const IfEntry e = if_stack.back();
        if_stack.pop_back();
        if (e.else_idx < n && e.else_idx > e.if_idx && i > e.else_idx && i + 1 < n) {
          const uint32_t if_blk = cfg.inst_to_block[e.if_idx];
          const uint32_t after_blk = cfg.inst_to_block[i + 1];
          const uint32_t then_tail = cfg.inst_to_block[e.else_idx - 1];
          const uint32_t else_tail = cfg.inst_to_block[i - 1];
          if (if_blk < num_blocks && after_blk < num_blocks && then_tail < num_blocks && else_tail < num_blocks) {
            auto flows_to = [&](uint32_t blk_id) {
              const auto& succ = cfg.blocks[blk_id].succ;
              return std::find(succ.begin(), succ.end(), after_blk) != succ.end();
            };
            if (!flows_to(then_tail) || !flows_to(else_tail)) {
              fxc_extra_preds[after_blk].push_back(if_blk);
            }
          }
        }
      } else if (op == dxbc::Opcode::LOOP) {
        loop_stack.push_back(i);
      } else if (op == dxbc::Opcode::END_LOOP && !loop_stack.empty()) {
        const uint32_t lp = loop_stack.back();
        loop_stack.pop_back();
        if (i + 1 < n) {
          const uint32_t loop_blk = cfg.inst_to_block[lp];
          const uint32_t after_blk = cfg.inst_to_block[i + 1];
          if (loop_blk < num_blocks && after_blk < num_blocks) {
            fxc_extra_preds[after_blk].push_back(loop_blk);
          }
        }
      }
    }
  }

  if (words > 0) {
    block_gen.resize(static_cast<size_t>(num_blocks) * words, 0ULL);
    def_in.resize(static_cast<size_t>(num_blocks) * words, 0ULL);
    def_out.resize(static_cast<size_t>(num_blocks) * words, 0ULL);

    for (uint8_t b_idx = 0; b_idx < 7; ++b_idx) {
      if ((used_bank_mask & (1u << b_idx)) == 0) continue;
      const StorageBank target_bank = static_cast<StorageBank>(b_idx);
      std::fill(block_gen.begin(), block_gen.end(), 0ULL);
      upward_reads.clear();

      for (uint32_t b = 0; b < num_blocks; ++b) {
        if (!reachable[b]) continue;
        std::fill(local_def.begin(), local_def.end(), 0ULL);
        const auto& blk = cfg.blocks[b];
        for (uint32_t i = blk.start; i < blk.end; ++i) {
          for (uint32_t p = use_off[i]; p < use_off[i + 1u]; ++p) {
            const auto& u = uses[use_csr[p]];
            const StorageBank ub =
                u.is_rel_index ? info.GetRelUseBank(u.inst_idx, u.op_idx, u.rel_dim, u.lane)
                               : info.GetUseBank(u.inst_idx, u.op_idx, u.lane);
            if (ub != target_bank) continue;
            const uint32_t l = u.reg * 4u + u.lane;
            if ((local_def[l >> 6] & (1ULL << (l & 63u))) == 0) {
              upward_reads.push_back({b, l});
            }
          }
          for (uint32_t p = def_off[i]; p < def_off[i + 1u]; ++p) {
            const uint32_t di = def_csr[p];
            if (def_banks[di] != target_bank) continue;
            const uint32_t l = defs[di].reg * 4u + defs[di].lane;
            local_def[l >> 6] |= (1ULL << (l & 63u));
          }
        }
        const size_t base = static_cast<size_t>(b) * words;
        for (size_t w = 0; w < words; ++w) block_gen[base + w] = local_def[w];
      }

      if (upward_reads.empty()) continue;

      for (uint32_t b = 0; b < num_blocks; ++b) {
        const size_t base = static_cast<size_t>(b) * words;
        if (b == 0) {
          for (size_t w = 0; w < words; ++w) {
            def_in[base + w] = 0ULL;
            def_out[base + w] = block_gen[base + w];
          }
        } else if (reachable[b]) {
          for (size_t w = 0; w < words; ++w) {
            def_in[base + w] = (w + 1u == words) ? tail_mask : ~0ULL;
            def_out[base + w] = (w + 1u == words) ? tail_mask : ~0ULL;
          }
        } else {
          for (size_t w = 0; w < words; ++w) {
            def_in[base + w] = 0ULL;
            def_out[base + w] = 0ULL;
          }
        }
      }

      bool changed = true;
      int iter = 0;
      while (changed && iter < 64) {
        changed = false;
        ++iter;
        for (uint32_t b = 1; b < num_blocks; ++b) {
          if (!reachable[b]) continue;
          const size_t base = static_cast<size_t>(b) * words;
          bool any_pred = false;
          for (size_t w = 0; w < words; ++w) {
            tmp_in[w] = (w + 1u == words) ? tail_mask : ~0ULL;
          }
          for (uint32_t pr : cfg.blocks[b].pred) {
            if (!reachable[pr]) continue;
            any_pred = true;
            const size_t pbase = static_cast<size_t>(pr) * words;
            for (size_t w = 0; w < words; ++w) tmp_in[w] &= def_out[pbase + w];
          }
          for (uint32_t ep : fxc_extra_preds[b]) {
            if (!reachable[ep]) continue;
            any_pred = true;
            const size_t pbase = static_cast<size_t>(ep) * words;
            for (size_t w = 0; w < words; ++w) tmp_in[w] &= def_out[pbase + w];
          }
          if (!any_pred) std::fill(tmp_in.begin(), tmp_in.end(), 0ULL);
          for (size_t w = 0; w < words; ++w) {
            if (tmp_in[w] != def_in[base + w]) {
              def_in[base + w] = tmp_in[w];
              changed = true;
            }
            const uint64_t new_out = tmp_in[w] | block_gen[base + w];
            if (new_out != def_out[base + w]) {
              def_out[base + w] = new_out;
              changed = true;
            }
          }
        }
      }

      for (const auto& ur : upward_reads) {
        const size_t base = static_cast<size_t>(ur.block) * words;
        if ((def_in[base + (ur.lane >> 6)] & (1ULL << (ur.lane & 63u))) == 0) {
          info.temp_bank_needs_init[ur.lane >> 2] |= static_cast<uint8_t>(1u << b_idx);
        }
      }
    }
  }

  // Output definite-init check for VS/PS.
  if ((shader.stage != dxbc::ShaderStage::VERTEX && shader.stage != dxbc::ShaderStage::PIXEL) || sigs.outputs.empty()) {
    return;
  }
  uint64_t required_out_mask = 0ULL;
  for (const auto& f : sigs.outputs) {
    if (f.is_array1) return;
    if (f.reg < 8u) {
      for (uint8_t c = 0; c < 4; ++c) {
        if ((f.mask & (1u << c)) != 0) {
          required_out_mask |= (1ULL << (f.reg * 4u + c));
        }
      }
    } else {
      uint32_t bit = 0;
      if (!MapOutputSysValBit(f.sys_val, bit)) return;
      required_out_mask |= (1ULL << bit);
    }
  }
  if (required_out_mask == 0ULL) return;

  std::vector<uint64_t> out_gen(num_blocks, 0ULL);
  std::vector<uint64_t> out_in(num_blocks, 0ULL);
  std::vector<uint64_t> out_out(num_blocks, 0ULL);
  std::vector<std::pair<uint32_t, uint32_t>> upward_out_reads;
  std::vector<std::pair<uint32_t, uint64_t>> ret_checks;

  for (uint32_t b = 0; b < num_blocks; ++b) {
    if (!reachable[b]) continue;
    uint64_t local_out = 0ULL;
    const auto& blk = cfg.blocks[b];
    for (uint32_t i = blk.start; i < blk.end; ++i) {
      const auto& inst = phase.insts[i];
      const uint32_t nd = NumDestOperands(inst);
      if (!info.fused_def_skip[i]) {
        for (uint32_t si = nd; si < inst.num_operands; ++si) {
          const auto& src = inst.operands[si];
          uint32_t sys_bit = 0;
          if (src.type == dxbc::OperandType::OUTPUT) {
            if (src.Reg() >= 8u) return;
            const uint8_t rm = ReadLaneMaskForOperand(src, 0xFu, false);
            for (uint8_t c = 0; c < 4; ++c) {
              if ((rm & (1u << c)) == 0) continue;
              const uint32_t bit = src.Reg() * 4u + c;
              if ((local_out & (1ULL << bit)) == 0) {
                upward_out_reads.push_back({b, bit});
              }
            }
          } else if (MapOutputOperandBit(src.type, sys_bit)) {
            if ((local_out & (1ULL << sys_bit)) == 0) {
              upward_out_reads.push_back({b, sys_bit});
            }
          }
        }
      }
      if (inst.opcode == dxbc::Opcode::RET || inst.opcode == dxbc::Opcode::RET_C) {
        ret_checks.push_back({b, local_out});
      }
      if (!info.fused_def_skip[i]) {
        for (uint32_t di = 0; di < nd; ++di) {
          const auto& dst = inst.operands[di];
          uint32_t sys_bit = 0;
          if (dst.type == dxbc::OperandType::OUTPUT && dst.Reg() < 8u) {
            const uint8_t wm = (dst.num_components == 1) ? 1u
                               : (dst.sel_mode == dxbc::OperandSelectionMode::MASK)
                                   ? (dst.write_mask & 0xFu)
                                   : 0xFu;
            for (uint8_t c = 0; c < 4; ++c) {
              if ((wm & (1u << c)) != 0) {
                local_out |= (1ULL << (dst.Reg() * 4u + c));
              }
            }
          } else if (MapOutputOperandBit(dst.type, sys_bit)) {
            local_out |= (1ULL << sys_bit);
          }
        }
      }
    }
    out_gen[b] = local_out;
  }

  for (uint32_t b = 0; b < num_blocks; ++b) {
    if (b == 0) {
      out_in[b] = 0ULL;
      out_out[b] = out_gen[b];
    } else if (reachable[b]) {
      out_in[b] = ~0ULL;
      out_out[b] = ~0ULL;
    }
  }
  bool changed = true;
  int iter = 0;
  while (changed && iter < 64) {
    changed = false;
    ++iter;
    for (uint32_t b = 1; b < num_blocks; ++b) {
      if (!reachable[b]) continue;
      bool any_pred = false;
      uint64_t ni = ~0ULL;
      for (uint32_t pr : cfg.blocks[b].pred) {
        if (!reachable[pr]) continue;
        any_pred = true;
        ni &= out_out[pr];
      }
      if (!any_pred) ni = 0ULL;
      if (ni != out_in[b]) {
        out_in[b] = ni;
        changed = true;
      }
      const uint64_t no = ni | out_gen[b];
      if (no != out_out[b]) {
        out_out[b] = no;
        changed = true;
      }
    }
  }

  for (const auto& r : upward_out_reads) {
    if ((out_in[r.first] & (1ULL << r.second)) == 0) return;
  }
  for (const auto& rc : ret_checks) {
    if (((out_in[rc.first] | rc.second) & required_out_mask) != required_out_mask) {
      return;
    }
  }
  for (uint32_t b = 0; b < num_blocks; ++b) {
    if (!reachable[b] || !cfg.blocks[b].succ.empty()) continue;
    if ((out_out[b] & required_out_mask) != required_out_mask) return;
  }
  info.output_needs_init = false;
}

}  // namespace dxbc2hlsl::analysis
