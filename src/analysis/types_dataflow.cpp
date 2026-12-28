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

}  // namespace dxbc2hlsl::analysis
