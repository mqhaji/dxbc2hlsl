// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

#include "analysis/cfg.h"
#include "analysis/ir_utils.h"
#include "analysis/types.h"

#include <cstdint>
#include <vector>

namespace dxbc2hlsl::analysis {

bool IsFoldableAluOpcode(dxbc::Opcode op);

struct FusionDefInfo {
  uint32_t inst_idx = 0;
  uint32_t block_idx = 0;
  uint32_t use_count = 0;
  uint8_t lane = 0;
  bool is_cmp = false;
  StorageBank bank = StorageBank::FLOAT32;
};

struct FusionUseInfo {
  uint32_t inst_idx = 0;
  uint32_t block_idx = 0;
  uint32_t reg = 0;
  uint32_t single_def_id = 0;
  uint32_t reaching_def_count = 0;
  uint8_t op_idx = 0;
  uint8_t lane = 0;
  bool bool_only_use = false;
  bool is_rel_index = false;
};

struct TypeDefRec {
  uint32_t inst_idx = 0;
  uint32_t block_idx = 0;
  uint32_t reg = 0;
  uint32_t use_count = 0;
  uint8_t dst_slot = 0;
  uint8_t lane = 0;
  uint8_t flags = 0;
  bool has_raw_bits = false;
  bool is_precise = false;
  bool is_cmp = false;
  bool is_raw_load = false;
};

// Inline small vector for reaching-def IDs (avoids heap alloc for 1-2 defs).
struct SmallDefList {
  uint32_t inline_buf[2] = {};
  uint32_t count = 0;
  std::vector<uint32_t> extra;

  bool empty() const { return count == 0 && extra.empty(); }
  size_t size() const { return extra.empty() ? count : extra.size(); }
  void push_back(uint32_t v) {
    if (extra.empty()) {
      if (count < 2) {
        inline_buf[count++] = v;
        return;
      }
      extra.reserve(4);
      extra.push_back(inline_buf[0]);
      extra.push_back(inline_buf[1]);
    }
    extra.push_back(v);
  }
  uint32_t operator[](size_t i) const {
    return extra.empty() ? inline_buf[i] : extra[i];
  }
  const uint32_t* begin() const {
    return extra.empty() ? inline_buf : extra.data();
  }
  const uint32_t* end() const {
    return extra.empty() ? (inline_buf + count) : (extra.data() + extra.size());
  }
};

struct TypeUseRec {
  uint32_t inst_idx = 0;
  uint32_t block_idx = 0;
  uint32_t reg = 0;
  uint8_t op_idx = 0;
  uint8_t lane = 0;
  uint8_t flags = 0;
  uint8_t rel_dim = 0;
  bool wants_raw_bits = false;
  bool bool_only_use = false;
  bool is_rel_index = false;
  SmallDefList reaching_defs;
};

void SolveReachingDefsAndMadPrecise(
    const dxbc::Phase& phase, const Cfg& cfg, uint32_t num_lanes,
    const std::vector<std::vector<uint32_t>>& lane_defs,
    const std::vector<std::vector<uint32_t>>& upward_uses,
    std::vector<TypeDefRec>& defs, std::vector<TypeUseRec>& uses,
    PhaseTypeInfo& info);

void ComputeDefiniteInit(
    const dxbc::DecodedShader& shader, const dxbc::Phase& phase, const Cfg& cfg,
    const SignatureLayout& sigs, const std::vector<TypeDefRec>& defs,
    const std::vector<TypeUseRec>& uses,
    const std::vector<StorageBank>& def_banks,
    const std::vector<uint8_t>& collapse_claimed,
    const std::vector<uint64_t>& collapse_arg_keys, uint32_t temp_count,
    PhaseTypeInfo& info);

void RunFusionPass(const dxbc::DecodedShader& shader, const dxbc::Phase& phase,
                   const ShaderLayout& layout, const SignatureLayout& sigs,
                   const std::vector<FusionDefInfo>& defs,
                   const std::vector<FusionUseInfo>& uses, Mode mode,
                   PhaseTypeInfo& info);

void RunCollapsePass(const dxbc::DecodedShader& shader,
                     const dxbc::Phase& phase, const Cfg& cfg,
                     const SignatureLayout& sigs,
                     const std::vector<uint32_t>& def_id_table,
                     const std::vector<TypeDefRec>& defs,
                     const std::vector<TypeUseRec>& uses,
                     const std::vector<StorageBank>& def_banks,
                     Mode mode, PhaseTypeInfo& info,
                     std::vector<uint8_t>& out_claimed);

}  // namespace dxbc2hlsl::analysis
