// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

#include "analysis/types_internal.h"

#include <cstdint>
#include <span>
#include <vector>

namespace dxbc2hlsl::analysis {

struct UseLookup {
  std::vector<uint32_t> offsets;
  std::vector<uint32_t> flat_uses;
  explicit UseLookup(uint32_t n, const std::vector<TypeUseRec>& uses)
      : offsets(static_cast<size_t>(n) + 1u, 0) {
    for (const auto& u : uses) {
      if (!u.is_rel_index) offsets[static_cast<size_t>(u.inst_idx) + 1u]++;
    }
    for (uint32_t i = 0; i < n; ++i) offsets[i + 1u] += offsets[i];
    flat_uses.resize(offsets[n]);
    std::vector<uint32_t> cursor = offsets;
    for (uint32_t ui = 0; ui < uses.size(); ++ui) {
      if (!uses[ui].is_rel_index) {
        flat_uses[cursor[uses[ui].inst_idx]++] = ui;
      }
    }
  }
  std::span<const uint32_t> Uses(uint32_t inst_idx) const {
    return std::span<const uint32_t>(
        flat_uses.data() + offsets[inst_idx],
        offsets[static_cast<size_t>(inst_idx) + 1u] - offsets[inst_idx]);
  }
};

struct CollapseCtx {
  const dxbc::DecodedShader& shader;
  const dxbc::Phase& phase;
  const Cfg& cfg;
  const SignatureLayout& sigs;
  const std::vector<uint32_t>& def_id_table;
  const std::vector<TypeDefRec>& defs;
  const std::vector<TypeUseRec>& uses;
  const std::vector<StorageBank>& def_banks;
  const UseLookup& ul;
  const std::vector<uint8_t>& feeds_precise;
  const std::vector<uint8_t>& def_bool_only_uses;
  const std::vector<uint8_t>& def_float_only_uses;
  PhaseTypeInfo& info;
  std::vector<uint8_t>& claimed;

  void Commit(uint32_t sink_idx, CollapsedOp cop) const;
};

bool IsDefBoolOnly(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t lane);
bool IsDefFloatOnly(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t lane);
bool IsMaskAllCmpDefs(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t op_idx,
                      uint8_t mask);

bool IsDefaultPrec(const dxbc::Instruction& inst);
bool IsImmScalarBits(const dxbc::Operand& op, uint8_t mask, uint32_t bits);
bool OperandsSameBase(const dxbc::Operand& a, const dxbc::Operand& b,
                      uint8_t mask,
                      const std::vector<dxbc::Operand>* rel_ops = nullptr);
bool OperandsEqual(const dxbc::Operand& a, const dxbc::Operand& b,
                   uint8_t mask,
                   const std::vector<dxbc::Operand>* rel_ops = nullptr);
bool OperandsOppositeSign(const dxbc::Operand& a, const dxbc::Operand& b,
                          uint8_t mask,
                          const std::vector<dxbc::Operand>* rel_ops = nullptr);
bool IsNegMod(dxbc::OperandModifier m);
bool HasClobberBetween(const dxbc::Phase& phase, uint32_t start_inst,
                       uint32_t end_inst, const dxbc::Instruction& src_inst,
                       uint32_t op_idx, const uint32_t* skip_ids = nullptr,
                       uint8_t skip_count = 0,
                       const std::vector<dxbc::Operand>* rel_ops = nullptr);
uint8_t DpDim(dxbc::Opcode op);
bool SameBaseVecLanes(const dxbc::Operand& a, const dxbc::Operand& b,
                      uint8_t a_mask, uint8_t b_lane_count,
                      const std::vector<dxbc::Operand>* rel_ops = nullptr);
bool FindSingleProducer(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t op_idx,
                        uint8_t read_mask, uint32_t expected_use_count,
                        bool allow_broadcast, bool allow_neg_mod,
                        uint32_t& out_prod_idx);
bool SameSingleLaneProd(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t op_idx,
                        uint8_t active_mask, uint32_t expected_use_count,
                        bool allow_neg_mod, uint32_t& out_prod_idx);
bool FindProducerMatch(const CollapseCtx& ctx, uint32_t inst_idx, uint8_t op_idx,
                       uint8_t read_mask, uint32_t expected_use_count,
                       bool allow_neg_mod, uint32_t& out_prod_idx,
                       uint8_t& out_prod_mask);
bool CheckAddSubOperands(const dxbc::Instruction& add_inst,
                         uint8_t& out_neg_idx, uint8_t& out_pos_idx);

bool TryMatchSmoothstep(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchExpPowLog(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchNormalize(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchLengthDistance(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchMadReflectLerp(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchSign(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchFaceforward(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchStep(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchMaskSelectZero(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchAnyAllCmp(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchBoolMaskOp(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchFirstBitHigh(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);
bool TryMatchSaturateClamp(const CollapseCtx& ctx, uint32_t idx, uint8_t mask);

}  // namespace dxbc2hlsl::analysis
