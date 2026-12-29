// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "analysis/collapse_internal.h"
#include "analysis/types_internal.h"

#include <algorithm>
#include <limits>
#include <numeric>

namespace dxbc2hlsl::analysis {

namespace {

struct UnionFind {
  std::vector<uint32_t> parent;
  explicit UnionFind(size_t n) : parent(n) {
    std::iota(parent.begin(), parent.end(), 0u);
  }
  uint32_t Find(uint32_t x) {
    while (parent[x] != x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  }
  void Union(uint32_t a, uint32_t b) {
    a = Find(a);
    b = Find(b);
    if (a != b) parent[b] = a;
  }
};

ValueType ExpectedInputOrOutputType(const dxbc::Operand& op,
                                    const ShaderLayout& layout,
                                    const SignatureLayout& sigs) {
  switch (op.type) {
    case dxbc::OperandType::INPUT: {
      const uint8_t lane =
          op.num_components == 1 ? 0 : (op.sel_mode == dxbc::OperandSelectionMode::SELECT1 ? op.swizzle[0] : op.SourceLane(0));
      if (const auto* f = sigs.FindInput(op.Reg(), lane)) return f->type;
      return ValueType::FLOAT32;
    }
    case dxbc::OperandType::OUTPUT: {
      const uint8_t lane =
          op.num_components == 1 ? 0 : (op.sel_mode == dxbc::OperandSelectionMode::MASK ? (op.write_mask & 1 ? 0 : op.write_mask & 2 ? 1
                                                                                                               : op.write_mask & 4   ? 2
                                                                                                                                     : 3)
                                                                                        : op.SourceLane(0));
      if (const auto* f = sigs.FindOutput(op.Reg(), lane)) return f->type;
      return ValueType::FLOAT32;
    }
    case dxbc::OperandType::INPUT_THREAD_ID:
    case dxbc::OperandType::INPUT_THREAD_GROUP_ID:
    case dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP:
    case dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED:
    case dxbc::OperandType::INPUT_COVERAGE_MASK:
    case dxbc::OperandType::INPUT_PRIMITIVE_ID:
    case dxbc::OperandType::INPUT_GS_INSTANCE_ID:
    case dxbc::OperandType::OUTPUT_CONTROL_POINT_ID:
    case dxbc::OperandType::INPUT_FORK_INSTANCE_ID:
    case dxbc::OperandType::INPUT_JOIN_INSTANCE_ID:
    case dxbc::OperandType::INNER_COVERAGE:
    case dxbc::OperandType::THIS_POINTER:
    case dxbc::OperandType::OUTPUT_COVERAGE_MASK:
    case dxbc::OperandType::OUTPUT_STENCIL_REF:
      return ValueType::UINT32;
    case dxbc::OperandType::INDEXABLE_TEMP:
      if (const auto* x = layout.FindIndexableTemp(op.Reg())) {
        return x->storage_type;
      }
      return ValueType::FLOAT32;
    case dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER:
      return layout.icb_storage_type;
    case dxbc::OperandType::OUTPUT_DEPTH:
    case dxbc::OperandType::OUTPUT_DEPTH_GREATER_EQUAL:
    case dxbc::OperandType::OUTPUT_DEPTH_LESS_EQUAL:
      return ValueType::FLOAT32;
    default:
      return ValueType::UNKNOWN;
  }
}

PhaseTypeInfo AnalyzePhase(const dxbc::DecodedShader& shader,
                           const dxbc::Phase& phase,
                           const ShaderLayout& layout,
                           const SignatureLayout& sigs,
                           uint32_t max_temps, Mode mode) {
  PhaseTypeInfo info;
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  const uint32_t temp_count = std::max(phase.temp_count, max_temps);
  info.inst_count = n;
  info.temp_bank_used.assign(temp_count, 0);
  info.temp_bank_precise.assign(temp_count, 0);
  info.def_bank.assign(static_cast<size_t>(n) * 8u, StorageBank::FLOAT32);
  info.use_bank.assign(static_cast<size_t>(n) * 32u, StorageBank::FLOAT32);
  info.fused_def_skip.assign(n, 0);
  info.inst_has_fused_use.assign(n, 0);
  info.mad_needs_precise.assign(n, 0);
  info.def_float_alu_only.assign(static_cast<size_t>(n) * 8u, 0);

  if (n == 0 || temp_count == 0) return info;

  for (const auto& decl : phase.decls) {
    if (decl.opcode == dxbc::Opcode::DCL_INTERFACE || decl.opcode == dxbc::Opcode::DCL_FUNCTION_BODY) {
      info.has_subroutines = true;
      break;
    }
  }
  if (!info.has_subroutines) {
    for (const auto& inst : phase.insts) {
      if (inst.opcode == dxbc::Opcode::LABEL || inst.opcode == dxbc::Opcode::INTERFACE_CALL) {
        info.has_subroutines = true;
        break;
      }
    }
  }

  const Cfg cfg = BuildCfg(phase.insts);
  const uint32_t num_blocks = static_cast<uint32_t>(cfg.blocks.size());
  const uint32_t num_lanes = temp_count * 4u;

  // In READABLE mode (without subroutines), skip exact self-no-op instructions
  // before def/use collection so they cannot poison BOOL webs or block fusion
  // / compound assignments (e.g. FXC 9.29 `and r0.z, r0.z, 0xffffffff`).
  if (mode == Mode::READABLE && !info.has_subroutines) {
    auto is_uniform_imm = [](const dxbc::Operand& op, uint8_t mask, uint32_t bits) {
      if (op.type != dxbc::OperandType::IMMEDIATE32 || op.modifier != dxbc::OperandModifier::NONE) {
        return false;
      }
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) != 0 && op.imm32[op.SourceLane(c)] != bits) {
          return false;
        }
      }
      return true;
    };
    auto is_self_identity = [](const dxbc::Operand& dst, const dxbc::Operand& src, uint8_t mask) {
      if (src.type != dxbc::OperandType::TEMP || src.Reg() != dst.Reg() || src.modifier != dxbc::OperandModifier::NONE || src.min_precision != dxbc::MinPrecision::DEFAULT) {
        return false;
      }
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) != 0 && src.SourceLane(c) != c) return false;
      }
      return true;
    };
    for (uint32_t i = 0; i < n; ++i) {
      const auto& inst = phase.insts[i];
      if (inst.saturate || inst.precise_mask != 0 || inst.num_operands < 2) continue;
      const auto& dst = inst.operands[0];
      if (dst.type != dxbc::OperandType::TEMP || dst.min_precision != dxbc::MinPrecision::DEFAULT) {
        continue;
      }
      const uint8_t mask = MaskForOperandWrite(dst);
      if (mask == 0) continue;
      bool is_noop = false;
      if (inst.opcode == dxbc::Opcode::MOV) {
        is_noop = is_self_identity(dst, inst.operands[1], mask);
      } else if (inst.opcode == dxbc::Opcode::AND && inst.num_operands >= 3) {
        is_noop = (is_uniform_imm(inst.operands[2], mask, 0xFFFFFFFFu) && is_self_identity(dst, inst.operands[1], mask)) || (is_uniform_imm(inst.operands[1], mask, 0xFFFFFFFFu) && is_self_identity(dst, inst.operands[2], mask));
      } else if ((inst.opcode == dxbc::Opcode::OR || inst.opcode == dxbc::Opcode::XOR) && inst.num_operands >= 3) {
        is_noop = (is_uniform_imm(inst.operands[2], mask, 0u) && is_self_identity(dst, inst.operands[1], mask)) || (is_uniform_imm(inst.operands[1], mask, 0u) && is_self_identity(dst, inst.operands[2], mask));
      }
      if (is_noop) info.fused_def_skip[i] = 1;
    }
  }

  constexpr uint32_t k_invalid_id = std::numeric_limits<uint32_t>::max();
  std::vector<TypeDefRec> defs;
  defs.reserve(static_cast<size_t>(n) * 2u);
  std::vector<std::vector<uint32_t>> lane_defs(num_lanes);
  std::vector<uint32_t> def_id_table(static_cast<size_t>(n) * 8u, k_invalid_id);

  // Step 1: Collect all temp defs in ascending instIdx order.
  for (uint32_t i = 0; i < n; ++i) {
    if (info.fused_def_skip[i]) continue;
    const auto& inst = phase.insts[i];
    const uint32_t num_dst = NumDestOperands(inst);
    const auto hints = ClassifyOpcode(inst.opcode);
    const uint32_t blk = cfg.inst_to_block[i];
    for (uint32_t d = 0; d < num_dst; ++d) {
      const auto& dst = inst.operands[d];
      const uint8_t mask = MaskForOperandWrite(dst);
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        TypeDefRec dr;
        dr.inst_idx = i;
        dr.block_idx = blk;
        dr.dst_slot = static_cast<uint8_t>(d);
        dr.reg = dst.Reg();
        dr.lane = c;
        dr.flags = hints.def_flags;
        if (d == 0 && dst.min_precision != dxbc::MinPrecision::DEFAULT) {
          dr.flags = MinPrecToFlag(dst.min_precision);
        }
        dr.is_precise = (inst.precise_mask & (1u << c)) != 0;
        dr.is_cmp = hints.is_cmp;

        if (d == 1 && IsTiledStatusOpcode(inst.opcode)) {
          dr.flags = FLAG_U;
          dr.has_raw_bits = true;
          dr.is_cmp = false;
        } else if (inst.opcode == dxbc::Opcode::MOV && inst.num_operands >= 2) {
          const auto& src = inst.operands[1];
          if (src.type == dxbc::OperandType::IMMEDIATE32) {
            const uint32_t bits = src.imm32[src.SourceLane(c)];
            if (IsSubnormalOrRawIntBits(bits)) {
              dr.has_raw_bits = true;
            } else if (bits != 0u) {
              dr.flags |= FLAG_F;
            }
          } else {
            const auto st = ExpectedInputOrOutputType(src, layout, sigs);
            if (st == ValueType::UINT32 || st == ValueType::MIN16_UINT) {
              dr.flags |= FLAG_U;
              dr.has_raw_bits = true;
            } else if (st == ValueType::SINT32 || st == ValueType::MIN16_INT) {
              dr.flags |= FLAG_S;
              dr.has_raw_bits = true;
            } else if (st == ValueType::FLOAT32 || st == ValueType::MIN16_FLOAT) {
              dr.flags |= FLAG_F;
            }
          }
        } else if (inst.opcode == dxbc::Opcode::MOV_C && inst.num_operands >= 4) {
          for (uint32_t si = 2; si <= 3; ++si) {
            const auto& src = inst.operands[si];
            if (src.type == dxbc::OperandType::IMMEDIATE32) {
              const uint32_t bits = src.imm32[src.SourceLane(c)];
              if (IsSubnormalOrRawIntBits(bits)) {
                dr.has_raw_bits = true;
              } else if (bits != 0u) {
                dr.flags |= FLAG_F;
              }
            }
          }
        } else if (inst.opcode == dxbc::Opcode::RES_INFO) {
          if (inst.res_info_return == dxbc::ResInfoReturnType::UINT) {
            dr.flags = FLAG_U;
            dr.has_raw_bits = true;
          } else {
            dr.flags = FLAG_F;
          }
        } else if (inst.opcode == dxbc::Opcode::SAMPLE_INFO) {
          if ((inst.raw_token & 0x800u) != 0) {
            dr.flags = FLAG_U;
            dr.has_raw_bits = true;
          } else {
            dr.flags = FLAG_F;
          }
        } else if (inst.opcode == dxbc::Opcode::LD || inst.opcode == dxbc::Opcode::LD_MS || inst.opcode == dxbc::Opcode::LD_S || inst.opcode == dxbc::Opcode::LD_MS_S) {
          dxbc::ReturnType rt = dxbc::ReturnType::FLOAT;
          for (uint32_t oi = 1; oi < inst.num_operands; ++oi) {
            if (inst.operands[oi].type == dxbc::OperandType::RESOURCE) {
              if (const auto* srv = layout.FindSrv(inst.operands[oi].Reg())) {
                rt = srv->return_type;
              }
              break;
            }
          }
          if (rt == dxbc::ReturnType::UINT) {
            dr.flags = FLAG_U;
            dr.has_raw_bits = true;
          } else if (rt == dxbc::ReturnType::SINT) {
            dr.flags = FLAG_S;
            dr.has_raw_bits = true;
          } else {
            dr.flags = FLAG_F;
          }
        } else if (inst.opcode == dxbc::Opcode::LD_UAV_TYPED || inst.opcode == dxbc::Opcode::LD_UAV_TYPED_S) {
          dxbc::ReturnType rt = dxbc::ReturnType::FLOAT;
          for (uint32_t oi = 1; oi < inst.num_operands; ++oi) {
            if (inst.operands[oi].type == dxbc::OperandType::UNORDERED_ACCESS_VIEW) {
              if (const auto* uav = layout.FindUav(inst.operands[oi].Reg())) {
                rt = uav->return_type;
              }
              break;
            }
          }
          if (rt == dxbc::ReturnType::UINT) {
            dr.flags = FLAG_U;
            dr.has_raw_bits = true;
          } else if (rt == dxbc::ReturnType::SINT) {
            dr.flags = FLAG_S;
            dr.has_raw_bits = true;
          } else {
            dr.flags = FLAG_F;
          }
        } else if (inst.opcode == dxbc::Opcode::LD_STRUCTURED || inst.opcode == dxbc::Opcode::LD_STRUCTURED_S) {
          bool is_int_elem = true;
          const uint32_t off_oi = (inst.opcode == dxbc::Opcode::LD_STRUCTURED_S) ? 3u : 2u;
          const uint32_t res_oi = off_oi + 1u;
          if (inst.num_operands > res_oi && inst.operands[res_oi].type == dxbc::OperandType::RESOURCE) {
            if (const auto* srv = layout.FindSrv(inst.operands[res_oi].Reg())) {
              if (srv->rdef_struct && !srv->rdef_struct->vars.empty()) {
                CBufferMemberRef ref;
                const uint32_t off = inst.operands[off_oi].type == dxbc::OperandType::IMMEDIATE32
                                         ? inst.operands[off_oi].imm32[0] + inst.operands[res_oi].SourceLane(c) * 4u
                                         : 0u;
                if (ResolveCBufferMemberAtByteOffset(*srv->rdef_struct, off, ref)) {
                  is_int_elem = (ref.base_type == ValueType::UINT32 || ref.base_type == ValueType::SINT32);
                }
              }
            }
          }
          dr.flags = is_int_elem ? FLAG_U : FLAG_F;
          dr.has_raw_bits = is_int_elem;
          if (d == 0) dr.is_raw_load = true;
        } else if (inst.opcode == dxbc::Opcode::LD_RAW || inst.opcode == dxbc::Opcode::LD_RAW_S) {
          dr.has_raw_bits = true;
          if (d == 0) dr.is_raw_load = true;
        } else if (inst.opcode == dxbc::Opcode::F32TO_F16 || inst.opcode == dxbc::Opcode::D_ADD || inst.opcode == dxbc::Opcode::D_MUL || inst.opcode == dxbc::Opcode::D_MIN || inst.opcode == dxbc::Opcode::D_MAX || inst.opcode == dxbc::Opcode::D_DIV || inst.opcode == dxbc::Opcode::D_RCP || inst.opcode == dxbc::Opcode::D_FMA || inst.opcode == dxbc::Opcode::D_MOV || inst.opcode == dxbc::Opcode::D_MOV_C || inst.opcode == dxbc::Opcode::FTO_D || inst.opcode == dxbc::Opcode::ITO_D || inst.opcode == dxbc::Opcode::UTO_D || hints.def_flags == FLAG_U || hints.def_flags == FLAG_S) {
          dr.has_raw_bits = true;
        }

        const uint32_t id = static_cast<uint32_t>(defs.size());
        defs.push_back(dr);
        if (dr.reg < temp_count && dr.lane < 4u) {
          lane_defs[static_cast<size_t>(dr.reg) * 4u + dr.lane].push_back(id);
          def_id_table[DefSlotIdx(i, d, c)] = id;
        }
      }
    }
  }

  // Step 2: Single linear pass collecting all temp uses; resolve local/single-def
  // immediately and queue only upward-exposed multi-def uses for bitset dataflow.
  std::vector<TypeUseRec> uses;
  uses.reserve(static_cast<size_t>(n) * 3u);
  std::vector<uint32_t> cur_def(num_lanes, k_invalid_id);
  std::vector<uint32_t> touched_lanes;
  touched_lanes.reserve(64);
  std::vector<std::vector<uint32_t>> upward_uses(num_lanes);

  for (uint32_t b = 0; b < num_blocks; ++b) {
    const auto& blk = cfg.blocks[b];
    for (uint32_t i = blk.start; i < blk.end; ++i) {
      if (info.fused_def_skip[i]) continue;
      const auto& inst = phase.insts[i];
      const uint32_t num_dst = NumDestOperands(inst);
      const uint8_t dst_mask = [&]() -> uint8_t {
        if (num_dst == 0) return 0xFu;
        uint8_t m = MaskForOperandWrite(inst.operands[0]);
        if (num_dst > 1) m |= MaskForOperandWrite(inst.operands[1]);
        return m;
      }();
      const auto hints = ClassifyOpcode(inst.opcode);
      const bool scalar_op =
          hints.is_bool_cond_op || inst.opcode == dxbc::Opcode::SWITCH;
      const bool is_multi_lane_op = IsMultiLaneReadOpcode(inst.opcode);

      auto record_temp_use = [&](uint32_t op_idx, const dxbc::Operand& op,
                                 uint8_t read_mask, uint8_t use_flags,
                                 bool bool_only, bool raw_bits,
                                 bool is_rel = false, uint32_t rel_dim = 0) {
        if (op.type != dxbc::OperandType::TEMP) return;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((read_mask & (1u << c)) == 0) continue;
          if (op.Reg() >= temp_count) continue;
          const uint32_t l = op.Reg() * 4u + c;
          if (l >= num_lanes) continue;
          TypeUseRec ur;
          ur.inst_idx = i;
          ur.block_idx = b;
          ur.op_idx = static_cast<uint8_t>(op_idx);
          ur.reg = op.Reg();
          ur.lane = c;
          ur.flags = use_flags;
          ur.bool_only_use = bool_only;
          ur.wants_raw_bits = raw_bits;
          ur.is_rel_index = is_rel;
          ur.rel_dim = static_cast<uint8_t>(rel_dim);

          const uint32_t use_idx = static_cast<uint32_t>(uses.size());
          if (cur_def[l] != k_invalid_id) {
            ur.reaching_defs.push_back(cur_def[l]);
            defs[cur_def[l]].use_count++;
          } else if (lane_defs[l].size() == 1 || (info.has_subroutines && !lane_defs[l].empty())) {
            ur.reaching_defs.push_back(lane_defs[l][0]);
            defs[lane_defs[l][0]].use_count++;
          } else if (lane_defs[l].size() > 1) {
            upward_uses[l].push_back(use_idx);
          }
          uses.push_back(std::move(ur));
        }
      };

      for (uint32_t op_idx = num_dst; op_idx < inst.num_operands; ++op_idx) {
        const auto& src = inst.operands[op_idx];
        uint8_t read_mask = ReadLaneMaskForOperand(
            src, is_multi_lane_op ? 0xFu : (dst_mask == 0 ? 0xFu : dst_mask),
            scalar_op || (hints.is_mov_c && op_idx == 1 && dst_mask != 0xFu && src.sel_mode == dxbc::OperandSelectionMode::SELECT1));
        if (inst.opcode == dxbc::Opcode::STORE_RAW || inst.opcode == dxbc::Opcode::STORE_STRUCTURED || inst.opcode == dxbc::Opcode::STORE_UAV_TYPED) {
          read_mask = ReadLaneMaskForOperand(src, 0xFu, false);
        }
        uint8_t u_flags = hints.use_flags;
        bool bool_only = hints.is_bool_cond_op;
        bool raw_bits = (hints.use_flags == FLAG_U || hints.use_flags == FLAG_S);

        if (hints.is_mov_c && op_idx == 1) {
          u_flags = FLAG_B;
          bool_only = true;
          raw_bits = false;
        } else if (inst.opcode == dxbc::Opcode::MOV && num_dst > 0) {
          const auto dt = ExpectedInputOrOutputType(inst.operands[0], layout, sigs);
          if (dt == ValueType::UINT32 || dt == ValueType::MIN16_UINT) {
            u_flags = FLAG_U;
            raw_bits = true;
          } else if (dt == ValueType::SINT32 || dt == ValueType::MIN16_INT) {
            u_flags = FLAG_S;
            raw_bits = true;
          } else if (dt == ValueType::FLOAT32 || dt == ValueType::MIN16_FLOAT) {
            u_flags = FLAG_F;
          }
        }
        if (src.min_precision != dxbc::MinPrecision::DEFAULT) {
          u_flags = MinPrecToFlag(src.min_precision);
          raw_bits = false;
        }
        if (inst.opcode == dxbc::Opcode::STORE_RAW || inst.opcode == dxbc::Opcode::STORE_STRUCTURED || inst.opcode == dxbc::Opcode::SWITCH) {
          u_flags = FLAG_U;
          raw_bits = true;
        }
        record_temp_use(op_idx, src, read_mask, u_flags, bool_only, raw_bits);

        for (uint32_t d = 0; d < src.index_dims && d < 3; ++d) {
          const int32_t ridx = src.indices[d].rel_operand_idx;
          if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relative_operands.size()) {
            const auto& rel_op = shader.relative_operands[ridx];
            if (rel_op.type == dxbc::OperandType::TEMP) {
              const uint8_t rm = ReadLaneMaskForOperand(rel_op, 1u, true);
              record_temp_use(op_idx, rel_op, rm, FLAG_U, false, true, true, d);
            }
          }
        }
      }
      for (uint32_t di = 0; di < num_dst; ++di) {
        const auto& dst = inst.operands[di];
        for (uint32_t d = 0; d < dst.index_dims && d < 3; ++d) {
          const int32_t ridx = dst.indices[d].rel_operand_idx;
          if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relative_operands.size()) {
            const auto& rel_op = shader.relative_operands[ridx];
            if (rel_op.type == dxbc::OperandType::TEMP) {
              const uint8_t rm = ReadLaneMaskForOperand(rel_op, 1u, true);
              record_temp_use(di, rel_op, rm, FLAG_U, false, true, true, d);
            }
          }
        }
      }

      for (uint32_t d = 0; d < num_dst; ++d) {
        const auto& dst = inst.operands[d];
        const uint8_t mask = MaskForOperandWrite(dst);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint32_t id = def_id_table[DefSlotIdx(i, d, c)];
          if (id != k_invalid_id && dst.Reg() < temp_count) {
            const uint32_t l = dst.Reg() * 4u + c;
            if (l < num_lanes) {
              if (cur_def[l] == k_invalid_id) touched_lanes.push_back(l);
              cur_def[l] = id;
            }
          }
        }
      }
    }
    for (uint32_t l : touched_lanes) cur_def[l] = k_invalid_id;
    touched_lanes.clear();
  }

  // Step 3: Flat-bitset reaching definitions & narrow Op::Mad precise guard.
  SolveReachingDefsAndMadPrecise(phase, cfg, num_lanes, lane_defs, upward_uses,
                                 defs, uses, info);

  // Step 4: Union reaching defs per use into live-range Webs.
  UnionFind uf(defs.size());
  if (info.has_subroutines) {
    for (uint32_t l = 0; l < num_lanes; ++l) {
      for (size_t k = 1; k < lane_defs[l].size(); ++k) {
        uf.Union(lane_defs[l][0], lane_defs[l][k]);
      }
    }
  } else {
    for (const auto& u : uses) {
      for (size_t k = 1; k < u.reaching_defs.size(); ++k) {
        uf.Union(u.reaching_defs[0], u.reaching_defs[k]);
      }
    }
  }

  struct WebInfo {
    uint8_t def_flags = 0;
    uint8_t use_flags = 0;
    bool has_raw_bits = false;
    bool any_non_bool_use = false;
    bool all_defs_cmp = true;
    bool all_defs_float_or_raw_load = true;
    bool any_raw_load_def = false;
    bool any_copy_or_non_float_alu_use = false;
    bool has_any_def = false;
    bool has_any_use = false;
    bool is_precise = false;
  };
  std::vector<WebInfo> webs(defs.size());
  for (uint32_t d = 0; d < defs.size(); ++d) {
    auto& w = webs[uf.Find(d)];
    w.has_any_def = true;
    w.def_flags |= defs[d].flags;
    w.has_raw_bits |= defs[d].has_raw_bits;
    w.is_precise |= defs[d].is_precise;
    if (!defs[d].is_cmp) w.all_defs_cmp = false;
    if (defs[d].is_raw_load) {
      w.any_raw_load_def = true;
    } else if (defs[d].has_raw_bits || defs[d].is_cmp || defs[d].flags != FLAG_F) {
      w.all_defs_float_or_raw_load = false;
    }
  }
  for (const auto& u : uses) {
    if (u.reaching_defs.empty()) continue;
    auto& w = webs[uf.Find(u.reaching_defs[0])];
    w.has_any_use = true;
    w.use_flags |= u.flags;
    if (!u.bool_only_use) w.any_non_bool_use = true;
    if (u.wants_raw_bits) w.has_raw_bits = true;
    const auto uop = phase.insts[u.inst_idx].opcode;
    const auto uh = ClassifyOpcode(uop);
    if (u.is_rel_index || u.wants_raw_bits || u.flags != FLAG_F || uh.is_copy || uop == dxbc::Opcode::MOV || uop == dxbc::Opcode::MOV_C || uop == dxbc::Opcode::SWAP_C) {
      w.any_copy_or_non_float_alu_use = true;
    }
  }

  bool prop_changed = true;
  int prop_iter = 0;
  while (prop_changed && prop_iter < 16) {
    prop_changed = false;
    ++prop_iter;
    for (const auto& u : uses) {
      if (u.is_rel_index || u.reaching_defs.empty()) continue;
      const auto& inst = phase.insts[u.inst_idx];
      const auto hints = ClassifyOpcode(inst.opcode);
      if (!hints.is_copy) continue;
      if (hints.is_mov_c && u.op_idx == 1) continue;
      const auto& src_w = webs[uf.Find(u.reaching_defs[0])];
      if (!src_w.has_raw_bits && !(src_w.def_flags & (FLAG_U | FLAG_S))) continue;

      const uint32_t num_dst = NumDestOperands(inst);
      for (uint32_t d = 0; d < num_dst; ++d) {
        const auto& dst = inst.operands[d];
        const uint8_t mask = MaskForOperandWrite(dst);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint32_t did = def_id_table[DefSlotIdx(u.inst_idx, d, c)];
          if (did == k_invalid_id) continue;
          auto& dw = webs[uf.Find(did)];
          if (!dw.has_raw_bits) {
            dw.has_raw_bits = true;
            dw.def_flags |= (src_w.def_flags & (FLAG_U | FLAG_S)) ? (src_w.def_flags & (FLAG_U | FLAG_S)) : FLAG_U;
            prop_changed = true;
          }
        }
      }
    }
  }

  std::vector<StorageBank> web_bank(defs.size(), StorageBank::FLOAT32);
  std::vector<uint8_t> web_raw_load_float_alu(defs.size(), 0);
  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (uf.Find(d) != d) continue;
    const auto& w = webs[d];
    const uint8_t all_flags = w.def_flags | w.use_flags;
    const bool is_float_alu_raw_load =
        mode == Mode::READABLE && w.has_any_def && w.has_any_use && w.any_raw_load_def && w.all_defs_float_or_raw_load && !w.any_copy_or_non_float_alu_use && w.use_flags == FLAG_F;
    if (is_float_alu_raw_load) {
      web_raw_load_float_alu[d] = 1;
    }

    if (w.all_defs_cmp && w.has_any_def && w.has_any_use && !w.any_non_bool_use && !w.has_raw_bits) {
      web_bank[d] = StorageBank::BOOL;
    } else if (w.all_defs_cmp && w.has_any_def && w.any_non_bool_use) {
      web_bank[d] = StorageBank::UINT32;
    } else if (is_float_alu_raw_load) {
      web_bank[d] = StorageBank::FLOAT32;
    } else if (!w.has_raw_bits && w.def_flags == FLAG_MF && (w.use_flags == 0 || w.use_flags == FLAG_MF)) {
      web_bank[d] = StorageBank::MIN16_FLOAT;
    } else if (!w.has_raw_bits && w.def_flags == FLAG_MI && (w.use_flags == 0 || w.use_flags == FLAG_MI)) {
      web_bank[d] = StorageBank::MIN16_INT;
    } else if (!w.has_raw_bits && w.def_flags == FLAG_MU && (w.use_flags == 0 || w.use_flags == FLAG_MU)) {
      web_bank[d] = StorageBank::MIN16_UINT;
    } else if (w.has_raw_bits || (all_flags & FLAG_U) != 0) {
      if ((all_flags & FLAG_S) != 0 && (all_flags & (FLAG_U | FLAG_F)) == 0) {
        web_bank[d] = StorageBank::SINT32;
      } else {
        web_bank[d] = StorageBank::UINT32;
      }
    } else if ((all_flags & FLAG_S) != 0 && (all_flags & FLAG_F) == 0) {
      web_bank[d] = StorageBank::SINT32;
    } else {
      web_bank[d] = StorageBank::FLOAT32;
    }
  }

  for (uint32_t d = 0; d < defs.size(); ++d) {
    const uint32_t root = uf.Find(d);
    const StorageBank bank = web_bank[root];
    const size_t slot = DefSlotIdx(defs[d].inst_idx, defs[d].dst_slot, defs[d].lane);
    info.def_bank[slot] = bank;
    if (defs[d].is_raw_load && web_raw_load_float_alu[root]) {
      info.def_float_alu_only[slot] = 1;
    }
    if (defs[d].reg < temp_count && defs[d].is_precise) {
      info.temp_bank_precise[defs[d].reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }
  for (const auto& u : uses) {
    StorageBank bank = StorageBank::FLOAT32;
    if (!u.reaching_defs.empty()) {
      bank = web_bank[uf.Find(u.reaching_defs[0])];
    }
    if (u.is_rel_index) {
      info.rel_use_bank[RelUseKey(u.inst_idx, u.op_idx, u.rel_dim, u.lane)] = bank;
    } else {
      info.use_bank[UseSlotIdx(u.inst_idx, u.op_idx, u.lane)] = bank;
    }
  }

  std::vector<uint8_t> collapse_claimed;
  if (!info.has_subroutines) {
    std::vector<StorageBank> def_banks(defs.size(), StorageBank::FLOAT32);
    for (uint32_t d = 0; d < defs.size(); ++d) {
      def_banks[d] = web_bank[uf.Find(d)];
    }
    RunCollapsePass(shader, phase, cfg, sigs, def_id_table, defs, uses, def_banks, mode,
                    info, collapse_claimed);

    // Promote Uint32 webs whose every non-skipped def is either a Float32
    // collapse sink (e.g. SelectZero / Step / BoolAnd(select_one_float)), a
    // pure float def, or a non-raw immediate MOV, with at least one Float32
    // collapse sink, and whose every live use is pure float.
    if (!info.collapsed_ops.empty()) {
      std::vector<uint8_t> web_has_def(defs.size(), 0);
      std::vector<uint8_t> web_has_float_collapse(defs.size(), 0);
      std::vector<uint8_t> web_all_float_collapse(defs.size(), 1);
      std::vector<uint8_t> web_all_float_use(defs.size(), 1);
      for (uint32_t d = 0; d < defs.size(); ++d) {
        if (info.fused_def_skip[defs[d].inst_idx]) continue;
        const uint32_t root = uf.Find(d);
        if (web_bank[root] != StorageBank::UINT32) continue;
        web_has_def[root] = 1;
        const auto cit = info.collapsed_ops.find(defs[d].inst_idx);
        if (cit != info.collapsed_ops.end() && cit->second.value_type == static_cast<uint8_t>(ValueType::FLOAT32)) {
          web_has_float_collapse[root] = 1;
          continue;
        }
        const bool is_pure_float_def =
            (defs[d].flags == FLAG_F && !defs[d].has_raw_bits && !defs[d].is_cmp);
        const auto& dinst = phase.insts[defs[d].inst_idx];
        const bool is_non_raw_imm_mov =
            (dinst.opcode == dxbc::Opcode::MOV && dinst.num_operands >= 2 && dinst.operands[1].type == dxbc::OperandType::IMMEDIATE32 && !defs[d].has_raw_bits);
        if (!is_pure_float_def && !is_non_raw_imm_mov) {
          web_all_float_collapse[root] = 0;
        }
      }
      for (const auto& u : uses) {
        if (u.reaching_defs.empty()) continue;
        if (info.fused_def_skip[u.inst_idx] && u.inst_idx < collapse_claimed.size() && collapse_claimed[u.inst_idx]) {
          continue;
        }
        const uint32_t root = uf.Find(u.reaching_defs[0]);
        if (!web_has_def[root]) continue;
        if (u.is_rel_index || u.wants_raw_bits || u.flags != FLAG_F) {
          web_all_float_use[root] = 0;
        }
      }
      bool promoted_any = false;
      for (uint32_t r = 0; r < defs.size(); ++r) {
        if (web_has_def[r] && web_has_float_collapse[r] && web_all_float_collapse[r] && web_all_float_use[r]) {
          web_bank[r] = StorageBank::FLOAT32;
          promoted_any = true;
        }
      }
      if (promoted_any) {
        for (uint32_t d = 0; d < defs.size(); ++d) {
          const StorageBank bank = web_bank[uf.Find(d)];
          info.def_bank[DefSlotIdx(defs[d].inst_idx, defs[d].dst_slot,
                                   defs[d].lane)] = bank;
        }
        for (const auto& u : uses) {
          if (u.is_rel_index || u.reaching_defs.empty()) continue;
          const StorageBank bank = web_bank[uf.Find(u.reaching_defs[0])];
          info.use_bank[UseSlotIdx(u.inst_idx, u.op_idx, u.lane)] = bank;
        }
      }

      // Promote Uint32 webs whose every non-skipped def is a bool-valued
      // collapse sink (ANY_CMP/ALL_CMP/BOOL_AND/BOOL_OR) and whose every live
      // use is a bool-only use to StorageBank::BOOL.
      std::vector<uint8_t> any_has_def(defs.size(), 0);
      std::vector<uint8_t> any_all_collapse(defs.size(), 1);
      std::vector<uint8_t> any_all_bool_use(defs.size(), 1);
      for (uint32_t d = 0; d < defs.size(); ++d) {
        if (info.fused_def_skip[defs[d].inst_idx]) continue;
        const uint32_t root = uf.Find(d);
        if (web_bank[root] != StorageBank::UINT32) continue;
        any_has_def[root] = 1;
        const auto cit = info.collapsed_ops.find(defs[d].inst_idx);
        const bool is_bool_collapse =
            cit != info.collapsed_ops.end() && !cit->second.select_one_float && (cit->second.kind == CollapseKind::ANY_CMP || cit->second.kind == CollapseKind::ALL_CMP || cit->second.kind == CollapseKind::BOOL_AND || cit->second.kind == CollapseKind::BOOL_OR);
        const bool is_promotable_cmp =
            defs[d].is_cmp && phase.insts[defs[d].inst_idx].opcode != dxbc::Opcode::CHECK_ACCESS_FULLY_MAPPED;
        if (!is_bool_collapse && !is_promotable_cmp) {
          any_all_collapse[root] = 0;
        }
      }
      for (const auto& u : uses) {
        if (u.reaching_defs.empty()) continue;
        if (info.fused_def_skip[u.inst_idx] && u.inst_idx < collapse_claimed.size() && collapse_claimed[u.inst_idx]) {
          continue;
        }
        const uint32_t root = uf.Find(u.reaching_defs[0]);
        if (!any_has_def[root]) continue;
        bool is_collapsed_bool_cond = false;
        if (!u.is_rel_index) {
          const auto cit = info.collapsed_ops.find(u.inst_idx);
          if (cit != info.collapsed_ops.end()) {
            const auto& cop = cit->second;
            if ((cop.kind == CollapseKind::BOOL_AND || cop.kind == CollapseKind::BOOL_OR)) {
              if (cop.cmp_opcode == 0 && cop.args[0].inst_idx == u.inst_idx && cop.args[0].op_idx == u.op_idx) {
                is_collapsed_bool_cond = true;
              }
              if (cop.cmp_opcode2 == 0 && cop.args[2].inst_idx == u.inst_idx && cop.args[2].op_idx == u.op_idx) {
                is_collapsed_bool_cond = true;
              }
            } else if (cop.kind == CollapseKind::SELECT_ZERO && cop.cmp_opcode == 0 && cop.args[0].inst_idx == u.inst_idx && cop.args[0].op_idx == u.op_idx) {
              is_collapsed_bool_cond = true;
            }
          }
        }
        if (u.is_rel_index || (!u.bool_only_use && !is_collapsed_bool_cond)) {
          any_all_bool_use[root] = 0;
        }
      }
      bool promoted_any_bool = false;
      for (uint32_t r = 0; r < defs.size(); ++r) {
        if (any_has_def[r] && any_all_collapse[r] && any_all_bool_use[r]) {
          web_bank[r] = StorageBank::BOOL;
          promoted_any_bool = true;
        }
      }
      if (promoted_any_bool) {
        for (uint32_t d = 0; d < defs.size(); ++d) {
          const StorageBank bank = web_bank[uf.Find(d)];
          info.def_bank[DefSlotIdx(defs[d].inst_idx, defs[d].dst_slot,
                                   defs[d].lane)] = bank;
        }
        for (const auto& u : uses) {
          if (u.is_rel_index || u.reaching_defs.empty()) continue;
          const StorageBank bank = web_bank[uf.Find(u.reaching_defs[0])];
          info.use_bank[UseSlotIdx(u.inst_idx, u.op_idx, u.lane)] = bank;
        }
      }
    }

    std::vector<FusionDefInfo> f_defs;
    f_defs.reserve(defs.size());
    for (uint32_t d = 0; d < defs.size(); ++d) {
      f_defs.push_back({defs[d].inst_idx, defs[d].block_idx, defs[d].use_count,
                        defs[d].lane, defs[d].is_cmp, web_bank[uf.Find(d)]});
    }
    std::vector<FusionUseInfo> f_uses;
    f_uses.reserve(uses.size());
    for (const auto& u : uses) {
      if (collapse_claimed[u.inst_idx]) continue;
      f_uses.push_back({u.inst_idx, u.block_idx, u.reg,
                        u.reaching_defs.empty() ? 0u : u.reaching_defs[0],
                        static_cast<uint32_t>(u.reaching_defs.size()), u.op_idx,
                        u.lane, u.bool_only_use, u.is_rel_index});
    }
    // Suppress fusion of any def claimed by a collapse.
    for (auto& fd : f_defs) {
      if (collapse_claimed[fd.inst_idx]) fd.use_count = 0;
    }
    RunFusionPass(shader, phase, layout, sigs, f_defs, f_uses, mode, info);

    // Fuse single-use ANY_CMP / ALL_CMP collapse sinks into bool-only consumers
    // (e.g. `if (any(r0.xy < 0.0)) discard;`).
    if (mode == Mode::READABLE && !info.collapsed_ops.empty()) {
      for (const auto& u : uses) {
        if (u.is_rel_index || !u.bool_only_use || u.reaching_defs.size() != 1) continue;
        if (collapse_claimed[u.inst_idx]) continue;
        const auto& dr = defs[u.reaching_defs[0]];
        const uint32_t sink_idx = dr.inst_idx;
        if (dr.use_count != 1 || dr.block_idx != u.block_idx || sink_idx >= u.inst_idx) {
          continue;
        }
        if (info.fused_def_skip[sink_idx]) continue;
        if (web_bank[uf.Find(u.reaching_defs[0])] != StorageBank::BOOL) continue;
        const auto cit = info.collapsed_ops.find(sink_idx);
        if (cit == info.collapsed_ops.end()) continue;
        const auto& cop = cit->second;
        const bool is_bool_pair =
            (cop.kind == CollapseKind::BOOL_AND || cop.kind == CollapseKind::BOOL_OR) && !cop.select_one_float;
        const bool is_any_all =
            (cop.kind == CollapseKind::ANY_CMP || cop.kind == CollapseKind::ALL_CMP);
        if (!is_any_all && !is_bool_pair) {
          continue;
        }
        const uint32_t first_cmp = is_bool_pair
                                       ? std::min(cop.args[0].inst_idx, cop.args[2].inst_idx)
                                       : cop.args[0].inst_idx;
        bool barrier = false;
        for (uint32_t k = first_cmp + 1; k < u.inst_idx; ++k) {
          const auto op = phase.insts[k].opcode;
          if (op == dxbc::Opcode::DISCARD || op == dxbc::Opcode::SYNC || op == dxbc::Opcode::INTERFACE_CALL) {
            barrier = true;
            break;
          }
        }
        if (barrier) continue;
        uint32_t skip[7] = {};
        uint8_t skip_n = 0;
        for (uint8_t k = 0; k < cop.consumed_count && skip_n < 6; ++k) {
          skip[skip_n++] = cop.consumed_insts[k];
        }
        skip[skip_n++] = sink_idx;
        bool clobbered = false;
        if (is_bool_pair) {
          for (uint8_t a = 0; a < 4; ++a) {
            if ((a == 1 && cop.cmp_opcode == 0) || (a == 3 && cop.cmp_opcode2 == 0)) {
              continue;
            }
            const auto& ref = cop.args[a];
            if (HasClobberBetween(phase, ref.inst_idx, u.inst_idx,
                                  phase.insts[ref.inst_idx], ref.op_idx, skip,
                                  skip_n, &shader.relative_operands)) {
              clobbered = true;
              break;
            }
          }
        } else {
          const uint32_t cmp_idx = cop.args[0].inst_idx;
          const auto& cmp_i = phase.insts[cmp_idx];
          clobbered = HasClobberBetween(phase, cmp_idx, u.inst_idx, cmp_i, 1, skip, skip_n,
                                        &shader.relative_operands)
                      || HasClobberBetween(phase, cmp_idx, u.inst_idx, cmp_i, 2, skip,
                                           skip_n, &shader.relative_operands);
        }
        if (clobbered) continue;
        info.fused_def_skip[sink_idx] = 1;
        info.inst_has_fused_use[u.inst_idx] = 1;
        info.fused_use_to_def[FuseKey(u.inst_idx, u.op_idx, u.lane)] = sink_idx;
      }
    }
  }

  std::vector<uint64_t> collapse_arg_keys;
  if (!info.collapsed_ops.empty()) {
    collapse_arg_keys.reserve(info.collapsed_ops.size() * 3);
    for (const auto& kv : info.collapsed_ops) {
      for (uint8_t a = 0; a < kv.second.arg_count; ++a) {
        const auto& ref = kv.second.args[a];
        collapse_arg_keys.push_back(
            (static_cast<uint64_t>(ref.inst_idx) << 8) | ref.op_idx);
      }
    }
    std::sort(collapse_arg_keys.begin(), collapse_arg_keys.end());
  }

  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (info.fused_def_skip[defs[d].inst_idx]) continue;
    const StorageBank bank = web_bank[uf.Find(d)];
    if (defs[d].reg < temp_count) {
      info.temp_bank_used[defs[d].reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }
  for (const auto& u : uses) {
    if (!u.is_rel_index && info.GetFusedDefInst(u.inst_idx, u.op_idx, u.lane) >= 0) continue;
    if (u.inst_idx < collapse_claimed.size() && collapse_claimed[u.inst_idx]) {
      const uint64_t arg_key =
          (static_cast<uint64_t>(u.inst_idx) << 8) | u.op_idx;
      if (!std::binary_search(collapse_arg_keys.begin(), collapse_arg_keys.end(),
                              arg_key)) {
        continue;
      }
    }
    StorageBank bank = StorageBank::FLOAT32;
    if (!u.reaching_defs.empty()) bank = web_bank[uf.Find(u.reaching_defs[0])];
    if (u.reg < temp_count) {
      info.temp_bank_used[u.reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }

  if (mode == Mode::READABLE && !info.has_subroutines) {
    std::vector<StorageBank> final_def_banks(defs.size(), StorageBank::FLOAT32);
    for (uint32_t d = 0; d < defs.size(); ++d) {
      final_def_banks[d] = web_bank[uf.Find(d)];
    }
    ComputeDefiniteInit(shader, phase, cfg, sigs, defs, uses, final_def_banks,
                        collapse_claimed, collapse_arg_keys, temp_count, info);
  } else {
    info.temp_bank_needs_init = info.temp_bank_used;
    info.output_needs_init = true;
  }

  return info;
}

}  // namespace

StorageBank PhaseTypeInfo::GetDefBank(uint32_t inst_idx, uint32_t dst_slot,
                                      uint8_t lane) const {
  const size_t idx = DefSlotIdx(inst_idx, dst_slot, lane);
  return idx < def_bank.size() ? def_bank[idx] : StorageBank::FLOAT32;
}

StorageBank PhaseTypeInfo::GetUseBank(uint32_t inst_idx, uint32_t op_idx,
                                      uint8_t lane) const {
  const size_t idx = UseSlotIdx(inst_idx, op_idx, lane);
  return idx < use_bank.size() ? use_bank[idx] : StorageBank::FLOAT32;
}

StorageBank PhaseTypeInfo::GetRelUseBank(uint32_t inst_idx, uint32_t op_idx,
                                         uint32_t dim, uint8_t lane) const {
  auto it = rel_use_bank.find(RelUseKey(inst_idx, op_idx, dim, lane));
  return it != rel_use_bank.end() ? it->second : StorageBank::FLOAT32;
}

bool PhaseTypeInfo::IsDefSkipped(uint32_t inst_idx) const {
  return inst_idx < fused_def_skip.size() && fused_def_skip[inst_idx] != 0;
}

bool PhaseTypeInfo::IsDefFloatAluOnly(uint32_t inst_idx, uint32_t dst_slot,
                                      uint8_t lane) const {
  const size_t idx = DefSlotIdx(inst_idx, dst_slot, lane);
  return idx < def_float_alu_only.size() && def_float_alu_only[idx] != 0;
}

bool PhaseTypeInfo::MadNeedsPrecise(uint32_t inst_idx) const {
  return inst_idx < mad_needs_precise.size() && mad_needs_precise[inst_idx] != 0;
}

int32_t PhaseTypeInfo::GetFusedDefInst(uint32_t inst_idx, uint32_t op_idx,
                                       uint8_t lane) const {
  if (inst_idx >= inst_has_fused_use.size() || inst_has_fused_use[inst_idx] == 0) {
    return -1;
  }
  auto it = fused_use_to_def.find(FuseKey(inst_idx, op_idx, lane));
  return it != fused_use_to_def.end() ? static_cast<int32_t>(it->second) : -1;
}

bool PhaseTypeInfo::IsTempBankUsed(uint32_t reg, StorageBank bank) const {
  if (reg >= temp_bank_used.size()) return false;
  return (temp_bank_used[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

bool PhaseTypeInfo::IsTempBankNeedsInit(uint32_t reg, StorageBank bank) const {
  if (reg >= temp_bank_needs_init.size()) return true;
  return (temp_bank_needs_init[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

bool PhaseTypeInfo::IsTempBankPrecise(uint32_t reg, StorageBank bank) const {
  if (reg >= temp_bank_precise.size()) return false;
  return (temp_bank_precise[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

ShaderTypeAnalysis AnalyzeTypes(const dxbc::DecodedShader& shader,
                                const ShaderLayout& layout,
                                const SignatureLayout& sigs, Mode mode) {
  ShaderTypeAnalysis result;
  result.phases.reserve(shader.phases.size());
  for (const auto& phase : shader.phases) {
    result.phases.push_back(
        AnalyzePhase(shader, phase, layout, sigs, shader.temp_count, mode));
  }
  return result;
}

}  // namespace dxbc2hlsl::analysis
