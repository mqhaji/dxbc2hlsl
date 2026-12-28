// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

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
    case dxbc::OperandType::Input: {
      const uint8_t lane =
          op.numComponents == 1 ? 0 : (op.selMode == dxbc::OperandSelectionMode::Select1 ? op.swizzle[0] : op.SourceLane(0));
      if (const auto* f = sigs.FindInput(op.Reg(), lane)) return f->type;
      return ValueType::Float32;
    }
    case dxbc::OperandType::Output: {
      const uint8_t lane =
          op.numComponents == 1 ? 0 : (op.selMode == dxbc::OperandSelectionMode::Mask ? (op.writeMask & 1 ? 0 : op.writeMask & 2 ? 1
                                                                                                            : op.writeMask & 4   ? 2
                                                                                                                                 : 3)
                                                                                      : op.SourceLane(0));
      if (const auto* f = sigs.FindOutput(op.Reg(), lane)) return f->type;
      return ValueType::Float32;
    }
    case dxbc::OperandType::InputThreadId:
    case dxbc::OperandType::InputThreadGroupId:
    case dxbc::OperandType::InputThreadIdInGroup:
    case dxbc::OperandType::InputThreadIdInGroupFlattened:
    case dxbc::OperandType::InputCoverageMask:
    case dxbc::OperandType::InputPrimitiveId:
    case dxbc::OperandType::InputGsInstanceId:
    case dxbc::OperandType::OutputControlPointId:
    case dxbc::OperandType::InputForkInstanceId:
    case dxbc::OperandType::InputJoinInstanceId:
    case dxbc::OperandType::InnerCoverage:
    case dxbc::OperandType::ThisPointer:
    case dxbc::OperandType::OutputCoverageMask:
    case dxbc::OperandType::OutputStencilRef:
      return ValueType::Uint32;
    case dxbc::OperandType::IndexableTemp:
      if (const auto* x = layout.FindIndexableTemp(op.Reg())) {
        return x->storageType;
      }
      return ValueType::Float32;
    case dxbc::OperandType::ImmediateConstantBuffer:
      return layout.icbStorageType;
    case dxbc::OperandType::OutputDepth:
    case dxbc::OperandType::OutputDepthGreaterEqual:
    case dxbc::OperandType::OutputDepthLessEqual:
      return ValueType::Float32;
    default:
      return ValueType::Unknown;
  }
}

PhaseTypeInfo AnalyzePhase(const dxbc::DecodedShader& shader,
                           const dxbc::Phase& phase,
                           const ShaderLayout& layout,
                           const SignatureLayout& sigs,
                           uint32_t max_temps, Mode mode) {
  PhaseTypeInfo info;
  const uint32_t n = static_cast<uint32_t>(phase.insts.size());
  const uint32_t temp_count = std::max(phase.tempCount, max_temps);
  info.instCount = n;
  info.tempBankUsed.assign(temp_count, 0);
  info.tempBankPrecise.assign(temp_count, 0);
  info.defBank.assign(static_cast<size_t>(n) * 8u, StorageBank::Float32);
  info.useBank.assign(static_cast<size_t>(n) * 32u, StorageBank::Float32);
  info.fusedDefSkip.assign(n, 0);
  info.instHasFusedUse.assign(n, 0);
  info.madNeedsPrecise.assign(n, 0);

  if (n == 0 || temp_count == 0) return info;

  for (const auto& decl : phase.decls) {
    if (decl.opcode == dxbc::Opcode::DclInterface || decl.opcode == dxbc::Opcode::DclFunctionBody) {
      info.hasSubroutines = true;
      break;
    }
  }
  if (!info.hasSubroutines) {
    for (const auto& inst : phase.insts) {
      if (inst.opcode == dxbc::Opcode::Label || inst.opcode == dxbc::Opcode::InterfaceCall) {
        info.hasSubroutines = true;
        break;
      }
    }
  }

  const Cfg cfg = BuildCfg(phase.insts);
  const uint32_t num_blocks = static_cast<uint32_t>(cfg.blocks.size());
  const uint32_t num_lanes = temp_count * 4u;

  constexpr uint32_t k_invalid_id = std::numeric_limits<uint32_t>::max();
  std::vector<TypeDefRec> defs;
  defs.reserve(static_cast<size_t>(n) * 2u);
  std::vector<std::vector<uint32_t>> lane_defs(num_lanes);
  std::vector<uint32_t> def_id_table(static_cast<size_t>(n) * 8u, k_invalid_id);

  // Step 1: Collect all temp defs in ascending instIdx order.
  for (uint32_t i = 0; i < n; ++i) {
    const auto& inst = phase.insts[i];
    const uint32_t num_dst = NumDestOperands(inst);
    const auto hints = ClassifyOpcode(inst.opcode);
    const uint32_t blk = cfg.instToBlock[i];
    for (uint32_t d = 0; d < num_dst; ++d) {
      const auto& dst = inst.operands[d];
      const uint8_t mask = MaskForOperandWrite(dst);
      for (uint8_t c = 0; c < 4; ++c) {
        if ((mask & (1u << c)) == 0) continue;
        TypeDefRec dr;
        dr.instIdx = i;
        dr.blockIdx = blk;
        dr.dstSlot = static_cast<uint8_t>(d);
        dr.reg = dst.Reg();
        dr.lane = c;
        dr.flags = hints.defFlags;
        if (d == 0 && dst.minPrecision != dxbc::MinPrecision::Default) {
          dr.flags = MinPrecToFlag(dst.minPrecision);
        }
        dr.isPrecise = (inst.preciseMask & (1u << c)) != 0;
        dr.isCmp = hints.isCmp;

        if (d == 1 && IsTiledStatusOpcode(inst.opcode)) {
          dr.flags = kU;
          dr.hasRawBits = true;
          dr.isCmp = false;
        } else if (inst.opcode == dxbc::Opcode::Mov && inst.numOperands >= 2) {
          const auto& src = inst.operands[1];
          if (src.type == dxbc::OperandType::Immediate32) {
            const uint32_t bits = src.imm32[src.SourceLane(c)];
            if (IsSubnormalOrRawIntBits(bits)) {
              dr.flags |= kU;
              dr.hasRawBits = true;
            } else if (bits != 0u) {
              dr.flags |= kF;
            }
          } else {
            const auto st = ExpectedInputOrOutputType(src, layout, sigs);
            if (st == ValueType::Uint32 || st == ValueType::Min16Uint) {
              dr.flags |= kU;
              dr.hasRawBits = true;
            } else if (st == ValueType::Sint32 || st == ValueType::Min16Int) {
              dr.flags |= kS;
              dr.hasRawBits = true;
            } else if (st == ValueType::Float32 || st == ValueType::Min16Float) {
              dr.flags |= kF;
            }
          }
        } else if (inst.opcode == dxbc::Opcode::MovC && inst.numOperands >= 4) {
          for (uint32_t si = 2; si <= 3; ++si) {
            const auto& src = inst.operands[si];
            if (src.type == dxbc::OperandType::Immediate32) {
              const uint32_t bits = src.imm32[src.SourceLane(c)];
              if (IsSubnormalOrRawIntBits(bits)) {
                dr.flags |= kU;
                dr.hasRawBits = true;
              } else if (bits != 0u) {
                dr.flags |= kF;
              }
            }
          }
        } else if (inst.opcode == dxbc::Opcode::ResInfo) {
          if (inst.resInfoReturn == dxbc::ResInfoReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::SampleInfo) {
          if ((inst.rawToken & 0x800u) != 0) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::Ld || inst.opcode == dxbc::Opcode::LdMs || inst.opcode == dxbc::Opcode::LdS || inst.opcode == dxbc::Opcode::LdMsS) {
          dxbc::ReturnType rt = dxbc::ReturnType::Float;
          for (uint32_t oi = 1; oi < inst.numOperands; ++oi) {
            if (inst.operands[oi].type == dxbc::OperandType::Resource) {
              if (const auto* srv = layout.FindSrv(inst.operands[oi].Reg())) {
                rt = srv->returnType;
              }
              break;
            }
          }
          if (rt == dxbc::ReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else if (rt == dxbc::ReturnType::Sint) {
            dr.flags = kS;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::LdUavTyped || inst.opcode == dxbc::Opcode::LdUavTypedS) {
          dxbc::ReturnType rt = dxbc::ReturnType::Float;
          for (uint32_t oi = 1; oi < inst.numOperands; ++oi) {
            if (inst.operands[oi].type == dxbc::OperandType::UnorderedAccessView) {
              if (const auto* uav = layout.FindUav(inst.operands[oi].Reg())) {
                rt = uav->returnType;
              }
              break;
            }
          }
          if (rt == dxbc::ReturnType::Uint) {
            dr.flags = kU;
            dr.hasRawBits = true;
          } else if (rt == dxbc::ReturnType::Sint) {
            dr.flags = kS;
            dr.hasRawBits = true;
          } else {
            dr.flags = kF;
          }
        } else if (inst.opcode == dxbc::Opcode::LdStructured || inst.opcode == dxbc::Opcode::LdStructuredS) {
          bool is_int_elem = true;
          if (inst.numOperands >= 4 && inst.operands[3].type == dxbc::OperandType::Resource) {
            if (const auto* srv = layout.FindSrv(inst.operands[3].Reg())) {
              if (srv->rdefStruct && !srv->rdefStruct->vars.empty()) {
                CBufferMemberRef ref;
                const uint32_t off = inst.operands[2].type == dxbc::OperandType::Immediate32
                                         ? inst.operands[2].imm32[0] + c * 4u
                                         : 0u;
                if (ResolveCBufferMemberAtByteOffset(*srv->rdefStruct, off, ref)) {
                  is_int_elem = (ref.baseType == ValueType::Uint32 || ref.baseType == ValueType::Sint32);
                }
              }
            }
          }
          dr.flags = is_int_elem ? kU : kF;
          dr.hasRawBits = is_int_elem;
        } else if (inst.opcode == dxbc::Opcode::LdRaw || inst.opcode == dxbc::Opcode::LdRawS || inst.opcode == dxbc::Opcode::F32toF16 || inst.opcode == dxbc::Opcode::DAdd || inst.opcode == dxbc::Opcode::DMul || inst.opcode == dxbc::Opcode::DMin || inst.opcode == dxbc::Opcode::DMax || inst.opcode == dxbc::Opcode::DDiv || inst.opcode == dxbc::Opcode::DRcp || inst.opcode == dxbc::Opcode::DFma || inst.opcode == dxbc::Opcode::DMov || inst.opcode == dxbc::Opcode::DMovC || inst.opcode == dxbc::Opcode::FtoD || inst.opcode == dxbc::Opcode::ItoD || inst.opcode == dxbc::Opcode::UtoD || hints.defFlags == kU || hints.defFlags == kS) {
          dr.hasRawBits = true;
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
          hints.isBoolCondOp || inst.opcode == dxbc::Opcode::Switch;
      const bool is_multi_lane_op = IsMultiLaneReadOpcode(inst.opcode);

      auto record_temp_use = [&](uint32_t op_idx, const dxbc::Operand& op,
                                 uint8_t read_mask, uint8_t use_flags,
                                 bool bool_only, bool raw_bits,
                                 bool is_rel = false, uint32_t rel_dim = 0) {
        if (op.type != dxbc::OperandType::Temp) return;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((read_mask & (1u << c)) == 0) continue;
          if (op.Reg() >= temp_count) continue;
          const uint32_t l = op.Reg() * 4u + c;
          if (l >= num_lanes) continue;
          TypeUseRec ur;
          ur.instIdx = i;
          ur.blockIdx = b;
          ur.opIdx = static_cast<uint8_t>(op_idx);
          ur.reg = op.Reg();
          ur.lane = c;
          ur.flags = use_flags;
          ur.boolOnlyUse = bool_only;
          ur.wantsRawBits = raw_bits;
          ur.isRelIndex = is_rel;
          ur.relDim = static_cast<uint8_t>(rel_dim);

          const uint32_t use_idx = static_cast<uint32_t>(uses.size());
          if (cur_def[l] != k_invalid_id) {
            ur.reachingDefs.push_back(cur_def[l]);
            defs[cur_def[l]].useCount++;
          } else if (lane_defs[l].size() == 1 || (info.hasSubroutines && !lane_defs[l].empty())) {
            ur.reachingDefs.push_back(lane_defs[l][0]);
            defs[lane_defs[l][0]].useCount++;
          } else if (lane_defs[l].size() > 1) {
            upward_uses[l].push_back(use_idx);
          }
          uses.push_back(std::move(ur));
        }
      };

      for (uint32_t op_idx = num_dst; op_idx < inst.numOperands; ++op_idx) {
        const auto& src = inst.operands[op_idx];
        uint8_t read_mask = ReadLaneMaskForOperand(
            src, is_multi_lane_op ? 0xFu : (dst_mask == 0 ? 0xFu : dst_mask),
            scalar_op || (hints.isMovC && op_idx == 1 && dst_mask != 0xFu && src.selMode == dxbc::OperandSelectionMode::Select1));
        if (inst.opcode == dxbc::Opcode::StoreRaw || inst.opcode == dxbc::Opcode::StoreStructured || inst.opcode == dxbc::Opcode::StoreUavTyped) {
          read_mask = ReadLaneMaskForOperand(src, 0xFu, false);
        }
        uint8_t u_flags = hints.useFlags;
        bool bool_only = hints.isBoolCondOp;
        bool raw_bits = (hints.useFlags == kU || hints.useFlags == kS);

        if (hints.isMovC && op_idx == 1) {
          u_flags = kB;
          bool_only = true;
          raw_bits = false;
        } else if (inst.opcode == dxbc::Opcode::Mov && num_dst > 0) {
          const auto dt = ExpectedInputOrOutputType(inst.operands[0], layout, sigs);
          if (dt == ValueType::Uint32 || dt == ValueType::Min16Uint) {
            u_flags = kU;
            raw_bits = true;
          } else if (dt == ValueType::Sint32 || dt == ValueType::Min16Int) {
            u_flags = kS;
            raw_bits = true;
          } else if (dt == ValueType::Float32 || dt == ValueType::Min16Float) {
            u_flags = kF;
          }
        }
        if (src.minPrecision != dxbc::MinPrecision::Default) {
          u_flags = MinPrecToFlag(src.minPrecision);
          raw_bits = false;
        }
        if (inst.opcode == dxbc::Opcode::StoreRaw || inst.opcode == dxbc::Opcode::StoreStructured || inst.opcode == dxbc::Opcode::Switch) {
          u_flags = kU;
          raw_bits = true;
        }
        record_temp_use(op_idx, src, read_mask, u_flags, bool_only, raw_bits);

        for (uint32_t d = 0; d < src.indexDims && d < 3; ++d) {
          const int32_t ridx = src.indices[d].relOperandIdx;
          if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
            const auto& rel_op = shader.relativeOperands[ridx];
            if (rel_op.type == dxbc::OperandType::Temp) {
              const uint8_t rm = ReadLaneMaskForOperand(rel_op, 1u, true);
              record_temp_use(op_idx, rel_op, rm, kU, false, true, true, d);
            }
          }
        }
      }
      for (uint32_t di = 0; di < num_dst; ++di) {
        const auto& dst = inst.operands[di];
        for (uint32_t d = 0; d < dst.indexDims && d < 3; ++d) {
          const int32_t ridx = dst.indices[d].relOperandIdx;
          if (ridx >= 0 && static_cast<size_t>(ridx) < shader.relativeOperands.size()) {
            const auto& rel_op = shader.relativeOperands[ridx];
            if (rel_op.type == dxbc::OperandType::Temp) {
              const uint8_t rm = ReadLaneMaskForOperand(rel_op, 1u, true);
              record_temp_use(di, rel_op, rm, kU, false, true, true, d);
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
  if (info.hasSubroutines) {
    for (uint32_t l = 0; l < num_lanes; ++l) {
      for (size_t k = 1; k < lane_defs[l].size(); ++k) {
        uf.Union(lane_defs[l][0], lane_defs[l][k]);
      }
    }
  } else {
    for (const auto& u : uses) {
      for (size_t k = 1; k < u.reachingDefs.size(); ++k) {
        uf.Union(u.reachingDefs[0], u.reachingDefs[k]);
      }
    }
  }

  struct WebInfo {
    uint8_t def_flags = 0;
    uint8_t use_flags = 0;
    bool has_raw_bits = false;
    bool any_non_bool_use = false;
    bool all_defs_cmp = true;
    bool has_any_def = false;
    bool has_any_use = false;
    bool is_precise = false;
  };
  std::vector<WebInfo> webs(defs.size());
  for (uint32_t d = 0; d < defs.size(); ++d) {
    auto& w = webs[uf.Find(d)];
    w.has_any_def = true;
    w.def_flags |= defs[d].flags;
    w.has_raw_bits |= defs[d].hasRawBits;
    w.is_precise |= defs[d].isPrecise;
    if (!defs[d].isCmp) w.all_defs_cmp = false;
  }
  for (const auto& u : uses) {
    if (u.reachingDefs.empty()) continue;
    auto& w = webs[uf.Find(u.reachingDefs[0])];
    w.has_any_use = true;
    w.use_flags |= u.flags;
    if (!u.boolOnlyUse) w.any_non_bool_use = true;
    if (u.wantsRawBits) w.has_raw_bits = true;
  }

  bool prop_changed = true;
  int prop_iter = 0;
  while (prop_changed && prop_iter < 16) {
    prop_changed = false;
    ++prop_iter;
    for (const auto& u : uses) {
      if (u.reachingDefs.empty()) continue;
      const auto& inst = phase.insts[u.instIdx];
      const auto hints = ClassifyOpcode(inst.opcode);
      if (!hints.isCopy) continue;
      if (hints.isMovC && u.opIdx == 1) continue;
      const auto& src_w = webs[uf.Find(u.reachingDefs[0])];
      if (!src_w.has_raw_bits && !(src_w.def_flags & (kU | kS))) continue;

      const uint32_t num_dst = NumDestOperands(inst);
      for (uint32_t d = 0; d < num_dst; ++d) {
        const auto& dst = inst.operands[d];
        const uint8_t mask = MaskForOperandWrite(dst);
        for (uint8_t c = 0; c < 4; ++c) {
          if ((mask & (1u << c)) == 0) continue;
          const uint32_t did = def_id_table[DefSlotIdx(u.instIdx, d, c)];
          if (did == k_invalid_id) continue;
          auto& dw = webs[uf.Find(did)];
          if (!dw.has_raw_bits) {
            dw.has_raw_bits = true;
            dw.def_flags |= (src_w.def_flags & (kU | kS)) ? (src_w.def_flags & (kU | kS)) : kU;
            prop_changed = true;
          }
        }
      }
    }
  }

  std::vector<StorageBank> web_bank(defs.size(), StorageBank::Float32);
  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (uf.Find(d) != d) continue;
    const auto& w = webs[d];
    const uint8_t all_flags = w.def_flags | w.use_flags;

    if (w.all_defs_cmp && w.has_any_def && w.has_any_use && !w.any_non_bool_use && !w.has_raw_bits) {
      web_bank[d] = StorageBank::Bool;
    } else if (w.all_defs_cmp && w.has_any_def && w.any_non_bool_use) {
      web_bank[d] = StorageBank::Uint32;
    } else if (!w.has_raw_bits && w.def_flags == kMF && (w.use_flags == 0 || w.use_flags == kMF)) {
      web_bank[d] = StorageBank::Min16Float;
    } else if (!w.has_raw_bits && w.def_flags == kMI && (w.use_flags == 0 || w.use_flags == kMI)) {
      web_bank[d] = StorageBank::Min16Int;
    } else if (!w.has_raw_bits && w.def_flags == kMU && (w.use_flags == 0 || w.use_flags == kMU)) {
      web_bank[d] = StorageBank::Min16Uint;
    } else if (w.has_raw_bits || (all_flags & kU) != 0) {
      if ((all_flags & kS) != 0 && (all_flags & kU) == 0 && (all_flags & kF) == 0 && !w.has_any_use) {
        web_bank[d] = StorageBank::Sint32;
      } else if ((w.def_flags & kS) != 0 && (w.def_flags & (kU | kF)) == 0 && (w.use_flags & (kU | kF)) == 0) {
        web_bank[d] = StorageBank::Sint32;
      } else {
        web_bank[d] = StorageBank::Uint32;
      }
    } else if ((all_flags & kS) != 0 && (all_flags & kF) == 0) {
      web_bank[d] = StorageBank::Sint32;
    } else {
      web_bank[d] = StorageBank::Float32;
    }
  }

  for (uint32_t d = 0; d < defs.size(); ++d) {
    const StorageBank bank = web_bank[uf.Find(d)];
    info.defBank[DefSlotIdx(defs[d].instIdx, defs[d].dstSlot, defs[d].lane)] = bank;
    if (defs[d].reg < temp_count && defs[d].isPrecise) {
      info.tempBankPrecise[defs[d].reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }
  for (const auto& u : uses) {
    StorageBank bank = StorageBank::Float32;
    if (!u.reachingDefs.empty()) {
      bank = web_bank[uf.Find(u.reachingDefs[0])];
    }
    if (u.isRelIndex) {
      info.relUseBank[RelUseKey(u.instIdx, u.opIdx, u.relDim, u.lane)] = bank;
    } else {
      info.useBank[UseSlotIdx(u.instIdx, u.opIdx, u.lane)] = bank;
    }
  }

  std::vector<uint8_t> collapse_claimed;
  if (!info.hasSubroutines) {
    std::vector<StorageBank> def_banks(defs.size(), StorageBank::Float32);
    for (uint32_t d = 0; d < defs.size(); ++d) {
      def_banks[d] = web_bank[uf.Find(d)];
    }
    RunCollapsePass(shader, phase, cfg, def_id_table, defs, uses, def_banks, mode,
                    info, collapse_claimed);

    // Promote Uint32 webs whose every non-skipped def is a Float32 collapse
    // sink (e.g. SelectZero / Step) and whose every live use is pure float.
    if (!info.collapsedOps.empty()) {
      std::vector<uint8_t> web_has_def(defs.size(), 0);
      std::vector<uint8_t> web_all_float_collapse(defs.size(), 1);
      std::vector<uint8_t> web_all_float_use(defs.size(), 1);
      for (uint32_t d = 0; d < defs.size(); ++d) {
        if (info.fusedDefSkip[defs[d].instIdx]) continue;
        const uint32_t root = uf.Find(d);
        if (web_bank[root] != StorageBank::Uint32) continue;
        web_has_def[root] = 1;
        const auto cit = info.collapsedOps.find(defs[d].instIdx);
        if (cit == info.collapsedOps.end() || cit->second.valueType != static_cast<uint8_t>(ValueType::Float32)) {
          web_all_float_collapse[root] = 0;
        }
      }
      for (const auto& u : uses) {
        if (u.reachingDefs.empty()) continue;
        if (info.fusedDefSkip[u.instIdx] && u.instIdx < collapse_claimed.size() && collapse_claimed[u.instIdx]) {
          continue;
        }
        const uint32_t root = uf.Find(u.reachingDefs[0]);
        if (!web_has_def[root]) continue;
        if (u.isRelIndex || u.wantsRawBits || u.flags != kF) {
          web_all_float_use[root] = 0;
        }
      }
      bool promoted_any = false;
      for (uint32_t r = 0; r < defs.size(); ++r) {
        if (web_has_def[r] && web_all_float_collapse[r] && web_all_float_use[r]) {
          web_bank[r] = StorageBank::Float32;
          promoted_any = true;
        }
      }
      if (promoted_any) {
        for (uint32_t d = 0; d < defs.size(); ++d) {
          const StorageBank bank = web_bank[uf.Find(d)];
          info.defBank[DefSlotIdx(defs[d].instIdx, defs[d].dstSlot,
                                  defs[d].lane)] = bank;
        }
        for (const auto& u : uses) {
          if (u.isRelIndex || u.reachingDefs.empty()) continue;
          const StorageBank bank = web_bank[uf.Find(u.reachingDefs[0])];
          info.useBank[UseSlotIdx(u.instIdx, u.opIdx, u.lane)] = bank;
        }
      }
    }

    std::vector<FusionDefInfo> f_defs;
    f_defs.reserve(defs.size());
    for (uint32_t d = 0; d < defs.size(); ++d) {
      f_defs.push_back({defs[d].instIdx, defs[d].blockIdx, defs[d].useCount,
                        defs[d].lane, defs[d].isCmp, web_bank[uf.Find(d)]});
    }
    std::vector<FusionUseInfo> f_uses;
    f_uses.reserve(uses.size());
    for (const auto& u : uses) {
      if (collapse_claimed[u.instIdx]) continue;
      f_uses.push_back({u.instIdx, u.blockIdx, u.reg,
                        u.reachingDefs.empty() ? 0u : u.reachingDefs[0],
                        static_cast<uint32_t>(u.reachingDefs.size()), u.opIdx,
                        u.lane, u.boolOnlyUse, u.isRelIndex});
    }
    // Suppress fusion of any def claimed by a collapse.
    for (auto& fd : f_defs) {
      if (collapse_claimed[fd.instIdx]) fd.useCount = 0;
    }
    RunFusionPass(shader, phase, f_defs, f_uses, mode, info);
  }

  std::vector<uint64_t> collapse_arg_keys;
  if (!info.collapsedOps.empty()) {
    collapse_arg_keys.reserve(info.collapsedOps.size() * 3);
    for (const auto& kv : info.collapsedOps) {
      for (uint8_t a = 0; a < kv.second.argCount; ++a) {
        const auto& ref = kv.second.args[a];
        collapse_arg_keys.push_back(
            (static_cast<uint64_t>(ref.instIdx) << 8) | ref.opIdx);
      }
    }
    std::sort(collapse_arg_keys.begin(), collapse_arg_keys.end());
  }

  for (uint32_t d = 0; d < defs.size(); ++d) {
    if (info.fusedDefSkip[defs[d].instIdx]) continue;
    const StorageBank bank = web_bank[uf.Find(d)];
    if (defs[d].reg < temp_count) {
      info.tempBankUsed[defs[d].reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }
  for (const auto& u : uses) {
    if (!u.isRelIndex && info.GetFusedDefInst(u.instIdx, u.opIdx, u.lane) >= 0) continue;
    if (info.fusedDefSkip[u.instIdx] && u.instIdx < collapse_claimed.size() && collapse_claimed[u.instIdx]) {
      const uint64_t arg_key =
          (static_cast<uint64_t>(u.instIdx) << 8) | u.opIdx;
      if (!std::binary_search(collapse_arg_keys.begin(), collapse_arg_keys.end(),
                              arg_key)) {
        continue;
      }
    }
    StorageBank bank = StorageBank::Float32;
    if (!u.reachingDefs.empty()) bank = web_bank[uf.Find(u.reachingDefs[0])];
    if (u.reg < temp_count) {
      info.tempBankUsed[u.reg] |= static_cast<uint8_t>(1u << static_cast<uint8_t>(bank));
    }
  }

  return info;
}

}  // namespace

StorageBank PhaseTypeInfo::GetDefBank(uint32_t inst_idx, uint32_t dst_slot,
                                      uint8_t lane) const {
  const size_t idx = DefSlotIdx(inst_idx, dst_slot, lane);
  return idx < defBank.size() ? defBank[idx] : StorageBank::Float32;
}

StorageBank PhaseTypeInfo::GetUseBank(uint32_t inst_idx, uint32_t op_idx,
                                      uint8_t lane) const {
  const size_t idx = UseSlotIdx(inst_idx, op_idx, lane);
  return idx < useBank.size() ? useBank[idx] : StorageBank::Float32;
}

StorageBank PhaseTypeInfo::GetRelUseBank(uint32_t inst_idx, uint32_t op_idx,
                                         uint32_t dim, uint8_t lane) const {
  auto it = relUseBank.find(RelUseKey(inst_idx, op_idx, dim, lane));
  return it != relUseBank.end() ? it->second : StorageBank::Float32;
}

bool PhaseTypeInfo::IsDefSkipped(uint32_t inst_idx) const {
  return inst_idx < fusedDefSkip.size() && fusedDefSkip[inst_idx] != 0;
}

bool PhaseTypeInfo::MadNeedsPrecise(uint32_t inst_idx) const {
  return inst_idx < madNeedsPrecise.size() && madNeedsPrecise[inst_idx] != 0;
}

int32_t PhaseTypeInfo::GetFusedDefInst(uint32_t inst_idx, uint32_t op_idx,
                                       uint8_t lane) const {
  if (inst_idx >= instHasFusedUse.size() || instHasFusedUse[inst_idx] == 0) {
    return -1;
  }
  auto it = fusedUseToDef.find(FuseKey(inst_idx, op_idx, lane));
  return it != fusedUseToDef.end() ? static_cast<int32_t>(it->second) : -1;
}

bool PhaseTypeInfo::IsTempBankUsed(uint32_t reg, StorageBank bank) const {
  if (reg >= tempBankUsed.size()) return false;
  return (tempBankUsed[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

bool PhaseTypeInfo::IsTempBankPrecise(uint32_t reg, StorageBank bank) const {
  if (reg >= tempBankPrecise.size()) return false;
  return (tempBankPrecise[reg] & (1u << static_cast<uint8_t>(bank))) != 0;
}

ShaderTypeAnalysis AnalyzeTypes(const dxbc::DecodedShader& shader,
                                const ShaderLayout& layout,
                                const SignatureLayout& sigs, Mode mode) {
  ShaderTypeAnalysis result;
  result.phases.reserve(shader.phases.size());
  for (const auto& phase : shader.phases) {
    result.phases.push_back(
        AnalyzePhase(shader, phase, layout, sigs, shader.tempCount, mode));
  }
  return result;
}

}  // namespace dxbc2hlsl::analysis
