// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "emit/writer.h"

#include <cctype>
#include <charconv>
#include <cstring>
#include <string_view>

namespace dxbc2hlsl::emit {

std::string TempLaneExpr(uint32_t reg, StorageBank bank, uint8_t lane) {
  char buf[32];
  buf[0] = 'r';
  auto [ptr, ec] = std::to_chars(buf + 1, buf + sizeof(buf) - 8, reg);
  if (ec != std::errc{}) return "r0.x";
  const char* suffix = "";
  size_t slen = 0;
  switch (bank) {
    case StorageBank::UINT32:
      suffix = "_u";
      slen = 2;
      break;
    case StorageBank::SINT32:
      suffix = "_i";
      slen = 2;
      break;
    case StorageBank::BOOL:
      suffix = "_b";
      slen = 2;
      break;
    case StorageBank::MIN16_FLOAT:
      suffix = "_f16";
      slen = 4;
      break;
    case StorageBank::MIN16_INT:
      suffix = "_i16";
      slen = 4;
      break;
    case StorageBank::MIN16_UINT:
      suffix = "_u16";
      slen = 4;
      break;
    case StorageBank::FLOAT32:
    default:                   break;
  }
  if (slen > 0) {
    std::memcpy(ptr, suffix, slen);
    ptr += slen;
  }
  *ptr++ = '.';
  *ptr++ = LaneChar(lane);
  return std::string(buf, static_cast<size_t>(ptr - buf));
}

std::string IdentitySwizzle(uint8_t lane_count) {
  static constexpr const char* IDS[5] = {"", "x", "xy", "xyz", "xyzw"};
  return lane_count <= 4 ? IDS[lane_count] : "xyzw";
}

std::string ReadSigFieldLane(const analysis::SigField& f, uint8_t lane,
                             bool is_output) {
  std::string base = is_output ? ("o." + f.field_name) : f.field_name;
  if (f.is_array1) base += "[0]";
  if (f.is_scalar_sys_val || f.lane_count == 1) return base;
  const uint8_t local = static_cast<uint8_t>((lane - f.first_lane) & 3u);
  base.push_back('.');
  base.push_back(LaneChar(local));
  return base;
}

namespace {

std::string ReadSysValExpr(dxbc::OperandType type) {
  switch (type) {
    case dxbc::OperandType::INPUT_THREAD_ID:
      return "vThreadID";
    case dxbc::OperandType::INPUT_THREAD_GROUP_ID:
      return "vThreadGroupID";
    case dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP:
      return "vThreadIDInGroup";
    case dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED:
      return "vThreadIDInGroupFlattened";
    case dxbc::OperandType::INPUT_COVERAGE_MASK:
      return "vCoverage";
    case dxbc::OperandType::INPUT_PRIMITIVE_ID:
      return "vPrim";
    case dxbc::OperandType::INPUT_GS_INSTANCE_ID:
      return "vGSInstanceID";
    case dxbc::OperandType::OUTPUT_CONTROL_POINT_ID:
      return "vOutputControlPointID";
    case dxbc::OperandType::INPUT_FORK_INSTANCE_ID:
      return "vForkInstanceID";
    case dxbc::OperandType::INPUT_JOIN_INSTANCE_ID:
      return "vJoinInstanceID";
    case dxbc::OperandType::INNER_COVERAGE:
      return "vInnerCoverage";
    default:
      return "0u";
  }
}

bool IsScalarSysValOperand(dxbc::OperandType type) {
  switch (type) {
    case dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP_FLATTENED:
    case dxbc::OperandType::INPUT_COVERAGE_MASK:
    case dxbc::OperandType::INPUT_PRIMITIVE_ID:
    case dxbc::OperandType::INPUT_GS_INSTANCE_ID:
    case dxbc::OperandType::OUTPUT_CONTROL_POINT_ID:
    case dxbc::OperandType::INPUT_FORK_INSTANCE_ID:
    case dxbc::OperandType::INPUT_JOIN_INSTANCE_ID:
    case dxbc::OperandType::INNER_COVERAGE:
    case dxbc::OperandType::OUTPUT_DEPTH:
    case dxbc::OperandType::OUTPUT_DEPTH_GREATER_EQUAL:
    case dxbc::OperandType::OUTPUT_DEPTH_LESS_EQUAL:
    case dxbc::OperandType::OUTPUT_COVERAGE_MASK:
    case dxbc::OperandType::OUTPUT_STENCIL_REF:
      return true;
    default:
      return false;
  }
}

}  // namespace

std::string ReadCBufferRelOnlyIndex(const dxbc::Operand& op, uint32_t dim,
                                    uint32_t inst_idx, uint32_t op_idx,
                                    EmitContext& ctx) {
  const auto& idx = op.indices[dim];
  if (idx.rel_operand_idx < 0 || static_cast<size_t>(idx.rel_operand_idx) >= ctx.shader.relative_operands.size()) {
    return "0u";
  }
  const auto& rel = ctx.shader.relative_operands[idx.rel_operand_idx];
  if (rel.type == dxbc::OperandType::TEMP) {
    const uint8_t lane = rel.SourceLane(0);
    const StorageBank bank =
        ctx.PhaseTypes().GetRelUseBank(inst_idx, op_idx, dim, lane);
    TypedExpr te{TempLaneExpr(rel.Reg(), bank, lane), BankToValueType(bank), 1, true, false, {}};
    return Coerce(te, ValueType::UINT32, ctx).code;
  }
  return ReadOperandLane(rel, 0, ValueType::UINT32, inst_idx, op_idx, ctx).code;
}

std::string ReadCBufferIndex(const dxbc::Operand& op, uint32_t dim,
                             uint32_t inst_idx, uint32_t op_idx,
                             EmitContext& ctx) {
  const auto& idx = op.indices[dim];
  if (idx.rep == dxbc::IndexRep::IMM32 || idx.rep == dxbc::IndexRep::IMM64) {
    return std::to_string(idx.imm);
  }
  std::string rel_code = ReadCBufferRelOnlyIndex(op, dim, inst_idx, op_idx, ctx);
  if (idx.rep == dxbc::IndexRep::RELATIVE || idx.imm == 0) {
    return rel_code;
  }
  return rel_code + " + " + std::to_string(idx.imm) + "u";
}

std::string FormatResourceAccess(const std::string& base_name,
                                 const dxbc::Operand& op, uint32_t lower_bound,
                                 uint32_t upper_bound, uint32_t inst_idx,
                                 uint32_t op_idx, EmitContext& ctx) {
  if (!ctx.shader.IsSm51() || upper_bound == lower_bound || op.index_dims < 2) {
    return base_name;
  }
  const auto& idx = op.indices[1];
  std::string idx_code;
  if (idx.rep == dxbc::IndexRep::IMM32 || idx.rep == dxbc::IndexRep::IMM64) {
    const uint64_t adj = idx.imm >= lower_bound ? (idx.imm - lower_bound) : 0u;
    idx_code = std::to_string(adj) + "u";
  } else if (idx.rel_operand_idx < 0 || static_cast<size_t>(idx.rel_operand_idx) >= ctx.shader.relative_operands.size()) {
    idx_code = "0u";
  } else {
    const auto& rel = ctx.shader.relative_operands[idx.rel_operand_idx];
    std::string rel_code;
    if (rel.type == dxbc::OperandType::TEMP) {
      const uint8_t lane = rel.SourceLane(0);
      const StorageBank bank =
          ctx.PhaseTypes().GetRelUseBank(inst_idx, op_idx, 1, lane);
      TypedExpr te{TempLaneExpr(rel.Reg(), bank, lane), BankToValueType(bank), 1, true, false, {}};
      rel_code = Coerce(te, ValueType::UINT32, ctx).code;
    } else {
      rel_code =
          ReadOperandLane(rel, 0, ValueType::UINT32, inst_idx, op_idx, ctx).code;
    }
    if (idx.rep == dxbc::IndexRep::RELATIVE) {
      idx_code = lower_bound == 0
                     ? rel_code
                     : (rel_code + " - " + std::to_string(lower_bound) + "u");
    } else {
      const uint64_t adj = idx.imm >= lower_bound ? (idx.imm - lower_bound) : 0u;
      idx_code = adj == 0
                     ? rel_code
                     : (rel_code + " + " + std::to_string(adj) + "u");
    }
  }
  if (op.non_uniform) {
    idx_code = "NonUniformResourceIndex(" + idx_code + ")";
  }
  return base_name + "[" + idx_code + "]";
}

TypedExpr ReadOperandLane(const dxbc::Operand& op, uint8_t dst_lane,
                          ValueType expected, uint32_t inst_idx, uint32_t op_idx,
                          EmitContext& ctx) {
  const uint8_t src_lane = op.SourceLane(dst_lane);
  TypedExpr res;
  res.lanes = 1;
  res.is_atomic = true;

  switch (op.type) {
    case dxbc::OperandType::IMMEDIATE32: {
      res.is_immediate = true;
      res.imm_bits[0] = op.imm32[src_lane];
      res.type = (expected == ValueType::UNKNOWN)
                     ? (analysis::IsSubnormalOrRawIntBits(res.imm_bits[0])
                            ? ValueType::UINT32
                            : ValueType::FLOAT32)
                     : expected;
      res.code = FormatImmediateVec(res.imm_bits, 1, res.type, ctx);
      const bool is_min16_cast = res.code.starts_with("(min16");
      res.is_atomic = (!is_min16_cast && (res.code.empty() || res.code[0] != '-'));
      if (!res.is_atomic) res.prec = ExprPrec::UNARY;
      return res;
    }
    case dxbc::OperandType::TEMP: {
      const auto& pt = ctx.PhaseTypes();
      const int32_t fused_def = pt.GetFusedDefInst(inst_idx, op_idx, src_lane);
      if (fused_def >= 0) {
        res = FormatFusedExpr(static_cast<uint32_t>(fused_def), ctx, src_lane, expected);
        res = Coerce(res, expected, ctx);
        if (op.modifier != dxbc::OperandModifier::NONE) {
          res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
          res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
        }
        return res;
      }
      const StorageBank bank = pt.GetUseBank(inst_idx, op_idx, src_lane);
      res.type = BankToValueType(bank);
      res.code = TempLaneExpr(op.Reg(), bank, src_lane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::INPUT: {
      if (ctx.use_raw_reg_arrays && op.index_dims == 2) {
        const std::string i0 = ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx);
        const std::string i1 = ReadCBufferIndex(op, 1u, inst_idx, op_idx, ctx);
        const uint32_t reg_imm =
            op.indices[1].rep == dxbc::IndexRep::IMM32
                ? static_cast<uint32_t>(op.indices[1].imm)
                : 0u;
        res.type = reg_imm < ctx.input_reg_types.size() ? ctx.input_reg_types[reg_imm]
                                                        : ValueType::FLOAT32;
        res.code = "vicp[" + i0 + "][" + i1 + "]." + LaneChar(src_lane);
        res = Coerce(res, expected, ctx);
        if (op.modifier != dxbc::OperandModifier::NONE) {
          res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
          res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
        }
        return res;
      }
      if (const auto* f = ctx.sigs.FindInput(op.Reg(), src_lane)) {
        res.type = f->type;
        res.code = ReadSigFieldLane(*f, src_lane, false);
        if (f->sys_val == dxbc::SystemValue::IS_FRONT_FACE) {
          res.type = ValueType::BOOL;
          res.is_atomic = true;
          return Coerce(
              res, expected == ValueType::UNKNOWN ? ValueType::UINT32 : expected,
              ctx);
        }
      } else {
        res.type = ValueType::FLOAT32;
        res.code = "0.0";
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::INPUT_CONTROL_POINT: {
      const std::string i0 = ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx);
      const std::string i1 = ReadCBufferIndex(op, 1u, inst_idx, op_idx, ctx);
      const uint32_t reg_imm =
          op.indices[1].rep == dxbc::IndexRep::IMM32
              ? static_cast<uint32_t>(op.indices[1].imm)
              : 0u;
      res.type = reg_imm < ctx.input_reg_types.size() ? ctx.input_reg_types[reg_imm]
                                                      : ValueType::FLOAT32;
      res.code = "vicp[" + i0 + "][" + i1 + "]." + LaneChar(src_lane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::OUTPUT_CONTROL_POINT: {
      const std::string i0 = ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx);
      const std::string i1 = ReadCBufferIndex(op, 1u, inst_idx, op_idx, ctx);
      const uint32_t reg_imm =
          op.indices[1].rep == dxbc::IndexRep::IMM32
              ? static_cast<uint32_t>(op.indices[1].imm)
              : 0u;
      res.type = reg_imm < ctx.output_reg_types.size() ? ctx.output_reg_types[reg_imm]
                                                       : ValueType::FLOAT32;
      res.code = "vocp[" + i0 + "][" + i1 + "]." + LaneChar(src_lane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::INPUT_PATCH_CONSTANT: {
      const std::string i0 = ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx);
      const uint32_t reg_imm =
          op.indices[0].rep == dxbc::IndexRep::IMM32
              ? static_cast<uint32_t>(op.indices[0].imm)
              : 0u;
      res.type = reg_imm < ctx.patch_reg_types.size() ? ctx.patch_reg_types[reg_imm]
                                                      : ValueType::FLOAT32;
      const char* arr_name = ctx.in_hull_patch_func ? "oPC" : "vpc";
      res.code = std::string(arr_name) + "[" + i0 + "]." + LaneChar(src_lane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::INPUT_DOMAIN_POINT: {
      res.type = ValueType::FLOAT32;
      res.code = std::string("vDomain.") + LaneChar(src_lane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::THIS_POINTER: {
      res.type = ValueType::UINT32;
      res.code = "0u";
      res.is_immediate = true;
      res.imm_bits[0] = 0u;
      return Coerce(res, expected, ctx);
    }
    case dxbc::OperandType::OUTPUT: {
      if (ctx.use_raw_reg_arrays) {
        const uint32_t reg = op.Reg();
        const char* arr_name = ctx.in_hull_patch_func ? "oPC" : "oRaw";
        const auto& tbl =
            ctx.in_hull_patch_func ? ctx.patch_reg_types : ctx.output_reg_types;
        res.type = reg < tbl.size() ? tbl[reg] : ValueType::FLOAT32;
        res.code = std::string(arr_name) + "[" + std::to_string(reg) + "]." + LaneChar(src_lane);
        res = Coerce(res, expected, ctx);
        if (op.modifier != dxbc::OperandModifier::NONE) {
          res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
          res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
        }
        return res;
      }
      if (const auto* f = ctx.sigs.FindOutput(op.Reg(), src_lane)) {
        res.type = f->type;
        res.code = ReadSigFieldLane(*f, src_lane, ctx.returns_struct);
      } else {
        res.type = ValueType::FLOAT32;
        res.code = "0.0";
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::CONSTANT_BUFFER: {
      const uint32_t range_id = op.Reg();
      const auto* cb = ctx.layout.FindCBuffer(range_id);
      const std::string cb_name = cb ? cb->name : ("cb" + std::to_string(range_id));
      const uint32_t idx_dim = ctx.shader.IsSm51() ? 2u : 1u;
      if (ctx.mode == Mode::READABLE && cb && cb->can_use_named_members && op.index_dims > idx_dim) {
        const auto& r_idx = op.indices[idx_dim];
        if (r_idx.rep == dxbc::IndexRep::IMM32 || r_idx.rep == dxbc::IndexRep::IMM64) {
          const uint32_t byte_off =
              static_cast<uint32_t>(r_idx.imm) * 16u + static_cast<uint32_t>(src_lane) * 4u;
          uint32_t elem_idx = 0;
          uint8_t local_lane = 0;
          if (const auto* nv = cb->FindNamedVarAt(byte_off, elem_idx, local_lane)) {
            res.type = nv->type;
            res.code = nv->array_len > 0
                           ? (nv->name + "[" + std::to_string(elem_idx) + "]")
                           : nv->name;
            if (nv->cols > 1) {
              res.code.push_back('.');
              res.code.push_back(LaneChar(local_lane));
            }
            res = Coerce(res, expected, ctx);
            if (op.modifier != dxbc::OperandModifier::NONE) {
              res.code =
                  ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
              res.is_atomic = false;
            }
            return res;
          }
        } else {
          const uint32_t base_row =
              (r_idx.rep == dxbc::IndexRep::RELATIVE)
                  ? 0u
                  : static_cast<uint32_t>(r_idx.imm);
          uint32_t elem_idx = 0;
          uint8_t local_lane = 0;
          const auto* nv =
              cb->FindNamedVarAt(base_row * 16u, elem_idx, local_lane);
          if (nv && nv->array_len > 0 && nv->start_offset == base_row * 16u && src_lane < nv->cols) {
            const std::string rel_code =
                ReadCBufferRelOnlyIndex(op, idx_dim, inst_idx, op_idx, ctx);
            res.type = nv->type;
            res.code = nv->name + "[" + rel_code + "]";
            if (nv->cols > 1) {
              res.code.push_back('.');
              res.code.push_back(LaneChar(src_lane));
            }
            res = Coerce(res, expected, ctx);
            if (op.modifier != dxbc::OperandModifier::NONE) {
              res.code =
                  ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
              res.is_atomic = false;
            }
            return res;
          }
        }
      }
      const std::string row_idx = ReadCBufferIndex(op, idx_dim, inst_idx, op_idx, ctx);
      res.type = ValueType::FLOAT32;
      if (ctx.in_interface_body && op.index_dims >= 2 && op.indices[0].rep != dxbc::IndexRep::IMM32) {
        res.code = "_this_cb[" + row_idx + "]." + LaneChar(src_lane);
      } else if (ctx.shader.IsSm51() && cb && cb->upper_bound != cb->lower_bound) {
        res.code = FormatResourceAccess(cb_name, op, cb->lower_bound, cb->upper_bound,
                                        inst_idx, op_idx, ctx)
                   + ".d[" + row_idx + "]." + LaneChar(src_lane);
      } else {
        res.code = cb_name + "[" + row_idx + "]." + LaneChar(src_lane);
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER: {
      const std::string row_idx = ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx);
      res.type = ctx.layout.icb_storage_type;
      res.code = "icb[" + row_idx + "]." + LaneChar(src_lane);
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    case dxbc::OperandType::INDEXABLE_TEMP: {
      const auto* xt = ctx.layout.FindIndexableTemp(op.Reg(), ctx.phase_idx);
      const std::string row_idx = ReadCBufferIndex(op, 1u, inst_idx, op_idx, ctx);
      res.type = xt ? xt->storage_type : ValueType::FLOAT32;
      res.code = "x" + std::to_string(op.Reg()) + "[" + row_idx + "]";
      if (!xt || xt->components > 1) {
        res.code.push_back('.');
        res.code.push_back(LaneChar(src_lane));
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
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
    case dxbc::OperandType::INNER_COVERAGE:                     {
      res.type = ValueType::UINT32;
      res.code = ReadSysValExpr(op.type);
      if (!IsScalarSysValOperand(op.type)) {
        res.code.push_back('.');
        res.code.push_back(LaneChar(src_lane));
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
    default: {
      res.type = ValueType::FLOAT32;
      res.code = "0.0";
      return Coerce(res, expected, ctx);
    }
  }
}

TypedExpr ReadOperand(const dxbc::Operand& op, uint8_t dst_mask,
                      ValueType expected, uint32_t inst_idx, uint32_t op_idx,
                      EmitContext& ctx, bool is_scalar_read) {
  if (is_scalar_read || op.num_components == 1 || op.sel_mode == dxbc::OperandSelectionMode::SELECT1) {
    return ReadOperandLane(op, 0, expected, inst_idx, op_idx, ctx);
  }
  const uint8_t count = MaskLaneCount(dst_mask);
  if (count == 1) {
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dst_mask & (1u << c)) != 0) {
        return ReadOperandLane(op, c, expected, inst_idx, op_idx, ctx);
      }
    }
  }

  // Immediate vector literals.
  if (op.type == dxbc::OperandType::IMMEDIATE32) {
    TypedExpr res;
    res.is_immediate = true;
    res.lanes = count;
    uint8_t out_idx = 0;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dst_mask & (1u << c)) != 0) {
        res.imm_bits[out_idx++] = op.imm32[op.SourceLane(c)];
      }
    }
    res.type = (expected == ValueType::UNKNOWN) ? ValueType::FLOAT32 : expected;
    res.code = FormatImmediateVec(res.imm_bits, count, res.type, ctx);
    const bool is_min16_cast = res.code.starts_with("(min16");
    res.is_atomic = (!is_min16_cast && (res.code.empty() || res.code[0] != '-'));
    if (!res.is_atomic) res.prec = ExprPrec::UNARY;
    return res;
  }

  // Temp fast path (including broadcast fused comparison scalarization!).
  if (op.type == dxbc::OperandType::TEMP) {
    const auto& pt = ctx.PhaseTypes();
    if (expected == ValueType::BOOL) {
      bool all_same_lane = true;
      uint8_t first_lane = 0;
      bool first = true;
      for (uint8_t c = 0; c < 4; ++c) {
        if ((dst_mask & (1u << c)) == 0) continue;
        const uint8_t sl = op.SourceLane(c);
        if (first) {
          first_lane = sl;
          first = false;
        } else if (sl != first_lane) {
          all_same_lane = false;
        }
      }
      if (!first && all_same_lane) {
        const int32_t fused_def = pt.GetFusedDefInst(inst_idx, op_idx, first_lane);
        if (fused_def >= 0) {
          TypedExpr res = FormatFusedExpr(static_cast<uint32_t>(fused_def), ctx);
          res = Coerce(res, expected, ctx);
          if (op.modifier != dxbc::OperandModifier::NONE) {
            res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
            res.is_atomic = false;
          }
          return res;
        }
      }
    }

    bool same_bank = true;
    bool any_fused = false;
    bool all_same_fused_vec = true;
    int32_t common_def = -1;
    StorageBank first_bank = StorageBank::FLOAT32;
    bool first = true;
    char swiz_buf[5] = {};
    uint8_t swiz_len = 0;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dst_mask & (1u << c)) == 0) continue;
      const uint8_t sl = op.SourceLane(c);
      const int32_t fd = pt.GetFusedDefInst(inst_idx, op_idx, sl);
      if (fd >= 0) {
        any_fused = true;
        if (sl != c || (common_def >= 0 && fd != common_def)) {
          all_same_fused_vec = false;
        }
        common_def = fd;
      } else {
        all_same_fused_vec = false;
      }
      const StorageBank b = pt.GetUseBank(inst_idx, op_idx, sl);
      if (first) {
        first_bank = b;
        first = false;
      } else if (b != first_bank) {
        same_bank = false;
      }
      swiz_buf[swiz_len++] = LaneChar(sl);
    }
    if (any_fused && all_same_fused_vec && common_def >= 0) {
      const auto& def_inst = ctx.shader.phases[ctx.phase_idx].insts[common_def];
      if ((def_inst.operands[0].write_mask & 0xFu) == dst_mask) {
        TypedExpr res = FormatFusedVectorExpr(static_cast<uint32_t>(common_def),
                                              dst_mask, expected, ctx);
        res = Coerce(res, expected, ctx);
        if (op.modifier != dxbc::OperandModifier::NONE) {
          res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
          res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
        }
        return res;
      }
    }
    if (same_bank && !any_fused) {
      const std::string_view swiz(swiz_buf, swiz_len);
      TypedExpr res;
      res.type = BankToValueType(first_bank);
      res.lanes = count;
      res.is_atomic = true;
      res.code = TempName(op.Reg(), first_bank);
      if (!(ctx.mode == Mode::READABLE && swiz == "xyzw")) {
        res.code.push_back('.');
        res.code.append(swiz);
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
  }

  // Vector swizzle fast path for regular Input signature fields.
  if (op.type == dxbc::OperandType::INPUT && !ctx.use_raw_reg_arrays) {
    const analysis::SigField* single_field = nullptr;
    bool same_field = true;
    char swiz_buf[5] = {};
    uint8_t swiz_len = 0;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dst_mask & (1u << c)) == 0) continue;
      const uint8_t sl = op.SourceLane(c);
      const auto* f = ctx.sigs.FindInput(op.Reg(), sl);
      if (!f || f->is_scalar_sys_val || f->sys_val == dxbc::SystemValue::IS_FRONT_FACE || f->lane_count <= 1) {
        same_field = false;
        break;
      }
      if (!single_field) {
        single_field = f;
      } else if (f != single_field) {
        same_field = false;
        break;
      }
      swiz_buf[swiz_len++] = LaneChar(static_cast<uint8_t>((sl - f->first_lane) & 3u));
    }
    if (same_field && single_field) {
      const std::string_view swiz(swiz_buf, swiz_len);
      std::string base = single_field->field_name;
      if (single_field->is_array1) base += "[0]";
      TypedExpr res;
      res.type = single_field->type;
      res.lanes = count;
      res.is_atomic = true;
      if (swiz == IdentitySwizzle(single_field->lane_count)) {
        res.code = std::move(base);
      } else {
        base.push_back('.');
        base.append(swiz);
        res.code = std::move(base);
      }
      res = Coerce(res, expected, ctx);
      if (op.modifier != dxbc::OperandModifier::NONE) {
        res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
        res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
      }
      return res;
    }
  }

  // Vector swizzle fast path for vector compute system values.
  if (op.type == dxbc::OperandType::INPUT_THREAD_ID || op.type == dxbc::OperandType::INPUT_THREAD_GROUP_ID || op.type == dxbc::OperandType::INPUT_THREAD_ID_IN_GROUP) {
    char swiz_buf[5] = {};
    uint8_t swiz_len = 0;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dst_mask & (1u << c)) != 0) swiz_buf[swiz_len++] = LaneChar(op.SourceLane(c));
    }
    const std::string_view swiz(swiz_buf, swiz_len);
    TypedExpr res;
    res.type = ValueType::UINT32;
    res.lanes = count;
    res.is_atomic = true;
    res.code = ReadSysValExpr(op.type);
    if (swiz != "xyz") {
      res.code.push_back('.');
      res.code.append(swiz);
    }
    res = Coerce(res, expected, ctx);
    if (op.modifier != dxbc::OperandModifier::NONE) {
      res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
      res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
    }
    return res;
  }

  // Named cbuffer member vector fast path in Mode::Readable.
  bool skip_raw_cb_fast_path = false;
  if (op.type == dxbc::OperandType::CONSTANT_BUFFER && ctx.mode == Mode::READABLE) {
    const uint32_t range_id = op.Reg();
    const auto* cb = ctx.layout.FindCBuffer(range_id);
    const uint32_t idx_dim = ctx.shader.IsSm51() ? 2u : 1u;
    if (cb && cb->can_use_named_members && op.index_dims > idx_dim) {
      const auto& r_idx = op.indices[idx_dim];
      if (r_idx.rep == dxbc::IndexRep::IMM32 || r_idx.rep == dxbc::IndexRep::IMM64) {
        skip_raw_cb_fast_path = true;
        const uint32_t row_byte = static_cast<uint32_t>(r_idx.imm) * 16u;
        const analysis::NamedCBufferVar* single_var = nullptr;
        uint32_t first_elem_idx = 0;
        bool same_var = true;
        char swiz_buf[5] = {};
        uint8_t swiz_len = 0;
        for (uint8_t c = 0; c < 4; ++c) {
          if ((dst_mask & (1u << c)) == 0) continue;
          const uint8_t sl = op.SourceLane(c);
          const uint32_t byte_off = row_byte + static_cast<uint32_t>(sl) * 4u;
          uint32_t elem_idx = 0;
          uint8_t local_lane = 0;
          const auto* nv = cb->FindNamedVarAt(byte_off, elem_idx, local_lane);
          if (!nv) {
            same_var = false;
            break;
          }
          if (!single_var) {
            single_var = nv;
            first_elem_idx = elem_idx;
          } else if (nv != single_var || elem_idx != first_elem_idx) {
            same_var = false;
            break;
          }
          swiz_buf[swiz_len++] = LaneChar(local_lane);
        }
        if (same_var && single_var) {
          const std::string_view swiz(swiz_buf, swiz_len);
          TypedExpr res;
          res.type = single_var->type;
          res.lanes = count;
          res.is_atomic = true;
          res.code =
              single_var->array_len > 0
                  ? (single_var->name + "[" + std::to_string(first_elem_idx) + "]")
                  : single_var->name;
          if (!(single_var->cols == 1 || swiz == IdentitySwizzle(single_var->cols))) {
            res.code.push_back('.');
            res.code.append(swiz);
          }
          res = Coerce(res, expected, ctx);
          if (op.modifier != dxbc::OperandModifier::NONE) {
            res.code =
                ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
            res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
          }
          return res;
        }
      } else {
        skip_raw_cb_fast_path = true;
        const uint32_t base_row =
            (r_idx.rep == dxbc::IndexRep::RELATIVE)
                ? 0u
                : static_cast<uint32_t>(r_idx.imm);
        uint32_t elem_idx = 0;
        uint8_t local_lane = 0;
        const auto* nv = cb->FindNamedVarAt(base_row * 16u, elem_idx, local_lane);
        if (nv && nv->array_len > 0 && nv->start_offset == base_row * 16u) {
          bool lanes_ok = true;
          char swiz_buf[5] = {};
          uint8_t swiz_len = 0;
          for (uint8_t c = 0; c < 4; ++c) {
            if ((dst_mask & (1u << c)) == 0) continue;
            const uint8_t sl = op.SourceLane(c);
            if (sl >= nv->cols) {
              lanes_ok = false;
              break;
            }
            swiz_buf[swiz_len++] = LaneChar(sl);
          }
          if (lanes_ok) {
            const std::string_view swiz(swiz_buf, swiz_len);
            const std::string rel_code =
                ReadCBufferRelOnlyIndex(op, idx_dim, inst_idx, op_idx, ctx);
            TypedExpr res;
            res.type = nv->type;
            res.lanes = count;
            res.is_atomic = true;
            res.code = nv->name + "[" + rel_code + "]";
            if (!(nv->cols == 1 || swiz == IdentitySwizzle(nv->cols))) {
              res.code.push_back('.');
              res.code.append(swiz);
            }
            res = Coerce(res, expected, ctx);
            if (op.modifier != dxbc::OperandModifier::NONE) {
              res.code =
                  ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
              res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
            }
            return res;
          }
        }
      }
    }
  }

  // Fast path for ConstantBuffer / ICB / IndexableTemp multi-lane swizzle.
  if ((!skip_raw_cb_fast_path && op.type == dxbc::OperandType::CONSTANT_BUFFER) || op.type == dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER || op.type == dxbc::OperandType::INDEXABLE_TEMP) {
    std::string base;
    ValueType base_type = ValueType::FLOAT32;
    if (op.type == dxbc::OperandType::CONSTANT_BUFFER) {
      const uint32_t range_id = op.Reg();
      const auto* cb = ctx.layout.FindCBuffer(range_id);
      const std::string cb_name = cb ? cb->name : ("cb" + std::to_string(range_id));
      const uint32_t idx_dim = ctx.shader.IsSm51() ? 2u : 1u;
      const std::string row_idx = ReadCBufferIndex(op, idx_dim, inst_idx, op_idx, ctx);
      if (ctx.in_interface_body && op.index_dims >= 2 && op.indices[0].rep != dxbc::IndexRep::IMM32) {
        base = "_this_cb[" + row_idx + "]";
      } else if (ctx.shader.IsSm51() && cb && cb->upper_bound != cb->lower_bound) {
        base = FormatResourceAccess(cb_name, op, cb->lower_bound, cb->upper_bound,
                                    inst_idx, op_idx, ctx)
               + ".d[" + row_idx + "]";
      } else {
        base = cb_name + "[" + row_idx + "]";
      }
    } else if (op.type == dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER) {
      base = "icb[" + ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx) + "]";
      base_type = ctx.layout.icb_storage_type;
    } else {
      const auto* xt = ctx.layout.FindIndexableTemp(op.Reg(), ctx.phase_idx);
      base = "x" + std::to_string(op.Reg()) + "[" + ReadCBufferIndex(op, 1u, inst_idx, op_idx, ctx) + "]";
      base_type = xt ? xt->storage_type : ValueType::FLOAT32;
    }
    std::string swiz;
    bool is_scalar_xt = false;
    if (op.type == dxbc::OperandType::INDEXABLE_TEMP) {
      const auto* xt = ctx.layout.FindIndexableTemp(op.Reg(), ctx.phase_idx);
      is_scalar_xt = xt && xt->components == 1;
    }
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dst_mask & (1u << c)) != 0) swiz.push_back(LaneChar(op.SourceLane(c)));
    }
    bool omit_swiz = is_scalar_xt;
    if (ctx.mode == Mode::READABLE && swiz == "xyzw") {
      if (op.type == dxbc::OperandType::CONSTANT_BUFFER || op.type == dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER) {
        omit_swiz = true;
      } else if (op.type == dxbc::OperandType::INDEXABLE_TEMP) {
        const auto* xt = ctx.layout.FindIndexableTemp(op.Reg(), ctx.phase_idx);
        if (!xt || xt->components == 4) omit_swiz = true;
      }
    }
    TypedExpr res;
    res.type = base_type;
    res.lanes = count;
    res.is_atomic = true;
    res.code = omit_swiz ? base : (base + "." + swiz);
    res = Coerce(res, expected, ctx);
    if (op.modifier != dxbc::OperandModifier::NONE) {
      res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
      res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
    }
    return res;
  }

  // Fast path for raw GS/HS/DS register array multi-lane swizzles.
  if ((op.type == dxbc::OperandType::INPUT && ctx.use_raw_reg_arrays && op.index_dims == 2) || op.type == dxbc::OperandType::INPUT_CONTROL_POINT || op.type == dxbc::OperandType::OUTPUT_CONTROL_POINT || op.type == dxbc::OperandType::INPUT_PATCH_CONSTANT || (op.type == dxbc::OperandType::OUTPUT && ctx.use_raw_reg_arrays)) {
    std::string base;
    ValueType base_type = ValueType::FLOAT32;
    if ((op.type == dxbc::OperandType::INPUT && ctx.use_raw_reg_arrays && op.index_dims == 2) || op.type == dxbc::OperandType::INPUT_CONTROL_POINT) {
      const std::string i0 = ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx);
      const std::string i1 = ReadCBufferIndex(op, 1u, inst_idx, op_idx, ctx);
      const uint32_t reg_imm =
          op.indices[1].rep == dxbc::IndexRep::IMM32
              ? static_cast<uint32_t>(op.indices[1].imm)
              : 0u;
      base_type = reg_imm < ctx.input_reg_types.size() ? ctx.input_reg_types[reg_imm]
                                                       : ValueType::FLOAT32;
      base = "vicp[" + i0 + "][" + i1 + "]";
    } else if (op.type == dxbc::OperandType::OUTPUT_CONTROL_POINT) {
      const std::string i0 = ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx);
      const std::string i1 = ReadCBufferIndex(op, 1u, inst_idx, op_idx, ctx);
      const uint32_t reg_imm =
          op.indices[1].rep == dxbc::IndexRep::IMM32
              ? static_cast<uint32_t>(op.indices[1].imm)
              : 0u;
      base_type = reg_imm < ctx.output_reg_types.size() ? ctx.output_reg_types[reg_imm]
                                                        : ValueType::FLOAT32;
      base = "vocp[" + i0 + "][" + i1 + "]";
    } else if (op.type == dxbc::OperandType::INPUT_PATCH_CONSTANT) {
      const std::string i0 = ReadCBufferIndex(op, 0u, inst_idx, op_idx, ctx);
      const uint32_t reg_imm =
          op.indices[0].rep == dxbc::IndexRep::IMM32
              ? static_cast<uint32_t>(op.indices[0].imm)
              : 0u;
      base_type = reg_imm < ctx.patch_reg_types.size() ? ctx.patch_reg_types[reg_imm]
                                                       : ValueType::FLOAT32;
      const char* arr_name = ctx.in_hull_patch_func ? "oPC" : "vpc";
      base = std::string(arr_name) + "[" + i0 + "]";
    } else {
      const uint32_t reg = op.Reg();
      const char* arr_name = ctx.in_hull_patch_func ? "oPC" : "oRaw";
      const auto& tbl =
          ctx.in_hull_patch_func ? ctx.patch_reg_types : ctx.output_reg_types;
      base_type = reg < tbl.size() ? tbl[reg] : ValueType::FLOAT32;
      base = std::string(arr_name) + "[" + std::to_string(reg) + "]";
    }
    std::string swiz;
    for (uint8_t c = 0; c < 4; ++c) {
      if ((dst_mask & (1u << c)) != 0) swiz.push_back(LaneChar(op.SourceLane(c)));
    }
    const bool omit_swiz = (ctx.mode == Mode::READABLE && swiz == "xyzw");
    TypedExpr res;
    res.type = base_type;
    res.lanes = count;
    res.is_atomic = true;
    res.code = omit_swiz ? base : (base + "." + swiz);
    res = Coerce(res, expected, ctx);
    if (op.modifier != dxbc::OperandModifier::NONE) {
      res.code = ApplyModifier(res.code, op.modifier, res.type, res.is_atomic);
      res.is_atomic = (op.modifier == dxbc::OperandModifier::ABS);
    }
    return res;
  }

  // General path: assemble vector constructor from individual lanes.
  const ValueType out_type =
      expected == ValueType::UNKNOWN ? ValueType::FLOAT32 : expected;
  std::vector<std::string> parts;
  parts.reserve(count);
  for (uint8_t c = 0; c < 4; ++c) {
    if ((dst_mask & (1u << c)) == 0) continue;
    parts.push_back(StripTopLevelNegParens(
        ReadOperandLane(op, c, out_type, inst_idx, op_idx, ctx).code, ctx.mode));
  }
  if (ctx.mode == Mode::READABLE && parts.size() > 1) {
    // All-same pure identifier/member chain without trailing .x/.y/.z/.w -> v.xxx
    bool all_same = true;
    for (size_t i = 1; i < parts.size(); ++i) {
      if (parts[i] != parts[0]) {
        all_same = false;
        break;
      }
    }
    auto is_pure_ident_chain = [](const std::string& p) {
      if (p.empty()) return false;
      const unsigned char c0 = static_cast<unsigned char>(p[0]);
      if (!std::isalpha(c0) && c0 != '_') return false;
      for (char ch : p) {
        const unsigned char uc = static_cast<unsigned char>(ch);
        if (!std::isalnum(uc) && uc != '_' && uc != '.') return false;
      }
      if (p.size() >= 2 && p[p.size() - 2] == '.') {
        const char last = p.back();
        if (last == 'x' || last == 'y' || last == 'z' || last == 'w') {
          return false;
        }
      }
      return true;
    };
    if (all_same && is_pure_ident_chain(parts[0])) {
      TypedExpr res;
      res.type = out_type;
      res.lanes = count;
      res.is_atomic = true;
      res.code = parts[0] + "." + std::string(parts.size(), 'x');
      return res;
    }

    // Merge consecutive base.<lane> runs into base.<swizzle>.
    auto split_base_lane = [](const std::string& p, std::string& base,
                              char& lane) -> bool {
      if (p.size() < 3 || p[p.size() - 2] != '.') return false;
      const char last = p.back();
      if (last != 'x' && last != 'y' && last != 'z' && last != 'w') return false;
      int bracket = 0;
      for (size_t i = 0; i + 2 < p.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(p[i]);
        if (ch == '[') {
          ++bracket;
        } else if (ch == ']') {
          --bracket;
          if (bracket < 0) return false;
        } else if (!std::isalnum(ch) && ch != '_' && ch != '.') {
          return false;
        }
      }
      if (bracket != 0) return false;
      base = p.substr(0, p.size() - 2);
      lane = last;
      return !base.empty();
    };
    std::vector<std::string> merged;
    merged.reserve(parts.size());
    std::string run_base;
    std::string run_swiz;
    auto flush_run = [&]() {
      if (!run_base.empty()) {
        merged.push_back(run_base + "." + run_swiz);
        run_base.clear();
        run_swiz.clear();
      }
    };
    for (const auto& p : parts) {
      std::string b;
      char lane = 0;
      if (split_base_lane(p, b, lane)) {
        if (b == run_base) {
          run_swiz.push_back(lane);
        } else {
          flush_run();
          run_base = std::move(b);
          run_swiz.assign(1, lane);
        }
      } else {
        flush_run();
        merged.push_back(p);
      }
    }
    flush_run();
    if (merged.size() == 1) {
      TypedExpr res;
      res.type = out_type;
      res.lanes = count;
      res.is_atomic = true;
      res.code = std::move(merged[0]);
      return res;
    }
    parts = std::move(merged);
  }
  std::string s = VectorTypeName(out_type, count) + "(";
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) s += ", ";
    s += parts[i];
  }
  s.push_back(')');
  TypedExpr res;
  res.type = out_type;
  res.lanes = count;
  res.is_atomic = true;
  res.code = std::move(s);
  return res;
}

}  // namespace dxbc2hlsl::emit
