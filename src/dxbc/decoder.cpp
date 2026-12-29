// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc/decoder.h"

#include "dxbc/container.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace dxbc2hlsl::dxbc {

namespace {

bool IsDeclarationOpcode(Opcode op) {
  switch (op) {
    case Opcode::DCL_RESOURCE:
    case Opcode::DCL_CONSTANT_BUFFER:
    case Opcode::DCL_SAMPLER:
    case Opcode::DCL_INDEX_RANGE:
    case Opcode::DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY:
    case Opcode::DCL_GS_INPUT_PRIMITIVE:
    case Opcode::DCL_MAX_OUTPUT_VERTEX_COUNT:
    case Opcode::DCL_INPUT:
    case Opcode::DCL_INPUT_SGV:
    case Opcode::DCL_INPUT_SIV:
    case Opcode::DCL_INPUT_PS:
    case Opcode::DCL_INPUT_PS_SGV:
    case Opcode::DCL_INPUT_PS_SIV:
    case Opcode::DCL_OUTPUT:
    case Opcode::DCL_OUTPUT_SGV:
    case Opcode::DCL_OUTPUT_SIV:
    case Opcode::DCL_TEMPS:
    case Opcode::DCL_INDEXABLE_TEMP:
    case Opcode::DCL_GLOBAL_FLAGS:
    case Opcode::DCL_STREAM:
    case Opcode::DCL_FUNCTION_BODY:
    case Opcode::DCL_FUNCTION_TABLE:
    case Opcode::DCL_INTERFACE:
    case Opcode::DCL_INPUT_CONTROL_POINT_COUNT:
    case Opcode::DCL_OUTPUT_CONTROL_POINT_COUNT:
    case Opcode::DCL_TESS_DOMAIN:
    case Opcode::DCL_TESS_PARTITIONING:
    case Opcode::DCL_TESS_OUTPUT_PRIMITIVE:
    case Opcode::DCL_HS_MAX_TESS_FACTOR:
    case Opcode::DCL_HS_FORK_PHASE_INSTANCE_COUNT:
    case Opcode::DCL_HS_JOIN_PHASE_INSTANCE_COUNT:
    case Opcode::DCL_THREAD_GROUP:
    case Opcode::DCL_UAV_TYPED:
    case Opcode::DCL_UAV_RAW:
    case Opcode::DCL_UAV_STRUCTURED:
    case Opcode::DCL_TGSM_RAW:
    case Opcode::DCL_TGSM_STRUCTURED:
    case Opcode::DCL_RESOURCE_RAW:
    case Opcode::DCL_RESOURCE_STRUCTURED:
    case Opcode::DCL_GS_INSTANCE_COUNT:
    case Opcode::CUSTOM_DATA:
      return true;
    default:
      return false;
  }
}

bool DecodeOperandToken(const uint32_t* tokens, size_t max_tokens, size_t& pos,
                        Operand& op, std::vector<Operand>& rel_ops,
                        std::string& error) {
  if (pos >= max_tokens) {
    error = "Unexpected end of stream reading operand token";
    return false;
  }
  const uint32_t tok = tokens[pos++];
  op = {};
  op.type = DecodeOperandType(tok);
  const auto num_comp = DecodeOperandNumComponents(tok);
  if (num_comp == OperandNumComponents::COMP1) {
    op.num_components = 1;
  } else if (num_comp == OperandNumComponents::COMP4) {
    op.num_components = 4;
  } else {
    op.num_components = 0;
  }
  if (op.num_components == 4) {
    op.sel_mode = DecodeOperandSelMode(tok);
    if (op.sel_mode == OperandSelectionMode::MASK) {
      op.write_mask = DecodeOperandMask(tok);
    } else if (op.sel_mode == OperandSelectionMode::SWIZZLE) {
      for (uint32_t c = 0; c < 4; ++c) {
        op.swizzle[c] = DecodeOperandSwizzleComp(tok, c);
      }
    } else if (op.sel_mode == OperandSelectionMode::SELECT1) {
      const uint8_t s = DecodeOperandSelect1(tok);
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = s;
    }
  }
  op.index_dims = static_cast<uint8_t>(DecodeOperandIndexDims(tok));

  bool ext = DecodeIsExtended(tok);
  while (ext) {
    if (pos >= max_tokens) {
      error = "Unexpected end of stream reading extended operand token";
      return false;
    }
    const uint32_t ext_tok = tokens[pos++];
    if (DecodeExtendedOperandType(ext_tok) == ExtendedOperandType::MODIFIER) {
      op.modifier = DecodeOperandModifier(ext_tok);
      op.min_precision = DecodeOperandMinPrecision(ext_tok);
      op.non_uniform = DecodeOperandNonUniform(ext_tok);
    }
    ext = DecodeIsExtended(ext_tok);
  }

  if (op.type == OperandType::IMMEDIATE32) {
    const uint32_t count = op.num_components == 0 ? 1u : op.num_components;
    if (pos + count > max_tokens) {
      error = "Immediate32 operand out of bounds";
      return false;
    }
    for (uint32_t i = 0; i < count && i < 4; ++i) {
      op.imm32[i] = tokens[pos++];
    }
    if (count == 1) {
      op.imm32[1] = op.imm32[2] = op.imm32[3] = op.imm32[0];
    }
  } else if (op.type == OperandType::IMMEDIATE64) {
    const uint32_t count = op.num_components == 0 ? 1u : (op.num_components / 2u);
    const uint32_t pairs = count == 0 ? 1u : count;
    if (pos > max_tokens || static_cast<size_t>(pairs) * 2u > max_tokens - pos) {
      error = "Immediate64 operand out of bounds";
      return false;
    }
    for (uint32_t i = 0; i < pairs && i < 2; ++i) {
      const uint64_t lo = tokens[pos++];
      const uint64_t hi = tokens[pos++];
      op.imm64[i] = lo | (hi << 32);
    }
  }

  for (uint32_t d = 0; d < op.index_dims && d < 3; ++d) {
    const IndexRep rep = DecodeIndexRep(d, tok);
    op.indices[d].rep = rep;
    switch (rep) {
      case IndexRep::IMM32:
        if (pos >= max_tokens) {
          error = "Operand imm32 index out of bounds";
          return false;
        }
        op.indices[d].imm = tokens[pos++];
        break;
      case IndexRep::IMM64:
        if (pos + 2 > max_tokens) {
          error = "Operand imm64 index out of bounds";
          return false;
        }
        op.indices[d].imm = static_cast<uint64_t>(tokens[pos]) | (static_cast<uint64_t>(tokens[pos + 1]) << 32);
        pos += 2;
        break;
      case IndexRep::RELATIVE: {
        Operand rel;
        if (!DecodeOperandToken(tokens, max_tokens, pos, rel, rel_ops, error)) {
          return false;
        }
        const int32_t idx = static_cast<int32_t>(rel_ops.size());
        rel_ops.push_back(rel);
        op.indices[d].rel_operand_idx = idx;
        break;
      }
      case IndexRep::IMM32_PLUS_RELATIVE: {
        if (pos >= max_tokens) {
          error = "Operand imm32+rel index out of bounds";
          return false;
        }
        op.indices[d].imm = tokens[pos++];
        Operand rel;
        if (!DecodeOperandToken(tokens, max_tokens, pos, rel, rel_ops, error)) {
          return false;
        }
        const int32_t idx = static_cast<int32_t>(rel_ops.size());
        rel_ops.push_back(rel);
        op.indices[d].rel_operand_idx = idx;
        break;
      }
      case IndexRep::IMM64_PLUS_RELATIVE: {
        if (pos + 2 > max_tokens) {
          error = "Operand imm64+rel index out of bounds";
          return false;
        }
        op.indices[d].imm = static_cast<uint64_t>(tokens[pos]) | (static_cast<uint64_t>(tokens[pos + 1]) << 32);
        pos += 2;
        Operand rel;
        if (!DecodeOperandToken(tokens, max_tokens, pos, rel, rel_ops, error)) {
          return false;
        }
        const int32_t idx = static_cast<int32_t>(rel_ops.size());
        rel_ops.push_back(rel);
        op.indices[d].rel_operand_idx = idx;
        break;
      }
    }
  }
  return true;
}

bool DecodeDecl(const uint32_t* tokens, size_t inst_len, bool is_sm51,
                DecodedShader& shader, Phase& phase, Declaration& decl,
                std::string& error) {
  const uint32_t tok0 = tokens[0];
  decl = {};
  decl.opcode = DecodeOpcode(tok0);
  decl.raw_token = tok0;

  size_t pos = 1;
  if (decl.opcode == Opcode::CUSTOM_DATA) {
    if (inst_len < 2) return true;
    const auto cls = DecodeCustomDataClass(tok0);
    if (cls == CustomDataClass::DCL_IMMEDIATE_CONSTANT_BUFFER) {
      const size_t data_words = inst_len - 2;
      const size_t vec4_count = data_words / 4;
      shader.icb.reserve(shader.icb.size() + vec4_count);
      for (size_t i = 0; i < vec4_count; ++i) {
        const size_t base = 2 + i * 4;
        shader.icb.push_back(
            {tokens[base], tokens[base + 1], tokens[base + 2], tokens[base + 3]});
      }
    }
    return true;
  }

  bool ext = DecodeIsExtended(tok0);
  while (ext && pos < inst_len) {
    ext = DecodeIsExtended(tokens[pos++]);
  }

  auto read_op = [&](uint32_t slot) -> bool {
    if (pos >= inst_len) return false;
    decl.num_operands = slot + 1;
    return DecodeOperandToken(tokens, inst_len, pos, decl.operands[slot],
                              shader.relative_operands, error);
  };

  switch (decl.opcode) {
    case Opcode::DCL_GLOBAL_FLAGS:
      decl.global_flags = DecodeGlobalFlags(tok0);
      shader.global_flags |= decl.global_flags;
      break;
    case Opcode::DCL_TEMPS:
      if (pos < inst_len) {
        decl.temp_count = tokens[pos++];
        if (decl.temp_count > 4096u) {
          error = "dcl_temps exceeds SM 4.0-5.1 limit (4096)";
          return false;
        }
        phase.temp_count = decl.temp_count;
        if (decl.temp_count > shader.temp_count) shader.temp_count = decl.temp_count;
      }
      break;
    case Opcode::DCL_INDEXABLE_TEMP:
      if (pos + 2 < inst_len) {
        decl.indexable_temp_reg = tokens[pos++];
        decl.indexable_temp_count = tokens[pos++];
        decl.indexable_temp_components = tokens[pos++];
      }
      break;
    case Opcode::DCL_THREAD_GROUP:
      if (pos + 2 < inst_len) {
        decl.thread_group_size[0] = tokens[pos++];
        decl.thread_group_size[1] = tokens[pos++];
        decl.thread_group_size[2] = tokens[pos++];
        shader.thread_group_size[0] = decl.thread_group_size[0];
        shader.thread_group_size[1] = decl.thread_group_size[1];
        shader.thread_group_size[2] = decl.thread_group_size[2];
      }
      break;
    case Opcode::DCL_CONSTANT_BUFFER:
      decl.cb_access_pattern = DecodeCbAccessPattern(tok0);
      if (!read_op(0)) return false;
      if (is_sm51 && pos + 1 < inst_len) {
        decl.cb_vec4_size = tokens[pos++];
        decl.space = tokens[pos++];
        decl.upper_bound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      } else {
        decl.cb_vec4_size = static_cast<uint32_t>(decl.operands[0].indices[1].imm);
      }
      break;
    case Opcode::DCL_RESOURCE:
      decl.resource_dim = DecodeResourceDim(tok0);
      decl.sample_count = DecodeRawSampleCount(tok0);
      if (!read_op(0)) return false;
      if (pos < inst_len) {
        const uint32_t rt = tokens[pos++];
        for (uint32_t c = 0; c < 4; ++c) {
          decl.return_type[c] = DecodeResourceReturnType(c, rt);
        }
      }
      if (is_sm51 && pos < inst_len) {
        decl.space = tokens[pos++];
        decl.upper_bound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DCL_SAMPLER:
      decl.sampler_mode = DecodeSamplerMode(tok0);
      if (!read_op(0)) return false;
      if (is_sm51 && pos < inst_len) {
        decl.space = tokens[pos++];
        decl.upper_bound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DCL_UAV_TYPED:
      decl.resource_dim = DecodeResourceDim(tok0);
      decl.uav_globally_coherent = DecodeUavGloballyCoherent(tok0);
      decl.uav_rov = DecodeUavRov(tok0);
      if (!read_op(0)) return false;
      if (pos < inst_len) {
        const uint32_t rt = tokens[pos++];
        for (uint32_t c = 0; c < 4; ++c) {
          decl.return_type[c] = DecodeResourceReturnType(c, rt);
        }
      }
      if (is_sm51 && pos < inst_len) {
        decl.space = tokens[pos++];
        decl.upper_bound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DCL_UAV_RAW:
    case Opcode::DCL_RESOURCE_RAW:
      decl.uav_globally_coherent = DecodeUavGloballyCoherent(tok0);
      decl.uav_rov = DecodeUavRov(tok0);
      if (!read_op(0)) return false;
      if (is_sm51 && pos < inst_len) {
        decl.space = tokens[pos++];
        decl.upper_bound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DCL_UAV_STRUCTURED:
    case Opcode::DCL_RESOURCE_STRUCTURED:
      decl.uav_globally_coherent = DecodeUavGloballyCoherent(tok0);
      decl.uav_rov = DecodeUavRov(tok0);
      decl.uav_has_counter = DecodeSbHasCounter(tok0);
      if (!read_op(0)) return false;
      if (pos < inst_len) decl.stride = tokens[pos++];
      if (is_sm51 && pos < inst_len) {
        decl.space = tokens[pos++];
        decl.upper_bound = static_cast<uint32_t>(decl.operands[0].indices[2].imm);
      }
      break;
    case Opcode::DCL_TGSM_RAW:
      if (!read_op(0)) return false;
      decl.stride = 4;
      if (pos < inst_len) decl.elem_count = tokens[pos++];
      break;
    case Opcode::DCL_TGSM_STRUCTURED:
      if (!read_op(0)) return false;
      if (pos + 1 < inst_len) {
        decl.stride = tokens[pos++];
        decl.elem_count = tokens[pos++];
      }
      break;
    case Opcode::DCL_INPUT:
    case Opcode::DCL_OUTPUT:
    case Opcode::DCL_STREAM:
      if (!read_op(0)) return false;
      break;
    case Opcode::DCL_INPUT_PS:
      decl.interpolation = DecodeInterpolationMode(tok0);
      if (!read_op(0)) return false;
      break;
    case Opcode::DCL_INPUT_SGV:
    case Opcode::DCL_INPUT_SIV:
    case Opcode::DCL_OUTPUT_SGV:
    case Opcode::DCL_OUTPUT_SIV:
      if (!read_op(0)) return false;
      if (pos < inst_len) {
        decl.special_name = static_cast<SystemValue>(tokens[pos++] & 0xFFFFu);
        decl.operands[0].special_name = decl.special_name;
      }
      break;
    case Opcode::DCL_INPUT_PS_SGV:
    case Opcode::DCL_INPUT_PS_SIV:
      decl.interpolation = DecodeInterpolationMode(tok0);
      if (!read_op(0)) return false;
      if (pos < inst_len) {
        decl.special_name = static_cast<SystemValue>(tokens[pos++] & 0xFFFFu);
        decl.operands[0].special_name = decl.special_name;
      }
      break;
    case Opcode::DCL_INDEX_RANGE:
      if (!read_op(0)) return false;
      if (pos < inst_len) decl.index_range = tokens[pos++];
      break;
    case Opcode::DCL_GS_INPUT_PRIMITIVE:
      decl.gs_input_prim = DecodeGsInputPrimitive(tok0);
      break;
    case Opcode::DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY:
      decl.gs_output_topo = DecodeGsOutputTopology(tok0);
      break;
    case Opcode::DCL_MAX_OUTPUT_VERTEX_COUNT:
      if (pos < inst_len) decl.gs_max_vertex_count = tokens[pos++];
      break;
    case Opcode::DCL_GS_INSTANCE_COUNT:
      if (pos < inst_len) decl.gs_instance_count = tokens[pos++];
      break;
    case Opcode::DCL_TESS_DOMAIN:
      decl.tess_domain = DecodeTessDomain(tok0);
      break;
    case Opcode::DCL_TESS_PARTITIONING:
      decl.tess_partitioning = DecodeTessPartitioning(tok0);
      break;
    case Opcode::DCL_TESS_OUTPUT_PRIMITIVE:
      decl.tess_output_prim = DecodeTessOutputPrimitive(tok0);
      break;
    case Opcode::DCL_INPUT_CONTROL_POINT_COUNT:
    case Opcode::DCL_OUTPUT_CONTROL_POINT_COUNT:
      decl.control_point_count = DecodeControlPointCount(tok0);
      break;
    case Opcode::DCL_HS_MAX_TESS_FACTOR:
      if (pos < inst_len) {
        std::memcpy(&decl.max_tess_factor, &tokens[pos++], sizeof(float));
      }
      break;
    case Opcode::DCL_HS_FORK_PHASE_INSTANCE_COUNT:
    case Opcode::DCL_HS_JOIN_PHASE_INSTANCE_COUNT:
      if (pos < inst_len) {
        decl.hs_instance_count = tokens[pos++];
        phase.instance_count = decl.hs_instance_count;
      }
      break;
    case Opcode::DCL_FUNCTION_BODY:
      if (pos < inst_len) decl.func_body_id = tokens[pos++];
      break;
    case Opcode::DCL_FUNCTION_TABLE:
      if (pos + 1 < inst_len) {
        decl.func_table_id = tokens[pos++];
        const uint32_t len = tokens[pos++];
        decl.table_entries.reserve(std::min<size_t>(len, inst_len - pos));
        for (uint32_t i = 0; i < len && pos < inst_len; ++i) {
          decl.table_entries.push_back(tokens[pos++]);
        }
      }
      break;
    case Opcode::DCL_INTERFACE:
      if (pos + 2 < inst_len) {
        decl.interface_id = tokens[pos++];
        decl.interface_table_length = tokens[pos++];
        const uint32_t packed = tokens[pos++];
        const uint32_t num_tables = DecodeInterfaceTableLength(packed);
        decl.interface_array_length = DecodeInterfaceArrayLength(packed);
        if (decl.interface_array_length == 0) decl.interface_array_length = 1;
        decl.table_entries.reserve(std::min<size_t>(num_tables, inst_len - pos));
        for (uint32_t i = 0; i < num_tables && pos < inst_len; ++i) {
          decl.table_entries.push_back(tokens[pos++]);
        }
      }
      break;
    default:
      break;
  }
  return true;
}

bool DecodeInst(const uint32_t* tokens, size_t inst_len, DecodedShader& shader,
                Instruction& inst, std::string& error) {
  const uint32_t tok0 = tokens[0];
  inst = {};
  inst.opcode = DecodeOpcode(tok0);
  inst.raw_token = tok0;
  inst.saturate = DecodeSaturate(tok0);
  inst.test_non_zero = DecodeTestNonZero(tok0);
  inst.precise_mask = DecodePreciseMask(tok0);
  if (inst.opcode == Opcode::SYNC) {
    inst.sync_flags = DecodeSyncFlags(tok0);
    return true;
  }
  if (inst.opcode == Opcode::RES_INFO) {
    inst.res_info_return = DecodeResInfoReturnType(tok0);
  }

  size_t pos = 1;
  bool ext = DecodeIsExtended(tok0);
  while (ext && pos < inst_len) {
    const uint32_t et = tokens[pos++];
    const auto etype = DecodeExtendedOpcodeType(et);
    if (etype == ExtendedOpcodeType::SAMPLE_CONTROLS) {
      inst.has_sample_offset = true;
      inst.sample_offset[0] = DecodeSampleOffset(0, et);
      inst.sample_offset[1] = DecodeSampleOffset(1, et);
      inst.sample_offset[2] = DecodeSampleOffset(2, et);
    } else if (etype == ExtendedOpcodeType::RESOURCE_DIM) {
      inst.ext_res_dim = DecodeExtendedResourceDim(et);
    } else if (etype == ExtendedOpcodeType::RESOURCE_RETURN_TYPE) {
      for (uint32_t c = 0; c < 4; ++c) {
        inst.ext_return_type[c] = DecodeExtendedReturnType(c, et);
      }
    }
    ext = DecodeIsExtended(et);
  }

  if (inst.opcode == Opcode::INTERFACE_CALL && pos < inst_len) {
    inst.func_index = tokens[pos++];
  }

  while (pos < inst_len && inst.num_operands < inst.operands.size()) {
    if (!DecodeOperandToken(tokens, inst_len, pos, inst.operands[inst.num_operands],
                            shader.relative_operands, error)) {
      return false;
    }
    ++inst.num_operands;
  }
  return true;
}

}  // namespace

std::string DecodedShader::ProfileString() const {
  const char* prefix = "xx";
  switch (stage) {
    case ShaderStage::PIXEL:
      prefix = "ps";
      break;
    case ShaderStage::VERTEX:
      prefix = "vs";
      break;
    case ShaderStage::GEOMETRY:
      prefix = "gs";
      break;
    case ShaderStage::HULL:
      prefix = "hs";
      break;
    case ShaderStage::Domain:
      prefix = "ds";
      break;
    case ShaderStage::COMPUTE:
      prefix = "cs";
      break;
    default:
      break;
  }
  return std::string(prefix) + "_" + std::to_string(major) + "_" + std::to_string(minor);
}

bool DecodeShader(std::span<const uint8_t> shdr_chunk, DecodedShader& out,
                  std::string& error) {
  out = {};
  if (shdr_chunk.size() < 8 || (shdr_chunk.size() & 3u) != 0) {
    error = "SHDR/SHEX chunk invalid size";
    return false;
  }
  const uint32_t total_dwords = static_cast<uint32_t>(shdr_chunk.size() / 4);
  std::vector<uint32_t> aligned_tokens;
  const uint32_t* tokens = nullptr;
  if ((reinterpret_cast<uintptr_t>(shdr_chunk.data()) & 3u) != 0) {
    aligned_tokens.resize(total_dwords);
    std::memcpy(aligned_tokens.data(), shdr_chunk.data(), shdr_chunk.size());
    tokens = aligned_tokens.data();
  } else {
    tokens = reinterpret_cast<const uint32_t*>(shdr_chunk.data());
  }

  const uint32_t version_tok = tokens[0];
  out.stage = DecodeShaderStage(version_tok);
  out.major = DecodeMajorVersion(version_tok);
  out.minor = DecodeMinorVersion(version_tok);
  const uint32_t declared_len = tokens[1];
  if (declared_len < 2 || declared_len > total_dwords) {
    error = "SHDR/SHEX declared DWORD length out of bounds";
    return false;
  }

  const bool is_sm51 = out.IsSm51();
  Phase current_phase;
  current_phase.kind = (out.stage == ShaderStage::HULL) ? PhaseKind::HS_DECLS
                                                        : PhaseKind::MAIN;

  auto flush_phase = [&]() {
    if (!current_phase.decls.empty() || !current_phase.insts.empty() || current_phase.kind == PhaseKind::MAIN) {
      out.phases.push_back(std::move(current_phase));
    }
    current_phase = {};
  };

  size_t pos = 2;
  while (pos < declared_len) {
    const uint32_t tok0 = tokens[pos];
    const Opcode op = DecodeOpcode(tok0);
    size_t inst_len = 0;
    if (op == Opcode::CUSTOM_DATA) {
      if (pos + 1 >= declared_len) {
        error = "Truncated CUSTOMDATA token";
        return false;
      }
      inst_len = tokens[pos + 1];
      if (inst_len < 2 || pos + inst_len > declared_len) {
        error = "CUSTOMDATA length out of bounds";
        return false;
      }
    } else {
      inst_len = DecodeInstLength(tok0);
      if (inst_len == 0) {
        error = "Zero-length instruction token";
        return false;
      }
      if (pos + inst_len > declared_len) {
        error = "Instruction length exceeds shader stream";
        return false;
      }
    }

    if (op == Opcode::HS_DECLS || op == Opcode::HS_CONTROL_POINT_PHASE || op == Opcode::HS_FORK_PHASE || op == Opcode::HS_JOIN_PHASE) {
      flush_phase();
      if (op == Opcode::HS_DECLS) {
        current_phase.kind = PhaseKind::HS_DECLS;
      } else if (op == Opcode::HS_CONTROL_POINT_PHASE) {
        current_phase.kind = PhaseKind::HS_CONTROL_POINT;
      } else if (op == Opcode::HS_FORK_PHASE) {
        current_phase.kind = PhaseKind::HS_FORK;
      } else {
        current_phase.kind = PhaseKind::HS_JOIN;
      }
      pos += inst_len;
      continue;
    }

    if (IsDeclarationOpcode(op)) {
      Declaration decl;
      if (!DecodeDecl(tokens + pos, inst_len, is_sm51, out, current_phase, decl,
                      error)) {
        return false;
      }
      if (op != Opcode::CUSTOM_DATA) {
        current_phase.decls.push_back(std::move(decl));
      }
    } else {
      Instruction inst;
      if (!DecodeInst(tokens + pos, inst_len, out, inst, error)) {
        return false;
      }
      current_phase.insts.push_back(inst);
    }
    pos += inst_len;
  }

  flush_phase();
  return true;
}

}  // namespace dxbc2hlsl::dxbc
