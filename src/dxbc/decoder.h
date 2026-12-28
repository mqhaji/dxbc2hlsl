// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Binary SHDR/SHEX token-stream decoder.

#include "dxbc/tokens.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace dxbc2hlsl::dxbc {

struct OperandIndex {
  IndexRep rep = IndexRep::IMM32;
  uint64_t imm = 0;
  int32_t rel_operand_idx = -1;  // index into DecodedShader::relativeOperands
};

struct Operand {
  OperandType type = OperandType::Null;
  uint8_t num_components = 0;  // 0, 1, or 4
  OperandSelectionMode sel_mode = OperandSelectionMode::MASK;
  uint8_t write_mask = 0;  // 4-bit mask for Mask mode
  uint8_t swizzle[4] = {0, 1, 2, 3};
  OperandModifier modifier = OperandModifier::NONE;
  MinPrecision min_precision = MinPrecision::DEFAULT;
  bool non_uniform = false;
  uint8_t index_dims = 0;
  OperandIndex indices[3] = {};
  uint32_t imm32[4] = {};
  uint64_t imm64[2] = {};
  SystemValue special_name = SystemValue::UNDEFINED;

  uint32_t Reg() const {
    return index_dims > 0 ? static_cast<uint32_t>(indices[0].imm) : 0u;
  }
  uint8_t ActiveLaneCount() const {
    if (num_components == 1) return 1;
    if (sel_mode == OperandSelectionMode::SELECT1) return 1;
    if (sel_mode == OperandSelectionMode::MASK) {
      uint8_t n = 0;
      for (int i = 0; i < 4; ++i) n += static_cast<uint8_t>((write_mask >> i) & 1u);
      return n;
    }
    return 4;
  }
  uint8_t SourceLane(uint8_t dst_lane) const {
    if (num_components == 1) return 0;
    if (sel_mode == OperandSelectionMode::SELECT1) return swizzle[0];
    if (sel_mode == OperandSelectionMode::SWIZZLE) return swizzle[dst_lane & 3u];
    return dst_lane & 3u;
  }
};

struct Declaration {
  Opcode opcode = Opcode::NOP;
  uint32_t raw_token = 0;
  uint32_t num_operands = 0;
  Operand operands[2] = {};

  uint32_t global_flags = 0;
  uint32_t temp_count = 0;
  uint32_t index_range = 0;
  uint32_t space = 0;
  uint32_t upper_bound = 0;  // 0xFFFFFFFF = unbounded array
  uint32_t cb_vec4_size = 0;
  uint32_t cb_access_pattern = 0;

  ResourceDim resource_dim = ResourceDim::UNKNOWN;
  ReturnType return_type[4] = {ReturnType::FLOAT, ReturnType::FLOAT,
                               ReturnType::FLOAT, ReturnType::FLOAT};
  uint32_t sample_count = 0;
  SamplerMode sampler_mode = SamplerMode::DEFAULT;

  bool uav_globally_coherent = false;
  bool uav_rov = false;
  bool uav_has_counter = false;
  uint32_t stride = 0;
  uint32_t elem_count = 0;

  InterpolationMode interpolation = InterpolationMode::UNDEFINED;
  SystemValue special_name = SystemValue::UNDEFINED;

  uint32_t thread_group_size[3] = {1, 1, 1};
  uint32_t indexable_temp_reg = 0;
  uint32_t indexable_temp_count = 0;
  uint32_t indexable_temp_components = 4;

  GsPrimitive gs_input_prim = GsPrimitive::UNDEFINED;
  GsPrimitiveTopology gs_output_topo = GsPrimitiveTopology::UNDEFINED;
  uint32_t gs_max_vertex_count = 0;
  uint32_t gs_instance_count = 1;

  TessDomain tess_domain = TessDomain::UNDEFINED;
  TessPartitioning tess_partitioning = TessPartitioning::UNDEFINED;
  TessOutputPrimitive tess_output_prim = TessOutputPrimitive::UNDEFINED;
  uint32_t control_point_count = 0;
  float max_tess_factor = 0.0f;
  uint32_t hs_instance_count = 1;

  uint32_t func_body_id = 0;
  uint32_t func_table_id = 0;
  std::vector<uint32_t> table_entries;
  uint32_t interface_id = 0;
  uint32_t interface_table_length = 0;
  uint32_t interface_array_length = 1;
};

struct Instruction {
  Opcode opcode = Opcode::NOP;
  uint32_t raw_token = 0;
  bool saturate = false;
  bool test_non_zero = false;
  uint8_t precise_mask = 0;
  uint32_t sync_flags = 0;
  ResInfoReturnType res_info_return = ResInfoReturnType::FLOAT;
  bool has_sample_offset = false;
  int8_t sample_offset[3] = {0, 0, 0};
  ResourceDim ext_res_dim = ResourceDim::UNKNOWN;
  ReturnType ext_return_type[4] = {ReturnType::FLOAT, ReturnType::FLOAT,
                                   ReturnType::FLOAT, ReturnType::FLOAT};
  uint32_t func_index = 0;  // for interface_call
  uint8_t num_operands = 0;
  std::array<Operand, 8> operands = {};
};

enum class PhaseKind : uint8_t {
  MAIN = 0,
  HS_DECLS,
  HS_CONTROL_POINT,
  HS_FORK,
  HS_JOIN,
};

struct Phase {
  PhaseKind kind = PhaseKind::MAIN;
  uint32_t instance_count = 1;
  uint32_t temp_count = 0;
  std::vector<Declaration> decls;
  std::vector<Instruction> insts;
};

struct DecodedShader {
  ShaderStage stage = ShaderStage::INVALID;
  uint32_t major = 0;
  uint32_t minor = 0;
  uint32_t global_flags = 0;
  uint32_t temp_count = 0;
  uint32_t thread_group_size[3] = {1, 1, 1};
  std::vector<std::array<uint32_t, 4>> icb;
  std::vector<Operand> relative_operands;
  std::vector<Phase> phases;

  bool IsSm51() const { return major == 5 && minor == 1; }
  std::string ProfileString() const;
};

bool DecodeShader(std::span<const uint8_t> shdr_chunk, DecodedShader& out,
                  std::string& error);

}  // namespace dxbc2hlsl::dxbc
