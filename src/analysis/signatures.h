// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Stage signature packing solver (VS/PS/GS/HS/DS/PCSG).

#include "analysis/resources.h"
#include "dxbc/container.h"
#include "dxbc/decoder.h"
#include "dxbc2hlsl/dxbc2hlsl.h"

#include <cstdint>
#include <string>
#include <vector>

namespace dxbc2hlsl::analysis {

struct SigField {
  std::string field_name;  // e.g. "v_pos", "target0", "depth"
  std::string semantic;    // e.g. "TEXCOORD0", "SV_Position", "SV_Target1"
  uint32_t reg = 0;
  uint32_t stream = 0;
  uint8_t mask = 0;
  uint8_t first_lane = 0;
  uint8_t lane_count = 0;
  ValueType type = ValueType::FLOAT32;
  dxbc::SystemValue sys_val = dxbc::SystemValue::UNDEFINED;
  dxbc::InterpolationMode interp = dxbc::InterpolationMode::UNDEFINED;
  bool is_array1 = false;  // T name[1] : SEMANTIC to block FXC packing
  bool is_scalar_sys_val = false;
  bool is_post_interp_sys_val = false;  // SV_IsFrontFace, SV_SampleIndex, SV_PrimitiveID, SV_Coverage
};

struct SignatureLayout {
  std::vector<SigField> inputs;
  std::vector<SigField> outputs;
  std::vector<SigField> patch_constants;

  bool has_output_depth = false;
  dxbc::OperandType output_depth_type = dxbc::OperandType::OUTPUT_DEPTH;
  bool has_output_coverage = false;
  bool has_output_stencil_ref = false;

  const SigField* FindInput(uint32_t reg, uint8_t lane) const;
  const SigField* FindOutput(uint32_t reg, uint8_t lane) const;
  const SigField* FindOutputBySysVal(dxbc::SystemValue sv) const;
};

const char* InterpolationQualifier(dxbc::InterpolationMode mode);
std::string FormatSemantic(const dxbc::SignatureElement& el);
ValueType ComponentTypeToValueType(dxbc::RegisterComponentType ct,
                                   dxbc::MinPrecision mp);

SignatureLayout BuildSignatureLayout(
    const dxbc::DecodedShader& shader,
    const std::vector<dxbc::SignatureElement>& isgn,
    const std::vector<dxbc::SignatureElement>& osgn,
    const std::vector<dxbc::SignatureElement>& pcsg,
    Mode mode = Mode::EXACT,
    const ShaderLayout* res_layout = nullptr);

}  // namespace dxbc2hlsl::analysis
