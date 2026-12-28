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
  std::string fieldName;     // e.g. "v0", "o1", "oDepth"
  std::string semantic;      // e.g. "TEXCOORD0", "SV_Position", "SV_Target1"
  uint32_t reg = 0;
  uint32_t stream = 0;
  uint8_t mask = 0;
  uint8_t firstLane = 0;
  uint8_t laneCount = 0;
  ValueType type = ValueType::Float32;
  dxbc::SystemValue sysVal = dxbc::SystemValue::Undefined;
  dxbc::InterpolationMode interp = dxbc::InterpolationMode::Undefined;
  bool isArray1 = false;     // T name[1] : SEMANTIC to block FXC packing
  bool isScalarSysVal = false;
  bool isPostInterpSysVal = false;  // SV_IsFrontFace, SV_SampleIndex, SV_PrimitiveID, SV_Coverage
};

struct SignatureLayout {
  std::vector<SigField> inputs;
  std::vector<SigField> outputs;
  std::vector<SigField> patchConstants;

  bool hasOutputDepth = false;
  dxbc::OperandType outputDepthType = dxbc::OperandType::OutputDepth;
  bool hasOutputCoverage = false;
  bool hasOutputStencilRef = false;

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
    Mode mode = Mode::Exact,
    const ShaderLayout* resLayout = nullptr);

}  // namespace dxbc2hlsl::analysis
