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
  IndexRep rep = IndexRep::Imm32;
  uint64_t imm = 0;
  int32_t relOperandIdx = -1;  // index into DecodedShader::relativeOperands
};

struct Operand {
  OperandType type = OperandType::Null;
  uint8_t numComponents = 0;  // 0, 1, or 4
  OperandSelectionMode selMode = OperandSelectionMode::Mask;
  uint8_t writeMask = 0;      // 4-bit mask for Mask mode
  uint8_t swizzle[4] = {0, 1, 2, 3};
  OperandModifier modifier = OperandModifier::None;
  MinPrecision minPrecision = MinPrecision::Default;
  bool nonUniform = false;
  uint8_t indexDims = 0;
  OperandIndex indices[3] = {};
  uint32_t imm32[4] = {};
  uint64_t imm64[2] = {};
  SystemValue specialName = SystemValue::Undefined;

  uint32_t Reg() const {
    return indexDims > 0 ? static_cast<uint32_t>(indices[0].imm) : 0u;
  }
  uint8_t ActiveLaneCount() const {
    if (numComponents == 1) return 1;
    if (selMode == OperandSelectionMode::Select1) return 1;
    if (selMode == OperandSelectionMode::Mask) {
      uint8_t n = 0;
      for (int i = 0; i < 4; ++i) n += static_cast<uint8_t>((writeMask >> i) & 1u);
      return n;
    }
    return 4;
  }
  uint8_t SourceLane(uint8_t dstLane) const {
    if (numComponents == 1) return 0;
    if (selMode == OperandSelectionMode::Select1) return swizzle[0];
    if (selMode == OperandSelectionMode::Swizzle) return swizzle[dstLane & 3u];
    return dstLane & 3u;
  }
};

struct Declaration {
  Opcode opcode = Opcode::Nop;
  uint32_t rawToken = 0;
  uint32_t numOperands = 0;
  Operand operands[2] = {};

  uint32_t globalFlags = 0;
  uint32_t tempCount = 0;
  uint32_t indexRange = 0;
  uint32_t space = 0;
  uint32_t upperBound = 0;  // 0xFFFFFFFF = unbounded array
  uint32_t cbVec4Size = 0;
  uint32_t cbAccessPattern = 0;

  ResourceDim resourceDim = ResourceDim::Unknown;
  ReturnType returnType[4] = {ReturnType::Float, ReturnType::Float,
                              ReturnType::Float, ReturnType::Float};
  uint32_t sampleCount = 0;
  SamplerMode samplerMode = SamplerMode::Default;

  bool uavGloballyCoherent = false;
  bool uavRov = false;
  bool uavHasCounter = false;
  uint32_t stride = 0;
  uint32_t elemCount = 0;

  InterpolationMode interpolation = InterpolationMode::Undefined;
  SystemValue specialName = SystemValue::Undefined;

  uint32_t threadGroupSize[3] = {1, 1, 1};
  uint32_t indexableTempReg = 0;
  uint32_t indexableTempCount = 0;
  uint32_t indexableTempComponents = 4;

  GsPrimitive gsInputPrim = GsPrimitive::Undefined;
  GsPrimitiveTopology gsOutputTopo = GsPrimitiveTopology::Undefined;
  uint32_t gsMaxVertexCount = 0;
  uint32_t gsInstanceCount = 1;

  TessDomain tessDomain = TessDomain::Undefined;
  TessPartitioning tessPartitioning = TessPartitioning::Undefined;
  TessOutputPrimitive tessOutputPrim = TessOutputPrimitive::Undefined;
  uint32_t controlPointCount = 0;
  float maxTessFactor = 0.0f;
  uint32_t hsInstanceCount = 1;

  uint32_t funcBodyId = 0;
  uint32_t funcTableId = 0;
  std::vector<uint32_t> tableEntries;
  uint32_t interfaceId = 0;
  uint32_t interfaceTableLength = 0;
  uint32_t interfaceArrayLength = 1;
};

struct Instruction {
  Opcode opcode = Opcode::Nop;
  uint32_t rawToken = 0;
  bool saturate = false;
  bool testNonZero = false;
  uint8_t preciseMask = 0;
  uint32_t syncFlags = 0;
  ResInfoReturnType resInfoReturn = ResInfoReturnType::Float;
  bool hasSampleOffset = false;
  int8_t sampleOffset[3] = {0, 0, 0};
  ResourceDim extResDim = ResourceDim::Unknown;
  ReturnType extReturnType[4] = {ReturnType::Float, ReturnType::Float,
                                 ReturnType::Float, ReturnType::Float};
  uint32_t funcIndex = 0;  // for interface_call
  uint8_t numOperands = 0;
  std::array<Operand, 8> operands = {};
};

enum class PhaseKind : uint8_t {
  Main = 0,
  HsDecls,
  HsControlPoint,
  HsFork,
  HsJoin,
};

struct Phase {
  PhaseKind kind = PhaseKind::Main;
  uint32_t instanceCount = 1;
  uint32_t tempCount = 0;
  std::vector<Declaration> decls;
  std::vector<Instruction> insts;
};

struct DecodedShader {
  ShaderStage stage = ShaderStage::Invalid;
  uint32_t major = 0;
  uint32_t minor = 0;
  uint32_t globalFlags = 0;
  uint32_t tempCount = 0;
  uint32_t threadGroupSize[3] = {1, 1, 1};
  std::vector<std::array<uint32_t, 4>> icb;
  std::vector<Operand> relativeOperands;
  std::vector<Phase> phases;

  bool IsSm51() const { return major == 5 && minor == 1; }
  std::string ProfileString() const;
};

bool DecodeShader(std::span<const uint8_t> shdrChunk, DecodedShader& out,
                  std::string& error);

}  // namespace dxbc2hlsl::dxbc
