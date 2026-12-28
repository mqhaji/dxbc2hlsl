// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// RDEF constant-buffer and resource-binding parser.

#include "dxbc/tokens.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace dxbc2hlsl::dxbc {

struct ReflectionVarType {
  std::string name;
  std::string typeName;  // RD11 struct/type name (empty when absent)
  uint32_t offset = 0;   // byte offset relative to parent struct (0 for top-level)
  ShaderVarClass varClass = ShaderVarClass::Scalar;
  ShaderVarType varType = ShaderVarType::Float;
  uint16_t rows = 1;
  uint16_t cols = 1;
  uint16_t elements = 0;  // 0 means not an array
  std::vector<ReflectionVarType> members;
};

struct ReflectionVar {
  std::string name;
  uint32_t startOffset = 0;
  uint32_t size = 0;
  uint32_t flags = 0;
  ReflectionVarType type;
  std::vector<uint32_t> defaultValues;
};

struct ReflectionCBuffer {
  std::string name;
  std::vector<ReflectionVar> vars;
  uint32_t sizeInBytes = 0;
  uint32_t flags = 0;
  uint32_t bufferType = 0;  // 0 = cbuffer, 1 = tbuffer, 2 = interface pointers, 3 = resource bind info (SB)
};

struct ReflectionResource {
  std::string name;
  ShaderInputType type = ShaderInputType::CBuffer;
  ReturnType returnType = ReturnType::Float;
  uint32_t dimension = 0;  // D3D_SRV_DIMENSION
  uint32_t numSamples = 0;
  uint32_t bindPoint = 0;  // register slot
  uint32_t bindCount = 1;
  uint32_t flags = 0;
  uint32_t space = 0;    // SM 5.1 only
  uint32_t rangeId = 0;  // SM 5.1 only
  int32_t cbufferIndex = -1;
};

struct ReflectionInfo {
  bool valid = false;
  uint32_t majorVersion = 0;
  uint32_t minorVersion = 0;
  uint32_t compileFlags = 0;
  std::vector<ReflectionCBuffer> cbuffers;
  std::vector<ReflectionResource> resources;
};

// Computes exact byte size of a reflected type (SVT_DOUBLE=8, struct=max(offset+size)).
uint32_t ComputeVarTypeByteSize(const ReflectionVarType& t);

bool ParseRdef(std::span<const uint8_t> chunk, ReflectionInfo& out,
               std::string& error);

}  // namespace dxbc2hlsl::dxbc
