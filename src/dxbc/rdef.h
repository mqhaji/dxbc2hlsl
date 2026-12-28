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
  std::string type_name;  // RD11 struct/type name (empty when absent)
  uint32_t offset = 0;    // byte offset relative to parent struct (0 for top-level)
  ShaderVarClass var_class = ShaderVarClass::SCALAR;
  ShaderVarType var_type = ShaderVarType::FLOAT;
  uint16_t rows = 1;
  uint16_t cols = 1;
  uint16_t elements = 0;  // 0 means not an array
  std::vector<ReflectionVarType> members;
};

struct ReflectionVar {
  std::string name;
  uint32_t start_offset = 0;
  uint32_t size = 0;
  uint32_t flags = 0;
  ReflectionVarType type;
  std::vector<uint32_t> default_values;
};

struct ReflectionCBuffer {
  std::string name;
  std::vector<ReflectionVar> vars;
  uint32_t size_in_bytes = 0;
  uint32_t flags = 0;
  uint32_t buffer_type = 0;  // 0 = cbuffer, 1 = tbuffer, 2 = interface pointers, 3 = resource bind info (SB)
};

struct ReflectionResource {
  std::string name;
  ShaderInputType type = ShaderInputType::C_BUFFER;
  ReturnType return_type = ReturnType::FLOAT;
  uint32_t dimension = 0;  // D3D_SRV_DIMENSION
  uint32_t num_samples = 0;
  uint32_t bind_point = 0;  // register slot
  uint32_t bind_count = 1;
  uint32_t flags = 0;
  uint32_t space = 0;     // SM 5.1 only
  uint32_t range_id = 0;  // SM 5.1 only
  int32_t cbuffer_index = -1;
};

struct ReflectionInfo {
  bool valid = false;
  uint32_t major_version = 0;
  uint32_t minor_version = 0;
  uint32_t compile_flags = 0;
  std::vector<ReflectionCBuffer> cbuffers;
  std::vector<ReflectionResource> resources;
};

// Computes exact byte size of a reflected type (SVT_DOUBLE=8, struct=max(offset+size)).
uint32_t ComputeVarTypeByteSize(const ReflectionVarType& t);

bool ParseRdef(std::span<const uint8_t> chunk, ReflectionInfo& out,
               std::string& error);

}  // namespace dxbc2hlsl::dxbc
