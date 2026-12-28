// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// IFCE dynamic shader linkage chunk parser.

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace dxbc2hlsl::dxbc {

struct ClassTypeInfo {
  std::string name;
  uint16_t id = 0;
  uint16_t cbStride = 0;
  uint16_t texture = 0;
  uint16_t sampler = 0;
};

struct ClassInstanceInfo {
  std::string name;
  uint16_t id = 0;
  uint16_t constBuf = 0;
  uint16_t constBufOffset = 0;
  uint16_t texture = 0;
  uint16_t sampler = 0;
};

struct IfceInfo {
  bool valid = false;
  std::vector<ClassTypeInfo> classTypes;
  std::vector<ClassInstanceInfo> classInstances;
  std::unordered_map<uint32_t, uint16_t> tableIdToTypeId;
};

bool ParseIfce(std::span<const uint8_t> chunk, IfceInfo& out,
               std::string& error);

}  // namespace dxbc2hlsl::dxbc
