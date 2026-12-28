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
  uint16_t cb_stride = 0;
  uint16_t texture = 0;
  uint16_t sampler = 0;
};

struct ClassInstanceInfo {
  std::string name;
  uint16_t id = 0;
  uint16_t const_buf = 0;
  uint16_t const_buf_offset = 0;
  uint16_t texture = 0;
  uint16_t sampler = 0;
};

struct IfceInfo {
  bool valid = false;
  std::vector<ClassTypeInfo> class_types;
  std::vector<ClassInstanceInfo> class_instances;
  std::unordered_map<uint32_t, uint16_t> table_id_to_type_id;
};

bool ParseIfce(std::span<const uint8_t> chunk, IfceInfo& out,
               std::string& error);

}  // namespace dxbc2hlsl::dxbc
