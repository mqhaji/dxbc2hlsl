// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Unified resource, cbuffer, and SM 5.1 descriptor-array layout.

#include "dxbc/decoder.h"
#include "dxbc/rdef.h"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace dxbc2hlsl::analysis {

enum class ValueType : uint8_t {
  UNKNOWN = 0,
  FLOAT32,
  UINT32,
  SINT32,
  BOOL,
  DOUBLE64,
  MIN16_FLOAT,
  MIN16_INT,
  MIN16_UINT,
};

struct CBufferMemberRef {
  const dxbc::ReflectionVar* var = nullptr;
  const dxbc::ReflectionVarType* type = nullptr;
  std::string expr;  // e.g. "scale", "transforms[0]", "bFlag"
  uint32_t byte_offset = 0;
  ValueType base_type = ValueType::FLOAT32;
  uint16_t rows = 1;
  uint16_t cols = 1;
  uint16_t elements = 0;
  bool is_row_major = false;
  bool is_col_major = false;
  bool is_bool = false;
  bool is_matrix = false;
};

struct NamedCBufferVar {
  std::string name;
  uint32_t start_offset = 0;
  ValueType type = ValueType::FLOAT32;
  uint8_t cols = 1;
  uint16_t array_len = 0;  // 0 = scalar/vector; >0 = T name[arrayLen] (16-byte stride)
};

struct HoistedCBufferStruct {
  std::string type_name;
  std::vector<NamedCBufferVar> fields;
};

struct CBufferDeclItem {
  bool is_struct = false;
  std::string struct_type_name;
  std::string var_name;
  uint32_t start_offset = 0;
  ValueType type = ValueType::FLOAT32;
  uint8_t cols = 1;
  uint16_t array_len = 0;
};

struct CBufferLayout {
  uint32_t range_id = 0;   // register slot in SM4/5, rangeId in SM5.1
  uint32_t bind_slot = 0;  // register(bN)
  uint32_t space = 0;      // spaceN
  uint32_t lower_bound = 0;
  uint32_t upper_bound = 0;
  uint32_t vec4_size = 0;
  std::string name;
  std::string decl_buffer_name;  // cbuffer block name (drops _cb when collision-free)
  const dxbc::ReflectionCBuffer* rdef = nullptr;
  bool use_raw_array = true;  // safe fallback for stripped / heterogeneous dynamic indexing
  bool has_dynamic_index = false;
  bool can_use_named_members = false;
  std::vector<NamedCBufferVar> named_vars;
  std::vector<CBufferDeclItem> decl_items;
  std::vector<uint32_t> bool_offsets;  // byte offsets of bool members (emit raw uint if read as bits)

  const NamedCBufferVar* FindNamedVarAt(uint32_t byte_offset,
                                        uint32_t& out_elem_idx,
                                        uint8_t& out_local_lane) const;
};

struct SrvLayout {
  uint32_t range_id = 0;
  uint32_t bind_slot = 0;
  uint32_t space = 0;
  uint32_t upper_bound = 0;
  std::string name;
  dxbc::ResourceDim dim = dxbc::ResourceDim::UNKNOWN;
  dxbc::ReturnType return_type = dxbc::ReturnType::FLOAT;
  uint32_t sample_count = 0;
  uint32_t stride = 0;
  bool is_structured = false;
  bool is_raw = false;
  bool is_shadow = false;
  std::string elem_type_name;
  const dxbc::ReflectionCBuffer* rdef_struct = nullptr;
};

struct UavLayout {
  uint32_t range_id = 0;
  uint32_t bind_slot = 0;
  uint32_t space = 0;
  uint32_t upper_bound = 0;
  std::string name;
  dxbc::ResourceDim dim = dxbc::ResourceDim::UNKNOWN;
  dxbc::ReturnType return_type = dxbc::ReturnType::FLOAT;
  uint32_t stride = 0;
  bool is_structured = false;
  bool is_raw = false;
  bool has_counter = false;
  bool is_append = false;
  bool is_consume = false;
  bool globally_coherent = false;
  bool is_rov = false;
  bool is_scalar = false;                // true if targeted by Atomic*/ImmAtomic* on typed UAV
  bool has_signed_atomic = false;        // true if targeted by imin/imax atomic
  std::vector<bool> signed_dword_slots;  // per-dword slot for structured UAVs
  std::string elem_type_name;
  const dxbc::ReflectionCBuffer* rdef_struct = nullptr;
};

struct SamplerLayout {
  uint32_t range_id = 0;
  uint32_t bind_slot = 0;
  uint32_t space = 0;
  uint32_t upper_bound = 0;
  std::string name;
  dxbc::SamplerMode mode = dxbc::SamplerMode::DEFAULT;
};

enum class TgsmMode : uint8_t {
  RAW_UINT_ARRAY = 0,
  RAW_SINT_ARRAY,
  RAW_MIXED_STRUCT,
  STRUCT_UINT_ARRAY,
  STRUCT_TYPED_FIELDS,
};

struct TgsmLayout {
  uint32_t reg = 0;
  std::string name;
  bool is_structured = false;
  uint32_t stride = 4;
  uint32_t count = 1;
  bool has_signed_atomic = false;
  bool has_unsigned_min_max = false;
  TgsmMode mode = TgsmMode::RAW_UINT_ARRAY;
  std::vector<bool> signed_dword_slots;
};

struct IndexableTempLayout {
  size_t phase_idx = 0;
  uint32_t reg = 0;
  uint32_t count = 0;
  uint32_t components = 4;
  ValueType storage_type = ValueType::FLOAT32;
};

struct ShaderLayout {
  std::vector<CBufferLayout> cbuffers;
  std::vector<HoistedCBufferStruct> hoisted_c_buffer_structs;
  std::vector<SrvLayout> srvs;
  std::vector<UavLayout> uavs;
  std::vector<SamplerLayout> samplers;
  std::vector<TgsmLayout> tgsm;
  std::vector<IndexableTempLayout> indexable_temps;
  std::array<int32_t, 64> cbuffer_idx;
  std::array<int32_t, 64> srv_idx;
  std::array<int32_t, 64> uav_idx;
  std::array<int32_t, 64> sampler_idx;
  ValueType icb_storage_type = ValueType::FLOAT32;
  ShaderLayout() {
    cbuffer_idx.fill(-1);
    srv_idx.fill(-1);
    uav_idx.fill(-1);
    sampler_idx.fill(-1);
  }
  // Known constant byte offsets for atomic/structured instruction operands.
  // Key = (phaseIdx << 32) | (instIdx << 4) | (opIdx << 2) | (lane & 3)
  std::unordered_map<uint64_t, uint32_t> const_addr_offsets;

  bool TryGetConstAddrOffset(size_t phase_idx, uint32_t inst_idx, uint32_t op_idx,
                             uint8_t lane, uint32_t& out_byte_off) const;

  const CBufferLayout* FindCBuffer(uint32_t range_id) const;
  const SrvLayout* FindSrv(uint32_t range_id) const;
  const UavLayout* FindUav(uint32_t range_id) const;
  const SamplerLayout* FindSampler(uint32_t range_id) const;
  const TgsmLayout* FindTgsm(uint32_t reg) const;
  const IndexableTempLayout* FindIndexableTemp(uint32_t reg,
                                               size_t phase_idx = 0) const;
};

std::string StructTypeNameForResource(bool is_uav, uint32_t range_id);
ValueType ReflectionScalarToValueType(dxbc::ShaderVarType t);
bool IsValidHlslIdentifier(const std::string& name);

// Looks up a reflected struct/cbuffer member covering byteOffset (for static indexing).
bool ResolveCBufferMemberAtByteOffset(const dxbc::ReflectionCBuffer& cb,
                                      uint32_t byte_offset,
                                      CBufferMemberRef& out);

// Internal Stage 2 helpers defined in atomics.cpp / rdef_layout.cpp
void FindBoolOffsetsRecursive(const dxbc::ReflectionVarType& t,
                              uint32_t base_off,
                              std::vector<uint32_t>& out);
void AnalyzeCBufferDynamicIndexingAndNamedMembers(
    const dxbc::DecodedShader& shader, ShaderLayout& layout);
void MarkShadowSamplers(const dxbc::DecodedShader& shader,
                        ShaderLayout& layout);
void AnalyzeUavAndTgsmAtomics(const dxbc::DecodedShader& shader,
                              ShaderLayout& layout);
void AnalyzeIcbAndIndexableTemps(const dxbc::DecodedShader& shader,
                                 ShaderLayout& layout);

ShaderLayout BuildShaderLayout(const dxbc::DecodedShader& shader,
                               const dxbc::ReflectionInfo& rdef);

}  // namespace dxbc2hlsl::analysis
