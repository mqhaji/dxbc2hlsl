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
  Unknown = 0,
  Float32,
  Uint32,
  Sint32,
  Bool,
  Double64,
  Min16Float,
  Min16Int,
  Min16Uint,
};

struct CBufferMemberRef {
  const dxbc::ReflectionVar* var = nullptr;
  const dxbc::ReflectionVarType* type = nullptr;
  std::string expr;  // e.g. "scale", "transforms[0]", "bFlag"
  uint32_t byteOffset = 0;
  ValueType baseType = ValueType::Float32;
  uint16_t rows = 1;
  uint16_t cols = 1;
  uint16_t elements = 0;
  bool isRowMajor = false;
  bool isColMajor = false;
  bool isBool = false;
  bool isMatrix = false;
};

struct NamedCBufferVar {
  std::string name;
  uint32_t startOffset = 0;
  ValueType type = ValueType::Float32;
  uint8_t cols = 1;
  uint16_t arrayLen = 0;  // 0 = scalar/vector; >0 = T name[arrayLen] (16-byte stride)
};

struct HoistedCBufferStruct {
  std::string typeName;
  std::vector<NamedCBufferVar> fields;
};

struct CBufferDeclItem {
  bool isStruct = false;
  std::string structTypeName;
  std::string varName;
  uint32_t startOffset = 0;
  ValueType type = ValueType::Float32;
  uint8_t cols = 1;
  uint16_t arrayLen = 0;
};

struct CBufferLayout {
  uint32_t rangeId = 0;   // register slot in SM4/5, rangeId in SM5.1
  uint32_t bindSlot = 0;  // register(bN)
  uint32_t space = 0;     // spaceN
  uint32_t lowerBound = 0;
  uint32_t upperBound = 0;
  uint32_t vec4Size = 0;
  std::string name;
  std::string declBufferName;  // cbuffer block name (drops _cb when collision-free)
  const dxbc::ReflectionCBuffer* rdef = nullptr;
  bool useRawArray = true;  // safe fallback for stripped / heterogeneous dynamic indexing
  bool hasDynamicIndex = false;
  bool canUseNamedMembers = false;
  std::vector<NamedCBufferVar> namedVars;
  std::vector<CBufferDeclItem> declItems;
  std::vector<uint32_t> boolOffsets;  // byte offsets of bool members (emit raw uint if read as bits)

  const NamedCBufferVar* FindNamedVarAt(uint32_t byteOffset,
                                        uint32_t& outElemIdx,
                                        uint8_t& outLocalLane) const;
};

struct SrvLayout {
  uint32_t rangeId = 0;
  uint32_t bindSlot = 0;
  uint32_t space = 0;
  uint32_t upperBound = 0;
  std::string name;
  dxbc::ResourceDim dim = dxbc::ResourceDim::Unknown;
  dxbc::ReturnType returnType = dxbc::ReturnType::Float;
  uint32_t sampleCount = 0;
  uint32_t stride = 0;
  bool isStructured = false;
  bool isRaw = false;
  bool isShadow = false;
  std::string elemTypeName;
  const dxbc::ReflectionCBuffer* rdefStruct = nullptr;
};

struct UavLayout {
  uint32_t rangeId = 0;
  uint32_t bindSlot = 0;
  uint32_t space = 0;
  uint32_t upperBound = 0;
  std::string name;
  dxbc::ResourceDim dim = dxbc::ResourceDim::Unknown;
  dxbc::ReturnType returnType = dxbc::ReturnType::Float;
  uint32_t stride = 0;
  bool isStructured = false;
  bool isRaw = false;
  bool hasCounter = false;
  bool isAppend = false;
  bool isConsume = false;
  bool globallyCoherent = false;
  bool isRov = false;
  bool isScalar = false;               // true if targeted by Atomic*/ImmAtomic* on typed UAV
  bool hasSignedAtomic = false;        // true if targeted by imin/imax atomic
  std::vector<bool> signedDwordSlots;  // per-dword slot for structured UAVs
  std::string elemTypeName;
  const dxbc::ReflectionCBuffer* rdefStruct = nullptr;
};

struct SamplerLayout {
  uint32_t rangeId = 0;
  uint32_t bindSlot = 0;
  uint32_t space = 0;
  uint32_t upperBound = 0;
  std::string name;
  dxbc::SamplerMode mode = dxbc::SamplerMode::Default;
};

enum class TgsmMode : uint8_t {
  RawUintArray = 0,
  RawSintArray,
  RawMixedStruct,
  StructUintArray,
  StructTypedFields,
};

struct TgsmLayout {
  uint32_t reg = 0;
  std::string name;
  bool isStructured = false;
  uint32_t stride = 4;
  uint32_t count = 1;
  bool hasSignedAtomic = false;
  bool hasUnsignedMinMax = false;
  TgsmMode mode = TgsmMode::RawUintArray;
  std::vector<bool> signedDwordSlots;
};

struct IndexableTempLayout {
  size_t phaseIdx = 0;
  uint32_t reg = 0;
  uint32_t count = 0;
  uint32_t components = 4;
  ValueType storageType = ValueType::Float32;
};

struct ShaderLayout {
  std::vector<CBufferLayout> cbuffers;
  std::vector<HoistedCBufferStruct> hoistedCBufferStructs;
  std::vector<SrvLayout> srvs;
  std::vector<UavLayout> uavs;
  std::vector<SamplerLayout> samplers;
  std::vector<TgsmLayout> tgsm;
  std::vector<IndexableTempLayout> indexableTemps;
  std::array<int32_t, 64> cbufferIdx;
  std::array<int32_t, 64> srvIdx;
  std::array<int32_t, 64> uavIdx;
  std::array<int32_t, 64> samplerIdx;
  ValueType icbStorageType = ValueType::Float32;
  ShaderLayout() {
    cbufferIdx.fill(-1);
    srvIdx.fill(-1);
    uavIdx.fill(-1);
    samplerIdx.fill(-1);
  }
  // Known constant byte offsets for atomic/structured instruction operands.
  // Key = (phaseIdx << 32) | (instIdx << 4) | (opIdx << 2) | (lane & 3)
  std::unordered_map<uint64_t, uint32_t> constAddrOffsets;

  bool TryGetConstAddrOffset(size_t phaseIdx, uint32_t instIdx, uint32_t opIdx,
                             uint8_t lane, uint32_t& outByteOff) const;

  const CBufferLayout* FindCBuffer(uint32_t rangeId) const;
  const SrvLayout* FindSrv(uint32_t rangeId) const;
  const UavLayout* FindUav(uint32_t rangeId) const;
  const SamplerLayout* FindSampler(uint32_t rangeId) const;
  const TgsmLayout* FindTgsm(uint32_t reg) const;
  const IndexableTempLayout* FindIndexableTemp(uint32_t reg,
                                               size_t phaseIdx = 0) const;
};

std::string StructTypeNameForResource(bool isUav, uint32_t rangeId);
ValueType ReflectionScalarToValueType(dxbc::ShaderVarType t);
bool IsValidHlslIdentifier(const std::string& name);

// Looks up a reflected struct/cbuffer member covering byteOffset (for static indexing).
bool ResolveCBufferMemberAtByteOffset(const dxbc::ReflectionCBuffer& cb,
                                      uint32_t byteOffset,
                                      CBufferMemberRef& out);

// Internal Stage 2 helpers defined in atomics.cpp / rdef_layout.cpp
void FindBoolOffsetsRecursive(const dxbc::ReflectionVarType& t,
                              uint32_t baseOff,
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
