#pragma once

#include "dxbc/decoder.h"
#include "dxbc2hlsl/dxbc2hlsl.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace dxbc2hlsl::analysis {

struct Cfg;
struct TypeDefRec;
struct TypeUseRec;
struct PhaseTypeInfo;

enum class CollapseKind : uint8_t {
  None = 0,
  Saturate,     // min(max(x, 0.0), 1.0)
  Clamp,        // min(max(x, lo), hi) / imin(imax) / umin(umax)
  Pow,          // exp2(log2(a) * b)
  Lerp,         // mad(w, b - a, a)
  Length,       // sqrt(dpN(v, v))
  Distance,     // sqrt(dpN(a - b, a - b))
  Normalize,    // v * rsqrt(dpN(v, v))
  Step,         // (x >= edge) & 0x3f800000u
  Smoothstep,   // t = sat((x-e0)/(e1-e0)); t*t*(3-2*t)
  Reflect,      // mad(-n, 2*dpN(i, n), i)
  Sign,         // itof(iadd(-(0 < x), (x < 0)))
  Exp,          // exp2(x * 1.44269502)
  Log,          // log2(x) * 0.693147182
  Faceforward,  // movc(dpN(i, ng) >= 0, -n, n)
};

struct CollapsedOperandRef {
  uint32_t instIdx = 0;
  uint8_t opIdx = 0;
  uint8_t readMask = 0xFu;
  bool isScalar = false;
  bool forceNeg = false;
};

struct CollapsedOp {
  CollapseKind kind = CollapseKind::None;
  uint8_t valueType = 0;  // matches analysis::ValueType (1=F32, 2=U32, 3=S32)
  CollapsedOperandRef args[3] = {};
  uint8_t argCount = 0;
  uint32_t consumedInsts[6] = {};
  uint8_t consumedCount = 0;
};

void RunCollapsePass(const dxbc::Phase& phase, const Cfg& cfg,
                     const std::vector<uint32_t>& defIdTable,
                     const std::vector<TypeDefRec>& defs,
                     const std::vector<TypeUseRec>& uses,
                     Mode mode, PhaseTypeInfo& info,
                     std::vector<uint8_t>& outClaimed);

}  // namespace dxbc2hlsl::analysis
