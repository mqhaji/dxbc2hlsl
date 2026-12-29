// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// Multi-instruction HLSL intrinsic collapse descriptors for Mode::Readable.

#include <cstdint>

namespace dxbc2hlsl::analysis {

enum class CollapseKind : uint8_t {
  NONE = 0,
  SATURATE,        // min(max(x, 0.0), 1.0)
  CLAMP,           // min(max(x, lo), hi) / imin(imax) / umin(umax)
  POW,             // exp2(log2(a) * b)
  LERP,            // mad(w, b - a, a)
  LENGTH,          // sqrt(dpN(v, v))
  DISTANCE,        // sqrt(dpN(a - b, a - b))
  NORMALIZE,       // v * rsqrt(dpN(v, v))
  STEP,            // (x >= edge) & 0x3f800000u
  SMOOTHSTEP,      // t = sat((x-e0)/(e1-e0)); t*t*(3-2*t)
  REFLECT,         // mad(-n, 2*dpN(i, n), i)
  SIGN,            // itof(iadd(-(0 < x), (x < 0)))
  EXP,             // exp2(x * 1.44269502)
  LOG,             // log2(x) * 0.693147182
  FACEFORWARD,     // movc(dpN(i, ng) >= 0, -n, n)
  SELECT_ZERO,     // (cmp) ? val : 0.0
  ANY_CMP,         // or across all lanes of a vector cmp
  ALL_CMP,         // and across all lanes of a vector cmp
  BOOL_AND,        // (cmp1 & cmp2) [& 0x3f800000u]
  BOOL_OR,         // (cmp1 | cmp2) [& 0x3f800000u]
  FIRST_BIT_HIGH,  // firstbit_hi/shi + 31 - r + movc -> firstbithigh(x)
};

struct CollapsedOperandRef {
  uint32_t inst_idx = 0;
  uint8_t op_idx = 0;
  uint8_t read_mask = 0xFu;
  bool is_scalar = false;
  bool force_neg = false;
};

struct CollapsedOp {
  CollapseKind kind = CollapseKind::NONE;
  uint8_t value_type = 0;  // matches analysis::ValueType (1=F32, 2=U32, 3=S32)
  uint16_t cmp_opcode = 0;
  uint16_t cmp_opcode2 = 0;
  uint16_t val_opcode = 0;
  bool val_saturate = false;
  bool select_one_float = false;
  CollapsedOperandRef args[4] = {};
  uint8_t arg_count = 0;
  uint32_t consumed_insts[6] = {};
  uint8_t consumed_count = 0;
};

}  // namespace dxbc2hlsl::analysis
