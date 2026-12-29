// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

#include <cstdint>

namespace dxbc2hlsl::dxbc {

constexpr uint32_t MakeFourCC(char a, char b, char c, char d) {
  return static_cast<uint32_t>(static_cast<uint8_t>(a)) | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

inline constexpr uint32_t FOURCC_DXBC = MakeFourCC('D', 'X', 'B', 'C');
inline constexpr uint32_t FOURCC_SHDR = MakeFourCC('S', 'H', 'D', 'R');
inline constexpr uint32_t FOURCC_SHEX = MakeFourCC('S', 'H', 'E', 'X');
inline constexpr uint32_t FOURCC_RDEF = MakeFourCC('R', 'D', 'E', 'F');
inline constexpr uint32_t FOURCC_RD11 = MakeFourCC('R', 'D', '1', '1');
inline constexpr uint32_t FOURCC_ISGN = MakeFourCC('I', 'S', 'G', 'N');
inline constexpr uint32_t FOURCC_ISG1 = MakeFourCC('I', 'S', 'G', '1');
inline constexpr uint32_t FOURCC_OSGN = MakeFourCC('O', 'S', 'G', 'N');
inline constexpr uint32_t FOURCC_OSG1 = MakeFourCC('O', 'S', 'G', '1');
inline constexpr uint32_t FOURCC_OSG5 = MakeFourCC('O', 'S', 'G', '5');
inline constexpr uint32_t FOURCC_PCSG = MakeFourCC('P', 'C', 'S', 'G');
inline constexpr uint32_t FOURCC_PSG1 = MakeFourCC('P', 'S', 'G', '1');
inline constexpr uint32_t FOURCC_STAT = MakeFourCC('S', 'T', 'A', 'T');
inline constexpr uint32_t FOURCC_IFCE = MakeFourCC('I', 'F', 'C', 'E');
inline constexpr uint32_t FOURCC_SPDB = MakeFourCC('S', 'P', 'D', 'B');
inline constexpr uint32_t FOURCC_SDBG = MakeFourCC('S', 'D', 'B', 'G');
inline constexpr uint32_t FOURCC_DXIL = MakeFourCC('D', 'X', 'I', 'L');

enum class ShaderStage : uint16_t {
  PIXEL = 0,
  VERTEX = 1,
  GEOMETRY = 2,
  HULL = 3,
  Domain = 4,  // NOLINT(readability-identifier-naming): Win32 DOMAIN macro
  COMPUTE = 5,
  INVALID = 0xFFFF,
};

enum class Opcode : uint32_t {
  ADD = 0,
  AND,
  BREAK,
  BREAK_C,
  CALL,
  CALL_C,
  CASE,
  CONTINUE,
  CONTINUE_C,
  CUT,
  DEFAULT,
  DERIV_RTX,
  DERIV_RTY,
  DISCARD,
  DIV,
  DP2,
  DP3,
  DP4,
  ELSE,
  EMIT,
  EMIT_THEN_CUT,
  END_IF,
  END_LOOP,
  END_SWITCH,
  EQ,
  EXP,
  FRC,
  FTO_I,
  FTO_U,
  GE,
  I_ADD,
  IF,
  I_EQ,
  I_GE,
  I_LT,
  I_MAD,
  I_MAX,
  I_MIN,
  I_MUL,
  I_NE,
  I_NEG,
  I_SHL,
  I_SHR,
  ITO_F,
  LABEL,
  LD,
  LD_MS,
  LOG,
  LOOP,
  LT,
  MAD,
  MIN,
  MAX,
  CUSTOM_DATA,
  MOV,
  MOV_C,
  MUL,
  NE,
  NOP,
  NOT,
  OR,
  RES_INFO,
  RET,
  RET_C,
  ROUND_NE,
  ROUND_NI,
  ROUND_PI,
  ROUND_Z,
  RSQ,
  SAMPLE,
  SAMPLE_C,
  SAMPLE_C_LZ,
  SAMPLE_L,
  SAMPLE_D,
  SAMPLE_B,
  SQRT,
  SWITCH,
  SIN_COS,
  U_DIV,
  U_LT,
  U_GE,
  U_MUL,
  U_MAD,
  U_MAX,
  U_MIN,
  U_SHR,
  UTO_F,
  XOR,
  DCL_RESOURCE,
  DCL_CONSTANT_BUFFER,
  DCL_SAMPLER,
  DCL_INDEX_RANGE,
  DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY,
  DCL_GS_INPUT_PRIMITIVE,
  DCL_MAX_OUTPUT_VERTEX_COUNT,
  DCL_INPUT,
  DCL_INPUT_SGV,
  DCL_INPUT_SIV,
  DCL_INPUT_PS,
  DCL_INPUT_PS_SGV,
  DCL_INPUT_PS_SIV,
  DCL_OUTPUT,
  DCL_OUTPUT_SGV,
  DCL_OUTPUT_SIV,
  DCL_TEMPS,
  DCL_INDEXABLE_TEMP,
  DCL_GLOBAL_FLAGS,

  RESERVED10,

  // DX 10.1
  LOD,
  GATHER4,
  SAMPLE_POS,
  SAMPLE_INFO,

  RESERVED10_1,

  // DX 11.0
  HS_DECLS,
  HS_CONTROL_POINT_PHASE,
  HS_FORK_PHASE,
  HS_JOIN_PHASE,

  EMIT_STREAM,
  CUT_STREAM,
  EMIT_THEN_CUT_STREAM,
  INTERFACE_CALL,

  BUF_INFO,
  DERIV_RTX_COARSE,
  DERIV_RTX_FINE,
  DERIV_RTY_COARSE,
  DERIV_RTY_FINE,
  GATHER4_C,
  GATHER4_PO,
  GATHER4_PO_C,
  RCP,
  F32TO_F16,
  F16TO_F32,
  U_ADD_C,
  U_SUB_B,
  COUNT_BITS,
  FIRST_BIT_HI,
  FIRST_BIT_LO,
  FIRST_BIT_S_HI,
  U_BFE,
  I_BFE,
  BFI,
  BF_REV,
  SWAP_C,

  DCL_STREAM,
  DCL_FUNCTION_BODY,
  DCL_FUNCTION_TABLE,
  DCL_INTERFACE,

  DCL_INPUT_CONTROL_POINT_COUNT,
  DCL_OUTPUT_CONTROL_POINT_COUNT,
  DCL_TESS_DOMAIN,
  DCL_TESS_PARTITIONING,
  DCL_TESS_OUTPUT_PRIMITIVE,
  DCL_HS_MAX_TESS_FACTOR,
  DCL_HS_FORK_PHASE_INSTANCE_COUNT,
  DCL_HS_JOIN_PHASE_INSTANCE_COUNT,

  DCL_THREAD_GROUP,
  DCL_UAV_TYPED,
  DCL_UAV_RAW,
  DCL_UAV_STRUCTURED,
  DCL_TGSM_RAW,
  DCL_TGSM_STRUCTURED,
  DCL_RESOURCE_RAW,
  DCL_RESOURCE_STRUCTURED,
  LD_UAV_TYPED,
  STORE_UAV_TYPED,
  LD_RAW,
  STORE_RAW,
  LD_STRUCTURED,
  STORE_STRUCTURED,
  ATOMIC_AND,
  ATOMIC_OR,
  ATOMIC_XOR,
  ATOMIC_CMP_STORE,
  ATOMIC_I_ADD,
  ATOMIC_I_MAX,
  ATOMIC_I_MIN,
  ATOMIC_U_MAX,
  ATOMIC_U_MIN,
  IMM_ATOMIC_ALLOC,
  IMM_ATOMIC_CONSUME,
  IMM_ATOMIC_I_ADD,
  IMM_ATOMIC_AND,
  IMM_ATOMIC_OR,
  IMM_ATOMIC_XOR,
  IMM_ATOMIC_EXCH,
  IMM_ATOMIC_CMP_EXCH,
  IMM_ATOMIC_I_MAX,
  IMM_ATOMIC_I_MIN,
  IMM_ATOMIC_U_MAX,
  IMM_ATOMIC_U_MIN,
  SYNC,

  D_ADD,
  D_MAX,
  D_MIN,
  D_MUL,
  D_EQ,
  D_GE,
  D_LT,
  D_NE,
  D_MOV,
  D_MOV_C,
  DTO_F,
  FTO_D,

  EVAL_SNAPPED,
  EVAL_SAMPLE_INDEX,
  EVAL_CENTROID,

  DCL_GS_INSTANCE_COUNT,

  ABORT,
  DEBUG_BREAK,

  RESERVED11,

  // DX 11.1
  D_DIV,
  D_FMA,
  D_RCP,
  MSAD,
  DTO_I,
  DTO_U,
  ITO_D,
  UTO_D,

  RESERVED11_1,

  // DX 11.2 tiled resource status feedback
  GATHER4_S,
  GATHER4_CS,
  GATHER4_PO_S,
  GATHER4_PO_CS,
  LD_S,
  LD_MS_S,
  LD_UAV_TYPED_S,
  LD_RAW_S,
  LD_STRUCTURED_S,
  SAMPLE_LS,
  SAMPLE_C_LZ_S,
  SAMPLE_CL_S,
  SAMPLE_B_CL_S,
  SAMPLE_D_CL_S,
  SAMPLE_C_CL_S,
  CHECK_ACCESS_FULLY_MAPPED,

  COUNT,
};

enum class ExtendedOpcodeType : uint32_t {
  EMPTY = 0,
  SAMPLE_CONTROLS = 1,
  RESOURCE_DIM = 2,
  RESOURCE_RETURN_TYPE = 3,
};

enum class OperandType : uint32_t {
  TEMP = 0,
  INPUT = 1,
  OUTPUT = 2,
  INDEXABLE_TEMP = 3,
  IMMEDIATE32 = 4,
  IMMEDIATE64 = 5,
  SAMPLER = 6,
  RESOURCE = 7,
  CONSTANT_BUFFER = 8,
  IMMEDIATE_CONSTANT_BUFFER = 9,
  LABEL = 10,
  INPUT_PRIMITIVE_ID = 11,
  OUTPUT_DEPTH = 12,
  Null = 13,  // NOLINT(readability-identifier-naming): C NULL macro
  RASTERIZER = 14,
  OUTPUT_COVERAGE_MASK = 15,
  STREAM = 16,
  FUNCTION_BODY = 17,
  FUNCTION_TABLE = 18,
  INTERFACE = 19,
  FUNCTION_INPUT = 20,
  FUNCTION_OUTPUT = 21,
  OUTPUT_CONTROL_POINT_ID = 22,
  INPUT_FORK_INSTANCE_ID = 23,
  INPUT_JOIN_INSTANCE_ID = 24,
  INPUT_CONTROL_POINT = 25,
  OUTPUT_CONTROL_POINT = 26,
  INPUT_PATCH_CONSTANT = 27,
  INPUT_DOMAIN_POINT = 28,
  THIS_POINTER = 29,
  UNORDERED_ACCESS_VIEW = 30,
  THREAD_GROUP_SHARED_MEMORY = 31,
  INPUT_THREAD_ID = 32,
  INPUT_THREAD_GROUP_ID = 33,
  INPUT_THREAD_ID_IN_GROUP = 34,
  INPUT_COVERAGE_MASK = 35,
  INPUT_THREAD_ID_IN_GROUP_FLATTENED = 36,
  INPUT_GS_INSTANCE_ID = 37,
  OUTPUT_DEPTH_GREATER_EQUAL = 38,
  OUTPUT_DEPTH_LESS_EQUAL = 39,
  CYCLE_COUNTER = 40,
  OUTPUT_STENCIL_REF = 41,
  INNER_COVERAGE = 42,
};

enum class OperandNumComponents : uint32_t {
  COMP0 = 0,
  COMP1 = 1,
  COMP4 = 2,
  COMP_N = 3,
};

enum class OperandSelectionMode : uint32_t {
  MASK = 0,
  SWIZZLE = 1,
  SELECT1 = 2,
};

enum class IndexRep : uint32_t {
  IMM32 = 0,
  IMM64 = 1,
  RELATIVE = 2,
  IMM32_PLUS_RELATIVE = 3,
  IMM64_PLUS_RELATIVE = 4,
};

enum class OperandModifier : uint32_t {
  NONE = 0,
  NEG = 1,
  ABS = 2,
  ABS_NEG = 3,
};

enum class ExtendedOperandType : uint32_t {
  EMPTY = 0,
  MODIFIER = 1,
};

enum class MinPrecision : uint32_t {
  DEFAULT = 0,
  FLOAT16 = 1,
  FLOAT2_8 = 2,
  SINT16 = 4,
  UINT16 = 5,
};

enum class ResourceDim : uint32_t {
  UNKNOWN = 0,
  BUFFER = 1,
  TEXTURE1_D = 2,
  TEXTURE2_D = 3,
  TEXTURE2_DMS = 4,
  TEXTURE3_D = 5,
  TEXTURE_CUBE = 6,
  TEXTURE1_D_ARRAY = 7,
  TEXTURE2_D_ARRAY = 8,
  TEXTURE2_DMS_ARRAY = 9,
  TEXTURE_CUBE_ARRAY = 10,
  RAW_BUFFER = 11,
  STRUCTURED_BUFFER = 12,
};

enum class ReturnType : uint32_t {
  UNORM = 1,
  SNORM = 2,
  SINT = 3,
  UINT = 4,
  FLOAT = 5,
  MIXED = 6,
  DOUBLE = 7,
  CONTINUED = 8,
  UNUSED = 9,
};

enum class InterpolationMode : uint32_t {
  UNDEFINED = 0,
  CONSTANT = 1,
  LINEAR = 2,
  LINEAR_CENTROID = 3,
  LINEAR_NO_PERSPECTIVE = 4,
  LINEAR_NO_PERSPECTIVE_CENTROID = 5,
  LINEAR_SAMPLE = 6,
  LINEAR_NO_PERSPECTIVE_SAMPLE = 7,
};

enum class SystemValue : uint32_t {
  UNDEFINED = 0,
  POSITION = 1,
  CLIP_DISTANCE = 2,
  CULL_DISTANCE = 3,
  RENDER_TARGET_ARRAY_INDEX = 4,
  VIEWPORT_ARRAY_INDEX = 5,
  VERTEX_ID = 6,
  PRIMITIVE_ID = 7,
  INSTANCE_ID = 8,
  IS_FRONT_FACE = 9,
  SAMPLE_INDEX = 10,
  FINAL_QUAD_EDGE_TESS_FACTOR = 11,
  FINAL_QUAD_INSIDE_TESS_FACTOR = 12,
  FINAL_TRI_EDGE_TESS_FACTOR = 13,
  FINAL_TRI_INSIDE_TESS_FACTOR = 14,
  FINAL_LINE_DETAIL_TESS_FACTOR = 15,
  FINAL_LINE_DENSITY_TESS_FACTOR = 16,
  TARGET = 64,
  DEPTH = 65,
  COVERAGE = 66,
  DEPTH_GREATER_EQUAL = 67,
  DEPTH_LESS_EQUAL = 68,
  STENCIL_REF = 69,
  INNER_COVERAGE = 70,
};

enum class RegisterComponentType : uint32_t {
  UNKNOWN = 0,
  UINT32 = 1,
  SINT32 = 2,
  FLOAT32 = 3,
};

enum class ShaderInputType : uint32_t {
  C_BUFFER = 0,
  T_BUFFER = 1,
  TEXTURE = 2,
  SAMPLER = 3,
  UAV_RW_TYPED = 4,
  STRUCTURED = 5,
  UAV_RW_STRUCTURED = 6,
  BYTE_ADDRESS = 7,
  UAV_RW_BYTE_ADDRESS = 8,
  UAV_APPEND_STRUCTURED = 9,
  UAV_CONSUME_STRUCTURED = 10,
  UAV_RW_STRUCTURED_WITH_COUNTER = 11,
};

enum class ShaderVarClass : uint16_t {
  SCALAR = 0,
  VECTOR = 1,
  MATRIX_ROWS = 2,
  MATRIX_COLUMNS = 3,
  OBJECT = 4,
  STRUCT = 5,
  INTERFACE_CLASS = 6,
  INTERFACE_POINTER = 7,
};

enum class ShaderVarType : uint16_t {
  VOID = 0,
  BOOL = 1,
  INT = 2,
  FLOAT = 3,
  UINT = 19,
  UINT8 = 20,
  DOUBLE = 39,
  MIN8_FLOAT = 52,
  MIN10_FLOAT = 53,
  MIN16_FLOAT = 54,
  MIN12_INT = 55,
  MIN16_INT = 56,
  MIN16_UINT = 57,
};

enum class ResInfoReturnType : uint32_t {
  FLOAT = 0,
  RCP_FLOAT = 1,
  UINT = 2,
};

enum class SamplerMode : uint32_t {
  DEFAULT = 0,
  COMPARISON = 1,
  MONO = 2,
};

enum class TessDomain : uint32_t {
  UNDEFINED = 0,
  ISOLINE = 1,
  TRI = 2,
  QUAD = 3,
};

enum class TessPartitioning : uint32_t {
  UNDEFINED = 0,
  INTEGER = 1,
  POW2 = 2,
  FRACTIONAL_ODD = 3,
  FRACTIONAL_EVEN = 4,
};

enum class TessOutputPrimitive : uint32_t {
  UNDEFINED = 0,
  POINT = 1,
  LINE = 2,
  TRIANGLE_CW = 3,
  TRIANGLE_CCW = 4,
};

enum class GsPrimitive : uint32_t {
  UNDEFINED = 0,
  POINT = 1,
  LINE = 2,
  TRIANGLE = 3,
  LINE_ADJ = 6,
  TRIANGLE_ADJ = 7,
};

enum class GsPrimitiveTopology : uint32_t {
  UNDEFINED = 0,
  POINT_LIST = 1,
  LINE_LIST = 2,
  LINE_STRIP = 3,
  TRIANGLE_LIST = 4,
  TRIANGLE_STRIP = 5,
  LINE_LIST_ADJ = 10,
  LINE_STRIP_ADJ = 11,
  TRIANGLE_LIST_ADJ = 12,
  TRIANGLE_STRIP_ADJ = 13,
};

enum class CustomDataClass : uint32_t {
  COMMENT = 0,
  DEBUG_INFO = 1,
  OPAQUE = 2,
  DCL_IMMEDIATE_CONSTANT_BUFFER = 3,
  SHADER_MESSAGE = 4,
};

namespace global_flags {
inline constexpr uint32_t REFACTORING_ALLOWED = 1u << 11;
inline constexpr uint32_t ENABLE_DOUBLE_PRECISION = 1u << 12;
inline constexpr uint32_t FORCE_EARLY_DEPTH_STENCIL = 1u << 13;
inline constexpr uint32_t ENABLE_RAW_AND_STRUCTURED_BUFFERS = 1u << 14;
inline constexpr uint32_t SKIP_OPTIMIZATION = 1u << 15;
inline constexpr uint32_t ENABLE_MINIMUM_PRECISION = 1u << 16;
inline constexpr uint32_t ENABLE_DOUBLE_EXTENSIONS = 1u << 17;
inline constexpr uint32_t ENABLE_SHADER_EXTENSIONS = 1u << 18;
}  // namespace global_flags

namespace sync_flags {
inline constexpr uint32_t THREADS_IN_GROUP = 0x0800u;
inline constexpr uint32_t TGSM_MEMORY = 0x1000u;
inline constexpr uint32_t UAV_MEMORY_GROUP = 0x2000u;
inline constexpr uint32_t UAV_MEMORY_GLOBAL = 0x4000u;
}  // namespace sync_flags

// Version token helpers
inline ShaderStage DecodeShaderStage(uint32_t t) {
  return static_cast<ShaderStage>((t >> 16) & 0xFFFFu);
}
inline uint32_t DecodeMajorVersion(uint32_t t) { return (t >> 4) & 0xFu; }
inline uint32_t DecodeMinorVersion(uint32_t t) { return t & 0xFu; }

// Instruction token helpers
inline Opcode DecodeOpcode(uint32_t t) {
  return static_cast<Opcode>(t & 0x7FFu);
}
inline uint32_t DecodeInstLength(uint32_t t) { return (t >> 24) & 0x7Fu; }
inline bool DecodeIsExtended(uint32_t t) { return (t & 0x80000000u) != 0; }
inline bool DecodeSaturate(uint32_t t) { return (t & 0x2000u) != 0; }
inline bool DecodeTestNonZero(uint32_t t) { return (t & 0x40000u) != 0; }
inline uint8_t DecodePreciseMask(uint32_t t) {
  return static_cast<uint8_t>((t >> 19) & 0xFu);
}
inline uint32_t DecodeGlobalFlags(uint32_t t) { return t & 0x00FFF800u; }
inline uint32_t DecodeSyncFlags(uint32_t t) { return t & 0x00007800u; }
inline ResInfoReturnType DecodeResInfoReturnType(uint32_t t) {
  return static_cast<ResInfoReturnType>((t >> 11) & 0x3u);
}
inline InterpolationMode DecodeInterpolationMode(uint32_t t) {
  return static_cast<InterpolationMode>((t >> 11) & 0xFu);
}
inline ResourceDim DecodeResourceDim(uint32_t t) {
  return static_cast<ResourceDim>((t >> 11) & 0x1Fu);
}
inline SamplerMode DecodeSamplerMode(uint32_t t) {
  return static_cast<SamplerMode>((t >> 11) & 0xFu);
}
inline uint32_t DecodeCbAccessPattern(uint32_t t) { return (t >> 11) & 0x1u; }
inline bool DecodeUavGloballyCoherent(uint32_t t) { return (t & 0x10000u) != 0; }
inline bool DecodeUavRov(uint32_t t) { return (t & 0x20000u) != 0; }
inline bool DecodeUavCounter(uint32_t t) { return (t & 0x800000u) != 0; }
inline TessDomain DecodeTessDomain(uint32_t t) {
  return static_cast<TessDomain>((t >> 11) & 0x3u);
}
inline TessPartitioning DecodeTessPartitioning(uint32_t t) {
  return static_cast<TessPartitioning>((t >> 11) & 0x7u);
}
inline TessOutputPrimitive DecodeTessOutputPrimitive(uint32_t t) {
  return static_cast<TessOutputPrimitive>((t >> 11) & 0x7u);
}
inline uint32_t DecodeControlPointCount(uint32_t t) {
  return (t >> 11) & 0x3Fu;
}
inline GsPrimitive DecodeGsInputPrimitive(uint32_t t) {
  return static_cast<GsPrimitive>((t >> 11) & 0x3Fu);
}
inline GsPrimitiveTopology DecodeGsOutputTopology(uint32_t t) {
  return static_cast<GsPrimitiveTopology>((t >> 11) & 0x3Fu);
}
inline CustomDataClass DecodeCustomDataClass(uint32_t t) {
  return static_cast<CustomDataClass>((t >> 11) & 0x1FFFFFu);
}
inline uint32_t DecodeInterfaceTableLength(uint32_t t) { return t & 0xFFFFu; }
inline uint32_t DecodeInterfaceArrayLength(uint32_t t) {
  return (t >> 16) & 0xFFFFu;
}
inline bool DecodeSbHasCounter(uint32_t t) { return (t & 0x800000u) != 0; }
inline uint32_t DecodeRawSampleCount(uint32_t t) { return (t >> 16) & 0x7Fu; }

// Extended opcode helpers
inline ExtendedOpcodeType DecodeExtendedOpcodeType(uint32_t t) {
  return static_cast<ExtendedOpcodeType>(t & 0x3Fu);
}
inline int8_t DecodeSampleOffset(uint32_t coord, uint32_t t) {
  const uint32_t shift = 9u + 4u * (coord & 3u);
  const int8_t v = static_cast<int8_t>(((t >> shift) & 0xFu) << 4);
  return static_cast<int8_t>(v >> 4);
}
inline ResourceDim DecodeExtendedResourceDim(uint32_t t) {
  return static_cast<ResourceDim>((t >> 6) & 0x1Fu);
}
inline ReturnType DecodeExtendedReturnType(uint32_t coord, uint32_t t) {
  return static_cast<ReturnType>((t >> (6u + 4u * (coord & 3u))) & 0xFu);
}
inline ReturnType DecodeResourceReturnType(uint32_t coord, uint32_t t) {
  return static_cast<ReturnType>((t >> (4u * (coord & 3u))) & 0xFu);
}

// Operand token helpers
inline OperandNumComponents DecodeOperandNumComponents(uint32_t t) {
  return static_cast<OperandNumComponents>(t & 0x3u);
}
inline OperandSelectionMode DecodeOperandSelMode(uint32_t t) {
  return static_cast<OperandSelectionMode>((t >> 2) & 0x3u);
}
inline uint8_t DecodeOperandMask(uint32_t t) {
  return static_cast<uint8_t>((t >> 4) & 0xFu);
}
inline uint8_t DecodeOperandSwizzleComp(uint32_t t, uint32_t comp) {
  return static_cast<uint8_t>((t >> (4u + 2u * (comp & 3u))) & 0x3u);
}
inline uint8_t DecodeOperandSelect1(uint32_t t) {
  return static_cast<uint8_t>((t >> 4) & 0x3u);
}
inline OperandType DecodeOperandType(uint32_t t) {
  return static_cast<OperandType>((t >> 12) & 0xFFu);
}
inline uint32_t DecodeOperandIndexDims(uint32_t t) {
  return (t >> 20) & 0x3u;
}
// IMPORTANT: Index representation is 3 bits per dimension (values 0..4)!
inline IndexRep DecodeIndexRep(uint32_t dim, uint32_t t) {
  return static_cast<IndexRep>((t >> (22u + 3u * (dim & 3u))) & 0x7u);
}
inline ExtendedOperandType DecodeExtendedOperandType(uint32_t t) {
  return static_cast<ExtendedOperandType>(t & 0x3Fu);
}
inline OperandModifier DecodeOperandModifier(uint32_t t) {
  return static_cast<OperandModifier>((t >> 6) & 0xFFu);
}
inline MinPrecision DecodeOperandMinPrecision(uint32_t t) {
  return static_cast<MinPrecision>((t >> 14) & 0x7u);
}
inline bool DecodeOperandNonUniform(uint32_t t) {
  return ((t >> 17) & 0x1u) != 0;
}

}  // namespace dxbc2hlsl::dxbc
