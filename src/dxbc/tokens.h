// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

#include <cstdint>

namespace dxbc2hlsl::dxbc {

constexpr uint32_t MakeFourCC(char a, char b, char c, char d) {
  return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
         (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
         (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
         (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

inline constexpr uint32_t kFourCC_DXBC = MakeFourCC('D', 'X', 'B', 'C');
inline constexpr uint32_t kFourCC_SHDR = MakeFourCC('S', 'H', 'D', 'R');
inline constexpr uint32_t kFourCC_SHEX = MakeFourCC('S', 'H', 'E', 'X');
inline constexpr uint32_t kFourCC_RDEF = MakeFourCC('R', 'D', 'E', 'F');
inline constexpr uint32_t kFourCC_RD11 = MakeFourCC('R', 'D', '1', '1');
inline constexpr uint32_t kFourCC_ISGN = MakeFourCC('I', 'S', 'G', 'N');
inline constexpr uint32_t kFourCC_ISG1 = MakeFourCC('I', 'S', 'G', '1');
inline constexpr uint32_t kFourCC_OSGN = MakeFourCC('O', 'S', 'G', 'N');
inline constexpr uint32_t kFourCC_OSG1 = MakeFourCC('O', 'S', 'G', '1');
inline constexpr uint32_t kFourCC_OSG5 = MakeFourCC('O', 'S', 'G', '5');
inline constexpr uint32_t kFourCC_PCSG = MakeFourCC('P', 'C', 'S', 'G');
inline constexpr uint32_t kFourCC_PSG1 = MakeFourCC('P', 'S', 'G', '1');
inline constexpr uint32_t kFourCC_STAT = MakeFourCC('S', 'T', 'A', 'T');
inline constexpr uint32_t kFourCC_IFCE = MakeFourCC('I', 'F', 'C', 'E');
inline constexpr uint32_t kFourCC_SPDB = MakeFourCC('S', 'P', 'D', 'B');
inline constexpr uint32_t kFourCC_SDBG = MakeFourCC('S', 'D', 'B', 'G');

enum class ShaderStage : uint16_t {
  Pixel = 0,
  Vertex = 1,
  Geometry = 2,
  Hull = 3,
  Domain = 4,
  Compute = 5,
  Invalid = 0xFFFF,
};

enum class Opcode : uint32_t {
  Add = 0,
  And,
  Break,
  BreakC,
  Call,
  CallC,
  Case,
  Continue,
  ContinueC,
  Cut,
  Default,
  DerivRtx,
  DerivRty,
  Discard,
  Div,
  Dp2,
  Dp3,
  Dp4,
  Else,
  Emit,
  EmitThenCut,
  EndIf,
  EndLoop,
  EndSwitch,
  Eq,
  Exp,
  Frc,
  FtoI,
  FtoU,
  Ge,
  IAdd,
  If,
  IEq,
  IGe,
  ILt,
  IMad,
  IMax,
  IMin,
  IMul,
  INe,
  INeg,
  IShl,
  IShr,
  ItoF,
  Label,
  Ld,
  LdMs,
  Log,
  Loop,
  Lt,
  Mad,
  Min,
  Max,
  CustomData,
  Mov,
  MovC,
  Mul,
  Ne,
  Nop,
  Not,
  Or,
  ResInfo,
  Ret,
  RetC,
  RoundNe,
  RoundNi,
  RoundPi,
  RoundZ,
  Rsq,
  Sample,
  SampleC,
  SampleCLz,
  SampleL,
  SampleD,
  SampleB,
  Sqrt,
  Switch,
  SinCos,
  UDiv,
  ULt,
  UGe,
  UMul,
  UMad,
  UMax,
  UMin,
  UShr,
  UtoF,
  Xor,
  DclResource,
  DclConstantBuffer,
  DclSampler,
  DclIndexRange,
  DclGsOutputPrimitiveTopology,
  DclGsInputPrimitive,
  DclMaxOutputVertexCount,
  DclInput,
  DclInputSgv,
  DclInputSiv,
  DclInputPs,
  DclInputPsSgv,
  DclInputPsSiv,
  DclOutput,
  DclOutputSgv,
  DclOutputSiv,
  DclTemps,
  DclIndexableTemp,
  DclGlobalFlags,

  Reserved10,

  // DX 10.1
  Lod,
  Gather4,
  SamplePos,
  SampleInfo,

  Reserved10_1,

  // DX 11.0
  HsDecls,
  HsControlPointPhase,
  HsForkPhase,
  HsJoinPhase,

  EmitStream,
  CutStream,
  EmitThenCutStream,
  InterfaceCall,

  BufInfo,
  DerivRtxCoarse,
  DerivRtxFine,
  DerivRtyCoarse,
  DerivRtyFine,
  Gather4C,
  Gather4Po,
  Gather4PoC,
  Rcp,
  F32toF16,
  F16toF32,
  UAddC,
  USubB,
  CountBits,
  FirstBitHi,
  FirstBitLo,
  FirstBitSHi,
  UBfe,
  IBfe,
  Bfi,
  BfRev,
  SwapC,

  DclStream,
  DclFunctionBody,
  DclFunctionTable,
  DclInterface,

  DclInputControlPointCount,
  DclOutputControlPointCount,
  DclTessDomain,
  DclTessPartitioning,
  DclTessOutputPrimitive,
  DclHsMaxTessFactor,
  DclHsForkPhaseInstanceCount,
  DclHsJoinPhaseInstanceCount,

  DclThreadGroup,
  DclUavTyped,
  DclUavRaw,
  DclUavStructured,
  DclTgsmRaw,
  DclTgsmStructured,
  DclResourceRaw,
  DclResourceStructured,
  LdUavTyped,
  StoreUavTyped,
  LdRaw,
  StoreRaw,
  LdStructured,
  StoreStructured,
  AtomicAnd,
  AtomicOr,
  AtomicXor,
  AtomicCmpStore,
  AtomicIAdd,
  AtomicIMax,
  AtomicIMin,
  AtomicUMax,
  AtomicUMin,
  ImmAtomicAlloc,
  ImmAtomicConsume,
  ImmAtomicIAdd,
  ImmAtomicAnd,
  ImmAtomicOr,
  ImmAtomicXor,
  ImmAtomicExch,
  ImmAtomicCmpExch,
  ImmAtomicIMax,
  ImmAtomicIMin,
  ImmAtomicUMax,
  ImmAtomicUMin,
  Sync,

  DAdd,
  DMax,
  DMin,
  DMul,
  DEq,
  DGe,
  DLt,
  DNe,
  DMov,
  DMovC,
  DtoF,
  FtoD,

  EvalSnapped,
  EvalSampleIndex,
  EvalCentroid,

  DclGsInstanceCount,

  Abort,
  DebugBreak,

  Reserved11,

  // DX 11.1
  DDiv,
  DFma,
  DRcp,
  Msad,
  DtoI,
  DtoU,
  ItoD,
  UtoD,

  Reserved11_1,

  // DX 11.2 tiled resource status feedback
  Gather4S,
  Gather4CS,
  Gather4PoS,
  Gather4PoCS,
  LdS,
  LdMsS,
  LdUavTypedS,
  LdRawS,
  LdStructuredS,
  SampleLS,
  SampleCLzS,
  SampleClS,
  SampleBClS,
  SampleDClS,
  SampleCClS,
  CheckAccessFullyMapped,

  Count,
};

enum class ExtendedOpcodeType : uint32_t {
  Empty = 0,
  SampleControls = 1,
  ResourceDim = 2,
  ResourceReturnType = 3,
};

enum class OperandType : uint32_t {
  Temp = 0,
  Input = 1,
  Output = 2,
  IndexableTemp = 3,
  Immediate32 = 4,
  Immediate64 = 5,
  Sampler = 6,
  Resource = 7,
  ConstantBuffer = 8,
  ImmediateConstantBuffer = 9,
  Label = 10,
  InputPrimitiveId = 11,
  OutputDepth = 12,
  Null = 13,
  Rasterizer = 14,
  OutputCoverageMask = 15,
  Stream = 16,
  FunctionBody = 17,
  FunctionTable = 18,
  Interface = 19,
  FunctionInput = 20,
  FunctionOutput = 21,
  OutputControlPointId = 22,
  InputForkInstanceId = 23,
  InputJoinInstanceId = 24,
  InputControlPoint = 25,
  OutputControlPoint = 26,
  InputPatchConstant = 27,
  InputDomainPoint = 28,
  ThisPointer = 29,
  UnorderedAccessView = 30,
  ThreadGroupSharedMemory = 31,
  InputThreadId = 32,
  InputThreadGroupId = 33,
  InputThreadIdInGroup = 34,
  InputCoverageMask = 35,
  InputThreadIdInGroupFlattened = 36,
  InputGsInstanceId = 37,
  OutputDepthGreaterEqual = 38,
  OutputDepthLessEqual = 39,
  CycleCounter = 40,
  OutputStencilRef = 41,
  InnerCoverage = 42,
};

enum class OperandNumComponents : uint32_t {
  Comp0 = 0,
  Comp1 = 1,
  Comp4 = 2,
  CompN = 3,
};

enum class OperandSelectionMode : uint32_t {
  Mask = 0,
  Swizzle = 1,
  Select1 = 2,
};

enum class IndexRep : uint32_t {
  Imm32 = 0,
  Imm64 = 1,
  Relative = 2,
  Imm32PlusRelative = 3,
  Imm64PlusRelative = 4,
};

enum class OperandModifier : uint32_t {
  None = 0,
  Neg = 1,
  Abs = 2,
  AbsNeg = 3,
};

enum class ExtendedOperandType : uint32_t {
  Empty = 0,
  Modifier = 1,
};

enum class MinPrecision : uint32_t {
  Default = 0,
  Float16 = 1,
  Float2_8 = 2,
  Sint16 = 4,
  Uint16 = 5,
};

enum class ResourceDim : uint32_t {
  Unknown = 0,
  Buffer = 1,
  Texture1D = 2,
  Texture2D = 3,
  Texture2DMS = 4,
  Texture3D = 5,
  TextureCube = 6,
  Texture1DArray = 7,
  Texture2DArray = 8,
  Texture2DMSArray = 9,
  TextureCubeArray = 10,
  RawBuffer = 11,
  StructuredBuffer = 12,
};

enum class ReturnType : uint32_t {
  Unorm = 1,
  Snorm = 2,
  Sint = 3,
  Uint = 4,
  Float = 5,
  Mixed = 6,
  Double = 7,
  Continued = 8,
  Unused = 9,
};

enum class InterpolationMode : uint32_t {
  Undefined = 0,
  Constant = 1,
  Linear = 2,
  LinearCentroid = 3,
  LinearNoPerspective = 4,
  LinearNoPerspectiveCentroid = 5,
  LinearSample = 6,
  LinearNoPerspectiveSample = 7,
};

enum class SystemValue : uint32_t {
  Undefined = 0,
  Position = 1,
  ClipDistance = 2,
  CullDistance = 3,
  RenderTargetArrayIndex = 4,
  ViewportArrayIndex = 5,
  VertexId = 6,
  PrimitiveId = 7,
  InstanceId = 8,
  IsFrontFace = 9,
  SampleIndex = 10,
  FinalQuadEdgeTessFactor = 11,
  FinalQuadInsideTessFactor = 12,
  FinalTriEdgeTessFactor = 13,
  FinalTriInsideTessFactor = 14,
  FinalLineDetailTessFactor = 15,
  FinalLineDensityTessFactor = 16,
  Target = 64,
  Depth = 65,
  Coverage = 66,
  DepthGreaterEqual = 67,
  DepthLessEqual = 68,
  StencilRef = 69,
  InnerCoverage = 70,
};

enum class RegisterComponentType : uint32_t {
  Unknown = 0,
  Uint32 = 1,
  Sint32 = 2,
  Float32 = 3,
};

enum class ShaderInputType : uint32_t {
  CBuffer = 0,
  TBuffer = 1,
  Texture = 2,
  Sampler = 3,
  UavRWTyped = 4,
  Structured = 5,
  UavRWStructured = 6,
  ByteAddress = 7,
  UavRWByteAddress = 8,
  UavAppendStructured = 9,
  UavConsumeStructured = 10,
  UavRWStructuredWithCounter = 11,
};

enum class ShaderVarClass : uint16_t {
  Scalar = 0,
  Vector = 1,
  MatrixRows = 2,
  MatrixColumns = 3,
  Object = 4,
  Struct = 5,
  InterfaceClass = 6,
  InterfacePointer = 7,
};

enum class ShaderVarType : uint16_t {
  Void = 0,
  Bool = 1,
  Int = 2,
  Float = 3,
  Uint = 19,
  Uint8 = 20,
  Double = 39,
  Min8Float = 52,
  Min10Float = 53,
  Min16Float = 54,
  Min12Int = 55,
  Min16Int = 56,
  Min16Uint = 57,
};

enum class ResInfoReturnType : uint32_t {
  Float = 0,
  RcpFloat = 1,
  Uint = 2,
};

enum class SamplerMode : uint32_t {
  Default = 0,
  Comparison = 1,
  Mono = 2,
};

enum class TessDomain : uint32_t {
  Undefined = 0,
  Isoline = 1,
  Tri = 2,
  Quad = 3,
};

enum class TessPartitioning : uint32_t {
  Undefined = 0,
  Integer = 1,
  Pow2 = 2,
  FractionalOdd = 3,
  FractionalEven = 4,
};

enum class TessOutputPrimitive : uint32_t {
  Undefined = 0,
  Point = 1,
  Line = 2,
  TriangleCw = 3,
  TriangleCcw = 4,
};

enum class GsPrimitive : uint32_t {
  Undefined = 0,
  Point = 1,
  Line = 2,
  Triangle = 3,
  LineAdj = 6,
  TriangleAdj = 7,
};

enum class GsPrimitiveTopology : uint32_t {
  Undefined = 0,
  PointList = 1,
  LineList = 2,
  LineStrip = 3,
  TriangleList = 4,
  TriangleStrip = 5,
  LineListAdj = 10,
  LineStripAdj = 11,
  TriangleListAdj = 12,
  TriangleStripAdj = 13,
};

enum class CustomDataClass : uint32_t {
  Comment = 0,
  DebugInfo = 1,
  Opaque = 2,
  DclImmediateConstantBuffer = 3,
  ShaderMessage = 4,
};

namespace GlobalFlags {
inline constexpr uint32_t kRefactoringAllowed = 1u << 11;
inline constexpr uint32_t kEnableDoublePrecision = 1u << 12;
inline constexpr uint32_t kForceEarlyDepthStencil = 1u << 13;
inline constexpr uint32_t kEnableRawAndStructuredBuffers = 1u << 14;
inline constexpr uint32_t kSkipOptimization = 1u << 15;
inline constexpr uint32_t kEnableMinimumPrecision = 1u << 16;
inline constexpr uint32_t kEnableDoubleExtensions = 1u << 17;
inline constexpr uint32_t kEnableShaderExtensions = 1u << 18;
}  // namespace GlobalFlags

namespace SyncFlags {
inline constexpr uint32_t kThreadsInGroup = 0x0800u;
inline constexpr uint32_t kTgsmMemory = 0x1000u;
inline constexpr uint32_t kUavMemoryGroup = 0x2000u;
inline constexpr uint32_t kUavMemoryGlobal = 0x4000u;
}  // namespace SyncFlags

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
