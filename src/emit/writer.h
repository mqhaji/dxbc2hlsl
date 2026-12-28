// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

// HLSL output buffer and typed operand lowering (ReadOperand/WriteOperand/Coerce).

#include "analysis/resources.h"
#include "analysis/signatures.h"
#include "analysis/types.h"
#include "dxbc/decoder.h"
#include "dxbc/ifce.h"
#include "dxbc/spdb.h"
#include "dxbc2hlsl/dxbc2hlsl.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace dxbc2hlsl::emit {

using analysis::StorageBank;
using analysis::ValueType;

enum class ExprPrec : uint8_t {
  Lowest = 0,
  Compare,
  AddSub,
  MulDiv,
  Unary,
  Atomic,
};

struct TypedExpr {
  std::string code;
  ValueType type = ValueType::Float32;
  uint8_t lanes = 1;
  bool isAtomic = false;  // doesn't need parens in binary expressions
  bool isImmediate = false;
  uint32_t immBits[4] = {};
  bool isBroadcastImm = false;
  ExprPrec prec = ExprPrec::Lowest;
};

struct EmitContext {
  const dxbc::DecodedShader& shader;
  const analysis::ShaderLayout& layout;
  const analysis::SignatureLayout& sigs;
  const analysis::ShaderTypeAnalysis& types;
  size_t phaseIdx = 0;

  std::string body;
  int indent = 1;

  // Conditional helper flags (emitted at top only if actually used!)
  bool needAsFloatBits = false;
  bool needBfi = false;
  bool needUbfe = false;
  bool needIbfe = false;
  bool needUmulHi = false;
  bool needImulHi = false;
  bool needFirstBitHi = false;
  bool needFirstBitSHi = false;
  bool needFirstBitLo = false;
  bool returnsStruct = false;
  bool singleReturnOutput = false;
  bool isMainEntry = true;
  bool inSubroutine = false;
  bool hasSubroutines = false;

  // Stage-specific flags (GS / HS / DS / IFCE)
  bool useRawRegArrays = false;
  bool inHullPatchFunc = false;
  bool hullPhaseBreakOnRet = false;
  bool hullPhaseIsLoop = false;
  bool inInterfaceBody = false;
  Mode mode = Mode::Exact;
  bool emitDebugNames = true;
  bool emitComments = false;
  const dxbc::DebugInfo* debugInfo = nullptr;
  std::vector<uint8_t> isElseIfHead;                                  // 1 = skip Else, 2 = emit "} else if (...) {"
  std::vector<uint8_t> skipEndIf;                                     // 1 = skip inner EndIf collapsed into outer
  std::vector<int32_t> loopHeaderBreak;                               // for Op::Loop -> BreakC instIdx (or -1)
  std::vector<uint8_t> skipInst;                                      // 1 = skip BreakC / merged inner If
  std::unordered_map<uint32_t, std::vector<uint32_t>> mergedIfConds;  // outer If -> inner If indices
  std::unordered_map<uint32_t, std::string> loopForHeader;            // loopIdx -> "[loop] for (...; ...; ...) {"
  std::vector<ValueType> inputRegTypes;
  std::vector<ValueType> outputRegTypes;
  std::vector<ValueType> patchRegTypes;
  const dxbc::IfceInfo* ifce = nullptr;
  std::unordered_map<uint32_t, uint32_t> ifaceArraySizes;
  std::string gsStreamPackFn;  // callback-free inline helper flag via gsEmitStream

  std::string Indent() const;
  void Line(std::string_view text);
  void RawLine(std::string_view text);

  const analysis::PhaseTypeInfo& PhaseTypes() const {
    return types.phases[phaseIdx];
  }
};

// Exact formatting helpers
std::string FormatFloat32(uint32_t bits, EmitContext& ctx);
std::string FormatUint32(uint32_t bits);
std::string FormatSint32(uint32_t bits);
std::string FormatImmediateVec(const uint32_t bits[4], uint8_t lanes,
                               ValueType target, EmitContext& ctx);
char LaneChar(uint8_t lane);
std::string MaskSuffix(uint8_t mask);
uint8_t MaskLaneCount(uint8_t mask);
const char* ScalarTypeName(ValueType t);
const char* OutStructName(dxbc::ShaderStage stage);
std::string VectorTypeName(ValueType t, uint8_t lanes);
ValueType BankToValueType(StorageBank b);
std::string TempName(uint32_t reg, StorageBank bank);
std::string WrapParens(const TypedExpr& e);
std::string WrapForPrec(const TypedExpr& e, ExprPrec minPrec, Mode mode);
std::string StripOuterBalancedParens(std::string s, Mode mode);
std::string StripTopLevelNegParens(const std::string& s, Mode mode);
std::string ForceVectorCode(const TypedExpr& e, uint8_t lanes);
uint8_t FirstMaskLane(uint8_t mask);
bool IsSplattedScalarOperand(const dxbc::Operand& op, uint8_t mask,
                             uint8_t& outLane);
bool ShouldUseUnsignedIntArith(const dxbc::Instruction& inst, uint32_t instIdx,
                               uint32_t dstSlot, uint32_t srcAIdx,
                               uint32_t srcBIdx, uint8_t mask,
                               EmitContext& ctx);

// Central typed coercion — STRICT NO-OP when expr.type == target!
TypedExpr Coerce(const TypedExpr& expr, ValueType target, EmitContext& ctx,
                 bool safeFloatBits = false);

// Numeric (value-converting) cast only when needed (e.g. float <-> int).
std::string ApplyModifier(const std::string& expr, dxbc::OperandModifier mod,
                          ValueType type, bool isAtomic);

// Central SM 5.1 bounded/unbounded resource array + NonUniformResourceIndex helper
std::string FormatResourceAccess(const std::string& baseName,
                                 const dxbc::Operand& op, uint32_t lowerBound,
                                 uint32_t upperBound, uint32_t instIdx,
                                 uint32_t opIdx, EmitContext& ctx);

// Internal helper implemented in writer.cpp, used by writer_write.cpp.
std::string ReadCBufferIndex(const dxbc::Operand& op, uint32_t dim,
                             uint32_t instIdx, uint32_t opIdx,
                             EmitContext& ctx);

// Central typed operand lowering
TypedExpr ReadOperand(const dxbc::Operand& op, uint8_t dstMask,
                      ValueType expected, uint32_t instIdx, uint32_t opIdx,
                      EmitContext& ctx, bool isScalarRead = false);

TypedExpr ReadOperandLane(const dxbc::Operand& op, uint8_t dstLane,
                          ValueType expected, uint32_t instIdx, uint32_t opIdx,
                          EmitContext& ctx);

TypedExpr FormatFusedExpr(uint32_t defInstIdx, EmitContext& ctx);
TypedExpr FormatFusedComparison(uint32_t defInstIdx, EmitContext& ctx);

void WriteOperand(const dxbc::Operand& dst, const TypedExpr& rhs,
                  uint32_t instIdx, uint32_t dstSlot, bool saturate,
                  uint8_t preciseMask, EmitContext& ctx);

void WriteOperandVectorSplitSafe(const dxbc::Operand& dst,
                                 const TypedExpr& rhs, uint32_t instIdx,
                                 uint32_t dstSlot, bool saturate,
                                 uint8_t preciseMask, EmitContext& ctx);

// Instruction emitters (declared here, defined in ops_*.cpp)
void EmitDecls(EmitContext& ctx, std::string& out);
void EmitResourceDeclsOnly(EmitContext& ctx, std::string& out);
ValueType MinPrecToValueType(dxbc::MinPrecision mp, ValueType fallback);
std::string EmitAluBinaryOp(const dxbc::Instruction& inst, uint32_t instIdx,
                            const char* opStr, ValueType type, EmitContext& ctx,
                            bool maskShift = false);
bool TryEmitAluCompoundBinary(const dxbc::Instruction& inst, uint32_t instIdx,
                              const char* compoundOp, const char* plainOp,
                              ValueType type, EmitContext& ctx,
                              bool maskShift = false);
bool EmitAluCall1(const dxbc::Instruction& inst, uint32_t instIdx,
                  const char* fn, ValueType srcType, ValueType dstType,
                  EmitContext& ctx);
bool EmitAluCall2(const dxbc::Instruction& inst, uint32_t instIdx,
                  const char* fn, ValueType type, EmitContext& ctx);
bool EmitAluInst(const dxbc::Instruction& inst, uint32_t instIdx,
                 EmitContext& ctx);
bool EmitCollapsedInst(uint32_t instIdx, EmitContext& ctx);
bool EmitIntAluInst(const dxbc::Instruction& inst, uint32_t instIdx,
                    EmitContext& ctx);
bool EmitDoubleInst(const dxbc::Instruction& inst, uint32_t instIdx,
                    EmitContext& ctx);
bool EmitFlowInst(const dxbc::Instruction& inst, uint32_t instIdx,
                  EmitContext& ctx);
bool EmitTexInst(const dxbc::Instruction& inst, uint32_t instIdx,
                 EmitContext& ctx);
bool EmitMemInst(const dxbc::Instruction& inst, uint32_t instIdx,
                 EmitContext& ctx);
bool EmitSingleInstAll(const dxbc::Instruction& inst, uint32_t instIdx,
                       EmitContext& ctx, std::string& error);

// Stage-specific & IFCE emitters
bool EmitGeometryShader(EmitContext& ctx, std::string& outHlsl,
                        std::string& error);
bool EmitDomainShader(EmitContext& ctx, std::string& outHlsl,
                      std::string& error);
bool EmitHullShader(EmitContext& ctx, std::string& outHlsl,
                    std::string& error);
bool EmitInterfaceShader(EmitContext& ctx, std::string& outHlsl,
                         std::string& error);
void EmitGsStreamEmit(uint32_t streamIdx, EmitContext& ctx);
void EmitGsStreamCut(uint32_t streamIdx, EmitContext& ctx);
void EmitTempDecls(EmitContext& ctx, std::string& out, const char* prefix,
                   const char* indentStr);

}  // namespace dxbc2hlsl::emit
