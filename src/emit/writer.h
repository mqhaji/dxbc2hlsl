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
  LOWEST = 0,
  COMPARE,
  ADD_SUB,
  MUL_DIV,
  UNARY,
  ATOMIC,
};

struct TypedExpr {
  std::string code;
  ValueType type = ValueType::FLOAT32;
  uint8_t lanes = 1;
  bool is_atomic = false;  // doesn't need parens in binary expressions
  bool is_immediate = false;
  uint32_t imm_bits[4] = {};
  ExprPrec prec = ExprPrec::LOWEST;
};

struct EmitContext {
  const dxbc::DecodedShader& shader;
  const analysis::ShaderLayout& layout;
  const analysis::SignatureLayout& sigs;
  const analysis::ShaderTypeAnalysis& types;
  size_t phase_idx = 0;

  std::string body = {};
  int indent = 1;

  // Conditional helper flags (emitted at top only if actually used!)
  bool need_as_float_bits = false;
  bool need_bfi = false;
  bool need_ubfe = false;
  bool need_ibfe = false;
  bool need_umul_hi = false;
  bool need_imul_hi = false;
  bool need_first_bit_hi = false;
  bool need_first_bit_s_hi = false;
  uint32_t precise_mad_counter = 0;
  bool returns_struct = false;
  bool single_return_output = false;
  bool is_main_entry = true;
  bool in_subroutine = false;
  bool has_subroutines = false;

  // Stage-specific flags (GS / HS / DS / IFCE)
  bool use_raw_reg_arrays = false;
  bool in_hull_patch_func = false;
  bool hull_phase_break_on_ret = false;
  bool hull_phase_is_loop = false;
  bool in_interface_body = false;
  Mode mode = Mode::EXACT;
  bool emit_debug_names = true;
  bool emit_comments = false;
  const dxbc::DebugInfo* debug_info = nullptr;
  uint32_t last_emitted_fn_id = 0xFFFFFFFFu;
  std::vector<uint8_t> is_else_if_head = {};                                 // 1 = skip Else, 2 = emit "} else if (...) {"
  std::vector<uint8_t> skip_end_if = {};                                     // 1 = skip inner EndIf collapsed into outer
  std::vector<int32_t> loop_header_break = {};                               // for Op::Loop -> BreakC instIdx (or -1)
  std::vector<uint8_t> skip_inst = {};                                       // 1 = skip BreakC / merged inner If
  std::unordered_map<uint32_t, std::vector<uint32_t>> merged_if_conds = {};  // outer If -> inner If indices
  std::unordered_map<uint32_t, std::string> loop_for_header = {};            // loopIdx -> "[loop] for (...; ...; ...) {"
  std::vector<ValueType> input_reg_types = {};
  std::vector<ValueType> output_reg_types = {};
  std::vector<ValueType> patch_reg_types = {};
  const dxbc::IfceInfo* ifce = nullptr;
  std::unordered_map<uint32_t, uint32_t> iface_array_sizes = {};

  std::string Indent() const;
  void Line(std::string_view text);
  void RawLine(std::string_view text);

  const analysis::PhaseTypeInfo& PhaseTypes() const {
    return types.phases[phase_idx];
  }
};

// Exact formatting helpers
std::string HexU32(uint32_t v);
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
std::string TempLaneExpr(uint32_t reg, StorageBank bank, uint8_t lane);
std::string IdentitySwizzle(uint8_t lane_count);
std::string ReadSigFieldLane(const analysis::SigField& f, uint8_t lane,
                             bool is_output);
bool IsUniformImmBits(const dxbc::Operand& op, uint8_t mask, uint32_t bits);
bool UnwrapNegParen(const std::string& s, std::string& out);
void CompareOpInfo(dxbc::Opcode op, const char*& op_str, ValueType& cmp_type);
std::string WrapParens(const TypedExpr& e);
std::string WrapForPrec(const TypedExpr& e, ExprPrec min_prec, Mode mode);
std::string StripOuterBalancedParens(std::string s, Mode mode);
std::string StripTopLevelNegParens(const std::string& s, Mode mode);
std::string ForceVectorCode(const TypedExpr& e, uint8_t lanes);
uint8_t FirstMaskLane(uint8_t mask);
bool IsSplattedScalarOperand(const dxbc::Operand& op, uint8_t mask,
                             uint8_t& out_lane);
bool ShouldUseUnsignedIntArith(const dxbc::Instruction& inst, uint32_t inst_idx,
                               uint32_t dst_slot, uint32_t src_a_idx,
                               uint32_t src_b_idx, uint8_t mask,
                               EmitContext& ctx,
                               uint32_t src_c_idx = 0xFFFFFFFFu,
                               bool allow_uint_dst_override = false);
bool ShouldUseUnsignedIntCompare(const dxbc::Instruction& inst,
                                 uint32_t inst_idx, uint32_t src_a_idx,
                                 uint32_t src_b_idx, uint8_t mask,
                                 EmitContext& ctx);
bool TryFormatNegatedFloatImmVec(const dxbc::Operand& op, uint8_t mask,
                                 EmitContext& ctx, std::string& out_pos);
std::string FormatMinMaxExpr(const char* fn, const TypedExpr& a,
                             const TypedExpr& b, ValueType type, Mode mode,
                             bool& out_is_atomic);

std::string FormatComparisonPair(const dxbc::Operand& op_a,
                                 const dxbc::Operand& op_b,
                                 const TypedExpr& lhs, const TypedExpr& rhs,
                                 const char* op_str, ValueType cmp_type,
                                 uint8_t mask, const EmitContext& ctx);

bool IsNoOpSelfCopy(const dxbc::Instruction& inst, uint32_t inst_idx,
                    uint32_t src_op_idx, const analysis::PhaseTypeInfo& pt,
                    uint32_t dst_slot = 0);

// Central typed coercion — STRICT NO-OP when expr.type == target!
TypedExpr Coerce(const TypedExpr& expr, ValueType target, EmitContext& ctx,
                 bool safe_float_bits = false);

// Numeric (value-converting) cast only when needed (e.g. float <-> int).
std::string ApplyModifier(const std::string& expr, dxbc::OperandModifier mod,
                          ValueType type, bool is_atomic);

// Central SM 5.1 bounded/unbounded resource array + NonUniformResourceIndex helper
std::string FormatResourceAccess(const std::string& base_name,
                                 const dxbc::Operand& op, uint32_t lower_bound,
                                 uint32_t upper_bound, uint32_t inst_idx,
                                 uint32_t op_idx, EmitContext& ctx);

// Internal helper implemented in writer.cpp, used by writer_write.cpp.
std::string ReadCBufferIndex(const dxbc::Operand& op, uint32_t dim,
                             uint32_t inst_idx, uint32_t op_idx,
                             EmitContext& ctx);

// Central typed operand lowering
TypedExpr ReadOperand(const dxbc::Operand& op, uint8_t dst_mask,
                      ValueType expected, uint32_t inst_idx, uint32_t op_idx,
                      EmitContext& ctx, bool is_scalar_read = false);

TypedExpr ReadOperandLane(const dxbc::Operand& op, uint8_t dst_lane,
                          ValueType expected, uint32_t inst_idx, uint32_t op_idx,
                          EmitContext& ctx);

TypedExpr FormatFusedExpr(uint32_t def_inst_idx, EmitContext& ctx,
                          uint8_t lane_override = 0xFF,
                          ValueType expected_hint = ValueType::UNKNOWN);
TypedExpr FormatFusedVectorExpr(uint32_t def_inst_idx, uint8_t mask,
                                ValueType expected, EmitContext& ctx);
TypedExpr FormatFusedComparison(uint32_t def_inst_idx, EmitContext& ctx);
TypedExpr FormatCollapsedBoolOp(uint32_t inst_idx, EmitContext& ctx);
dxbc::OperandModifier EffectiveOperandModifier(const dxbc::Instruction& inst,
                                               uint32_t inst_idx,
                                               uint32_t op_idx, uint8_t mask,
                                               const EmitContext& ctx);
bool IsEffectiveSplattedScalar(const dxbc::Instruction& inst, uint32_t inst_idx,
                               uint32_t op_idx, uint8_t mask,
                               const EmitContext& ctx, uint8_t& out_lane);

void WriteOperand(const dxbc::Operand& dst, const TypedExpr& rhs,
                  uint32_t inst_idx, uint32_t dst_slot, bool saturate,
                  uint8_t precise_mask, EmitContext& ctx);

void WriteOperandVectorSplitSafe(const dxbc::Operand& dst,
                                 const TypedExpr& rhs, uint32_t inst_idx,
                                 uint32_t dst_slot, bool saturate,
                                 uint8_t precise_mask, EmitContext& ctx);

// Instruction emitters (declared here, defined in ops_*.cpp)
void EmitDecls(EmitContext& ctx, std::string& out);
void EmitResourceDeclsOnly(EmitContext& ctx, std::string& out);
ValueType MinPrecToValueType(dxbc::MinPrecision mp, ValueType fallback);
std::string EmitAluBinaryOp(const dxbc::Instruction& inst, uint32_t inst_idx,
                            const char* op_str, ValueType type, EmitContext& ctx,
                            bool mask_shift = false);
bool TryEmitAluCompoundBinary(const dxbc::Instruction& inst, uint32_t inst_idx,
                              const char* compound_op, const char* plain_op,
                              ValueType type, EmitContext& ctx,
                              bool mask_shift = false,
                              bool commutative = false,
                              uint32_t dst_slot = 0,
                              uint32_t src_a_slot = 1,
                              uint32_t src_b_slot = 2);
bool EmitAluCall1(const dxbc::Instruction& inst, uint32_t inst_idx,
                  const char* fn, ValueType src_type, ValueType dst_type,
                  EmitContext& ctx);
bool EmitAluCall2(const dxbc::Instruction& inst, uint32_t inst_idx,
                  const char* fn, ValueType type, EmitContext& ctx);
bool EmitAluInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                 EmitContext& ctx);
bool EmitCollapsedInst(uint32_t inst_idx, EmitContext& ctx);
bool EmitIntAluInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                    EmitContext& ctx);
bool EmitDoubleInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                    EmitContext& ctx);
bool EmitFlowInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                  EmitContext& ctx);
bool EmitTexInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                 EmitContext& ctx);
bool EmitMemInst(const dxbc::Instruction& inst, uint32_t inst_idx,
                 EmitContext& ctx);
bool EmitSingleInstAll(const dxbc::Instruction& inst, uint32_t inst_idx,
                       EmitContext& ctx, std::string& error);

// Stage-specific & IFCE emitters
bool EmitGeometryShader(EmitContext& ctx, std::string& out_hlsl,
                        std::string& error);
bool EmitDomainShader(EmitContext& ctx, std::string& out_hlsl,
                      std::string& error);
bool EmitHullShader(EmitContext& ctx, std::string& out_hlsl,
                    std::string& error);
bool EmitInterfaceShader(EmitContext& ctx, std::string& out_hlsl,
                         std::string& error);
void EmitGsStreamEmit(uint32_t stream_idx, EmitContext& ctx);
void EmitGsStreamCut(uint32_t stream_idx, EmitContext& ctx);
void EmitTempDecls(EmitContext& ctx, std::string& out, const char* prefix,
                   const char* indent_str);

}  // namespace dxbc2hlsl::emit
