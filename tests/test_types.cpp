// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "test_common.h"

void TestLiveRangeSplittingAndNoOpCoerce() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (is_src) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto make_imm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // Live range 1: r0.x = 1.5f; r1.x = r0.x + 2.0f;  (pure Float32)
  dxbc::Instruction i0;
  i0.opcode = dxbc::Opcode::Mov;
  i0.numOperands = 2;
  i0.operands[0] = make_temp(0, 1);
  i0.operands[1] = make_imm(0x3FC00000u);  // 1.5f
  phase.insts.push_back(i0);

  dxbc::Instruction i1;
  i1.opcode = dxbc::Opcode::Add;
  i1.numOperands = 3;
  i1.operands[0] = make_temp(1, 1);
  i1.operands[1] = make_temp(0, 0, true, 0);
  i1.operands[2] = make_imm(0x40000000u);  // 2.0f
  phase.insts.push_back(i1);

  // Live range 2: r0.x = 1u (subnormal bit pattern); r1.y = r0.x ^ 3u;  (pure Uint32!)
  dxbc::Instruction i2;
  i2.opcode = dxbc::Opcode::Mov;
  i2.numOperands = 2;
  i2.operands[0] = make_temp(0, 1);
  i2.operands[1] = make_imm(1u);
  phase.insts.push_back(i2);

  dxbc::Instruction i3;
  i3.opcode = dxbc::Opcode::Xor;
  i3.numOperands = 3;
  i3.operands[0] = make_temp(1, 2);
  i3.operands[1] = make_temp(0, 0, true, 0);
  i3.operands[2] = make_imm(3u);
  phase.insts.push_back(i3);

  shader.phases.push_back(phase);
  analysis::ShaderLayout layout;
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  CHECK(types.phases.size() == 1);
  const auto& pt = types.phases[0];
  CHECK(pt.GetDefBank(0, 0, 0) == analysis::StorageBank::Float32);
  CHECK(pt.GetUseBank(1, 1, 0) == analysis::StorageBank::Float32);
  CHECK(pt.GetDefBank(2, 0, 0) == analysis::StorageBank::Uint32);
  CHECK(pt.GetUseBank(3, 1, 0) == analysis::StorageBank::Uint32);

  // Verify Coerce is a strict no-op when expr.type == target
  emit::EmitContext ctx{shader, layout, sigs, types};
  emit::TypedExpr fe;
  fe.code = "r0.x";
  fe.type = analysis::ValueType::Float32;
  fe.lanes = 1;
  fe.isAtomic = true;
  const auto fe2 = emit::Coerce(fe, analysis::ValueType::Float32, ctx);
  CHECK(fe2.code == "r0.x");
  CHECK(!ctx.needAsFloatBits);
}

void TestDoubleStructSizing() {
  using namespace dxbc2hlsl::dxbc;
  ReflectionVarType s;
  s.varClass = ShaderVarClass::Struct;
  ReflectionVarType a;
  a.name = "a";
  a.offset = 0;
  a.varClass = ShaderVarClass::Scalar;
  a.varType = ShaderVarType::Float;
  ReflectionVarType d;
  d.name = "d";
  d.offset = 8;  // padded offset!
  d.varClass = ShaderVarClass::Scalar;
  d.varType = ShaderVarType::Double;
  s.members = {a, d};
  CHECK(ComputeVarTypeByteSize(s) == 16);  // max(0+4, 8+8) = 16, NOT 4+8=12
}

void TestAtomicUavAndTgsmLayout() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;

  dxbc::Phase phase;
  // dcl_uav_typed u0, 2d, uint
  dxbc::Declaration du;
  du.opcode = dxbc::Opcode::DclUavTyped;
  du.resourceDim = dxbc::ResourceDim::Texture2D;
  du.returnType[0] = dxbc::ReturnType::Uint;
  du.numOperands = 1;
  du.operands[0].type = dxbc::OperandType::UnorderedAccessView;
  du.operands[0].indexDims = 1;
  du.operands[0].indices[0].imm = 0;
  phase.decls.push_back(du);

  // dcl_tgsm_raw g0, 8 (2 dwords)
  dxbc::Declaration dg;
  dg.opcode = dxbc::Opcode::DclTgsmRaw;
  dg.stride = 4;
  dg.elemCount = 2;
  dg.numOperands = 1;
  dg.operands[0].type = dxbc::OperandType::ThreadGroupSharedMemory;
  dg.operands[0].indexDims = 1;
  dg.operands[0].indices[0].imm = 0;
  phase.decls.push_back(dg);

  // atomic_iadd u0, addr, val -> marks u0 scalar!
  dxbc::Instruction ia;
  ia.opcode = dxbc::Opcode::AtomicIAdd;
  ia.numOperands = 3;
  ia.operands[0] = du.operands[0];
  phase.insts.push_back(ia);

  // atomic_imin g0, l(0), val -> marks slot 0 signed
  dxbc::Instruction ig0;
  ig0.opcode = dxbc::Opcode::AtomicIMin;
  ig0.numOperands = 3;
  ig0.operands[0] = dg.operands[0];
  ig0.operands[1].type = dxbc::OperandType::Immediate32;
  ig0.operands[1].numComponents = 1;
  ig0.operands[1].imm32[0] = 0;
  phase.insts.push_back(ig0);

  // atomic_umax g0, l(4), val -> marks mixed struct!
  dxbc::Instruction ig1;
  ig1.opcode = dxbc::Opcode::AtomicUMax;
  ig1.numOperands = 3;
  ig1.operands[0] = dg.operands[0];
  ig1.operands[1].type = dxbc::OperandType::Immediate32;
  ig1.operands[1].numComponents = 1;
  ig1.operands[1].imm32[0] = 4;
  phase.insts.push_back(ig1);

  shader.phases.push_back(phase);
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto* u0 = layout.FindUav(0);
  CHECK(u0 != nullptr && u0->isScalar);
  const auto* g0 = layout.FindTgsm(0);
  CHECK(g0 != nullptr && g0->mode == analysis::TgsmMode::RawMixedStruct);
  CHECK(g0 != nullptr && g0->signedDwordSlots.size() == 2 && g0->signedDwordSlots[0] && !g0->signedDwordSlots[1]);
}

void TestSm51ResourceAccessAndMin16() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Pixel;
  shader.major = 5;
  shader.minor = 1;
  shader.tempCount = 1;

  dxbc::Phase phase;
  phase.tempCount = 1;
  // min16float add: r0.x = r0.x + r0.x
  dxbc::Instruction add;
  add.opcode = dxbc::Opcode::Add;
  add.numOperands = 3;
  add.operands[0].type = dxbc::OperandType::Temp;
  add.operands[0].numComponents = 4;
  add.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  add.operands[0].writeMask = 1;
  add.operands[0].indexDims = 1;
  add.operands[0].indices[0].imm = 0;
  add.operands[0].minPrecision = dxbc::MinPrecision::Float16;
  add.operands[1] = add.operands[0];
  add.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  add.operands[2] = add.operands[1];
  phase.insts.push_back(add);
  shader.phases.push_back(phase);

  analysis::ShaderLayout layout;
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  CHECK(types.phases[0].GetDefBank(0, 0, 0) == analysis::StorageBank::Min16Float);

  emit::EmitContext ctx{shader, layout, sigs, types};
  dxbc::Operand res_op;
  res_op.type = dxbc::OperandType::Resource;
  res_op.indexDims = 2;
  res_op.indices[0].imm = 0;
  res_op.indices[1].rep = dxbc::IndexRep::Imm32;
  res_op.indices[1].imm = 7;  // lowerBound = 5 -> array index 2u
  res_op.nonUniform = true;
  const std::string acc =
      emit::FormatResourceAccess("texArr", res_op, 5, 12, 0, 0, ctx);
  CHECK(acc == "texArr[NonUniformResourceIndex(2u)]");
}

void TestSeparatePatchConstantsAndDoubleCmp() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Domain;
  shader.major = 5;
  shader.minor = 0;

  std::vector<dxbc::SignatureElement> pcsg;
  dxbc::SignatureElement e0;
  e0.semanticName = "SV_TessFactor";
  e0.semanticIndex = 0;
  e0.systemValue = dxbc::SystemValue::FinalTriEdgeTessFactor;
  e0.componentType = dxbc::RegisterComponentType::Float32;
  e0.reg = 0;
  e0.mask = 1;
  pcsg.push_back(e0);

  dxbc::SignatureElement u0;
  u0.semanticName = "EXTRA";
  u0.semanticIndex = 0;
  u0.systemValue = dxbc::SystemValue::Undefined;
  u0.componentType = dxbc::RegisterComponentType::Float32;
  u0.reg = 4;
  u0.mask = 1;
  pcsg.push_back(u0);

  const auto sigs = analysis::BuildSignatureLayout(shader, {}, {}, pcsg);
  CHECK(sigs.patchConstants.size() == 2);
  CHECK(sigs.patchConstants[1].isArray1);  // separated so it won't pack into reg 0!

  // Verify empty IFCE parses cleanly
  dxbc::IfceInfo ifce;
  std::string err;
  CHECK(dxbc::ParseIfce({}, ifce, err));
}

void TestCaseInsensitiveSemantics() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Pixel;
  shader.major = 5;
  shader.minor = 1;

  std::vector<dxbc::SignatureElement> isgn;
  dxbc::SignatureElement pos;
  pos.semanticName = "SV_POSITION";
  pos.semanticIndex = 0;
  pos.systemValue = dxbc::SystemValue::Position;
  pos.componentType = dxbc::RegisterComponentType::Float32;
  pos.reg = 0;
  pos.mask = 0xF;
  isgn.push_back(pos);

  dxbc::SignatureElement ff;
  ff.semanticName = "SV_ISFRONTFACE";
  ff.semanticIndex = 0;
  ff.systemValue = dxbc::SystemValue::IsFrontFace;
  ff.componentType = dxbc::RegisterComponentType::Uint32;
  ff.reg = 1;
  ff.mask = 1;
  isgn.push_back(ff);

  std::vector<dxbc::SignatureElement> osgn;
  dxbc::SignatureElement rt0;
  rt0.semanticName = "SV_TARGET";
  rt0.semanticIndex = 0;
  rt0.systemValue = dxbc::SystemValue::Target;
  rt0.componentType = dxbc::RegisterComponentType::Float32;
  rt0.reg = 0;
  rt0.mask = 0xF;
  osgn.push_back(rt0);

  dxbc::SignatureElement rt1 = rt0;
  rt1.semanticIndex = 1;
  rt1.reg = 1;
  osgn.push_back(rt1);

  dxbc::SignatureElement dep;
  dep.semanticName = "SV_DEPTH";
  dep.semanticIndex = 0;
  dep.systemValue = dxbc::SystemValue::Depth;
  dep.componentType = dxbc::RegisterComponentType::Float32;
  dep.reg = 0xFFFFFFFFu;
  dep.mask = 1;
  osgn.push_back(dep);

  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, osgn, {});
  CHECK(sigs.inputs.size() == 2);
  CHECK(sigs.inputs[0].semantic == "SV_POSITION");
  CHECK(sigs.inputs[1].isScalarSysVal && sigs.inputs[1].isPostInterpSysVal);
  CHECK(sigs.outputs.size() == 3);
  CHECK(sigs.outputs[0].semantic == "SV_TARGET0");
  CHECK(sigs.outputs[1].semantic == "SV_TARGET1");
  CHECK(sigs.hasOutputDepth && sigs.outputs[2].fieldName == "oDepth");
}

void TestBitsetReachingDefsLoop() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (is_src) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto make_imm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // r0.x = 1.0f (def 0, float)
  dxbc::Instruction i0;
  i0.opcode = dxbc::Opcode::Mov;
  i0.numOperands = 2;
  i0.operands[0] = make_temp(0, 1);
  i0.operands[1] = make_imm(0x3F800000u);
  phase.insts.push_back(i0);
  // loop
  dxbc::Instruction lp;
  lp.opcode = dxbc::Opcode::Loop;
  phase.insts.push_back(lp);
  // r1.x = r0.x + 1.0f (upward-exposed use of r0.x: reaches def 0 and def 1 -> Float32!)
  dxbc::Instruction i2;
  i2.opcode = dxbc::Opcode::Add;
  i2.numOperands = 3;
  i2.operands[0] = make_temp(1, 1);
  i2.operands[1] = make_temp(0, 0, true, 0);
  i2.operands[2] = make_imm(0x3F800000u);
  phase.insts.push_back(i2);
  // r0.x = r1.x * 2.0f (def 1, float)
  dxbc::Instruction i3;
  i3.opcode = dxbc::Opcode::Mul;
  i3.numOperands = 3;
  i3.operands[0] = make_temp(0, 1);
  i3.operands[1] = make_temp(1, 0, true, 0);
  i3.operands[2] = make_imm(0x40000000u);
  phase.insts.push_back(i3);
  // break
  dxbc::Instruction br;
  br.opcode = dxbc::Opcode::Break;
  phase.insts.push_back(br);
  // endloop
  dxbc::Instruction el;
  el.opcode = dxbc::Opcode::EndLoop;
  phase.insts.push_back(el);
  // Separate live range after loop: r0.x = 5u; r1.y = r0.x & 3u (Uint32!)
  dxbc::Instruction i6;
  i6.opcode = dxbc::Opcode::Mov;
  i6.numOperands = 2;
  i6.operands[0] = make_temp(0, 1);
  i6.operands[1] = make_imm(5u);
  phase.insts.push_back(i6);
  dxbc::Instruction i7;
  i7.opcode = dxbc::Opcode::And;
  i7.numOperands = 3;
  i7.operands[0] = make_temp(1, 2);
  i7.operands[1] = make_temp(0, 0, true, 0);
  i7.operands[2] = make_imm(3u);
  phase.insts.push_back(i7);

  shader.phases.push_back(phase);
  analysis::ShaderLayout layout;
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  const auto& pt = types.phases[0];
  CHECK(pt.GetDefBank(0, 0, 0) == analysis::StorageBank::Float32);
  CHECK(pt.GetDefBank(3, 0, 0) == analysis::StorageBank::Float32);
  CHECK(pt.GetUseBank(2, 1, 0) == analysis::StorageBank::Float32);
  CHECK(pt.GetDefBank(6, 0, 0) == analysis::StorageBank::Uint32);
  CHECK(pt.GetUseBank(7, 1, 0) == analysis::StorageBank::Uint32);
}

void TestCfgLoopBreakBeforeElse() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (is_src) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto make_imm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // if (r1.x) { mov r0.x, 0; loop { mov r0.x, 1.0f; break; } } else { mov r0.x, 2u; }
  // and r1.y, r0.x, 3u
  dxbc::Instruction i_if;
  i_if.opcode = dxbc::Opcode::If;
  i_if.testNonZero = true;
  i_if.numOperands = 1;
  i_if.operands[0] = make_temp(1, 0, true, 0);
  phase.insts.push_back(i_if);
  dxbc::Instruction i_m0;
  i_m0.opcode = dxbc::Opcode::Mov;
  i_m0.numOperands = 2;
  i_m0.operands[0] = make_temp(0, 1);
  i_m0.operands[1] = make_imm(0u);
  phase.insts.push_back(i_m0);
  dxbc::Instruction i_lp;
  i_lp.opcode = dxbc::Opcode::Loop;
  phase.insts.push_back(i_lp);
  dxbc::Instruction i_m1;
  i_m1.opcode = dxbc::Opcode::Mov;
  i_m1.numOperands = 2;
  i_m1.operands[0] = make_temp(0, 1);
  i_m1.operands[1] = make_imm(0x3F800000u);  // def 1 (Float)
  phase.insts.push_back(i_m1);
  dxbc::Instruction i_br;
  i_br.opcode = dxbc::Opcode::Break;
  phase.insts.push_back(i_br);
  dxbc::Instruction i_el;
  i_el.opcode = dxbc::Opcode::EndLoop;
  phase.insts.push_back(i_el);
  dxbc::Instruction i_es;
  i_es.opcode = dxbc::Opcode::Else;
  phase.insts.push_back(i_es);
  dxbc::Instruction i_m2;
  i_m2.opcode = dxbc::Opcode::Mov;
  i_m2.numOperands = 2;
  i_m2.operands[0] = make_temp(0, 1);
  i_m2.operands[1] = make_imm(2u);  // def 2 (Uint)
  phase.insts.push_back(i_m2);
  dxbc::Instruction i_ei;
  i_ei.opcode = dxbc::Opcode::EndIf;
  phase.insts.push_back(i_ei);
  dxbc::Instruction i_and;
  i_and.opcode = dxbc::Opcode::And;
  i_and.numOperands = 3;
  i_and.operands[0] = make_temp(1, 2);
  i_and.operands[1] = make_temp(0, 0, true, 0);
  i_and.operands[2] = make_imm(3u);
  phase.insts.push_back(i_and);

  shader.phases.push_back(phase);
  analysis::ShaderLayout layout;
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  const auto& pt = types.phases[0];
  // The then-branch break def (inst 3) must reach `and` after endif and unify with Uint32!
  CHECK(pt.GetDefBank(3, 0, 0) == analysis::StorageBank::Uint32);
  CHECK(pt.GetDefBank(7, 0, 0) == analysis::StorageBank::Uint32);
  CHECK(pt.GetUseBank(9, 1, 0) == analysis::StorageBank::Uint32);
}

void TestLdStructuredSwizzle() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 4;

  dxbc::Phase phase;
  phase.tempCount = 4;

  dxbc::Declaration dg;
  dg.opcode = dxbc::Opcode::DclTgsmStructured;
  dg.stride = 16;
  dg.elemCount = 4;
  dg.numOperands = 1;
  dg.operands[0].type = dxbc::OperandType::ThreadGroupSharedMemory;
  dg.operands[0].indexDims = 1;
  dg.operands[0].indices[0].imm = 0;
  phase.decls.push_back(dg);

  // ld_structured r3.xw, r0.y, r0.z, g0.yxxx
  dxbc::Instruction ld;
  ld.opcode = dxbc::Opcode::LdStructured;
  ld.numOperands = 4;
  ld.operands[0].type = dxbc::OperandType::Temp;
  ld.operands[0].numComponents = 4;
  ld.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  ld.operands[0].writeMask = 0x9u;  // .xw
  ld.operands[0].indexDims = 1;
  ld.operands[0].indices[0].imm = 3;
  ld.operands[1].type = dxbc::OperandType::Temp;
  ld.operands[1].numComponents = 4;
  ld.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  ld.operands[1].swizzle[0] = 1;
  ld.operands[1].indexDims = 1;
  ld.operands[1].indices[0].imm = 0;
  ld.operands[2] = ld.operands[1];
  ld.operands[2].swizzle[0] = 2;
  ld.operands[3] = dg.operands[0];
  ld.operands[3].numComponents = 4;
  ld.operands[3].selMode = dxbc::OperandSelectionMode::Swizzle;
  ld.operands[3].swizzle[0] = 1;  // y
  ld.operands[3].swizzle[1] = 0;  // x
  ld.operands[3].swizzle[2] = 0;  // x
  ld.operands[3].swizzle[3] = 0;  // x
  phase.insts.push_back(ld);

  shader.phases.push_back(phase);
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
  const size_t p1 = hlsl.find("+ 1u]");
  const size_t p0 = hlsl.find(">> 2]");
  CHECK(p1 != std::string::npos && p0 != std::string::npos && p1 < p0);
}

void TestMixedBankMovUsesUintCarrier() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  auto make_temp_lane = [](uint32_t reg, uint8_t lane) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Select1;
    op.swizzle[0] = lane;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_temp_mask = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Mask;
    op.writeMask = mask;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_imm_u = [](uint32_t v) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 1;
    op.selMode = dxbc::OperandSelectionMode::Select1;
    op.imm32[0] = v;
    return op;
  };

  // 0: mov r0.y, l(0)
  {
    dxbc::Instruction mov0;
    mov0.opcode = dxbc::Opcode::Mov;
    mov0.numOperands = 2;
    mov0.operands[0] = make_temp_mask(0, 0x2u);  // .y
    mov0.operands[1] = make_imm_u(0u);
    phase.insts.push_back(mov0);
  }
  // 1: iadd r0.y, r0.y, l(1) -> Uint32/Sint32 integer lane
  {
    dxbc::Instruction iadd;
    iadd.opcode = dxbc::Opcode::IAdd;
    iadd.numOperands = 3;
    iadd.operands[0] = make_temp_mask(0, 0x2u);  // .y
    iadd.operands[1] = make_temp_lane(0, 1);     // r0.y
    iadd.operands[2] = make_imm_u(1u);
    phase.insts.push_back(iadd);
  }
  // 2: add r0.w, r1.w, l(2.0f) -> pure Float32 def on r0.w
  {
    dxbc::Instruction add_w;
    add_w.opcode = dxbc::Opcode::Add;
    add_w.numOperands = 3;
    add_w.operands[0] = make_temp_mask(0, 0x8u);  // .w
    add_w.operands[1] = make_temp_lane(1, 3);     // r1.w
    add_w.operands[2] = make_imm_u(0x40000000u);  // 2.0f
    phase.insts.push_back(add_w);
  }
  // 3: mov r0.yz, r0.yywy -> mixed Uint32 (.y) + Float32 (.z) write
  {
    dxbc::Instruction mov;
    mov.opcode = dxbc::Opcode::Mov;
    mov.numOperands = 2;
    mov.operands[0] = make_temp_mask(0, 0x6u);  // .yz
    mov.operands[1].type = dxbc::OperandType::Temp;
    mov.operands[1].numComponents = 4;
    mov.operands[1].selMode = dxbc::OperandSelectionMode::Swizzle;
    mov.operands[1].swizzle[0] = 1;
    mov.operands[1].swizzle[1] = 1;
    mov.operands[1].swizzle[2] = 3;
    mov.operands[1].swizzle[3] = 1;
    mov.operands[1].indexDims = 1;
    mov.operands[1].indices[0].imm = 0;
    phase.insts.push_back(mov);
  }
  // 4: uge r1.x, r0.y, l(6) -> keeps r0.y in Uint32
  {
    dxbc::Instruction uge;
    uge.opcode = dxbc::Opcode::UGe;
    uge.numOperands = 3;
    uge.operands[0] = make_temp_mask(1, 0x1u);  // .x
    uge.operands[1] = make_temp_lane(0, 1);     // r0.y
    uge.operands[2] = make_imm_u(6u);
    phase.insts.push_back(uge);
  }
  // 5: add r1.y, r0.z, l(1.0f) -> keeps r0.z in Float32
  {
    dxbc::Instruction add_z;
    add_z.opcode = dxbc::Opcode::Add;
    add_z.numOperands = 3;
    add_z.operands[0] = make_temp_mask(1, 0x2u);  // .y
    add_z.operands[1] = make_temp_lane(0, 2);     // r0.z
    add_z.operands[2] = make_imm_u(0x3f800000u);  // 1.0f
    phase.insts.push_back(add_z);
  }

  shader.phases.push_back(phase);
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  analysis::SignatureLayout sigs;
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;

  for (Mode mode : {Mode::Readable, Mode::Exact}) {
    auto types = analysis::AnalyzeTypes(shader, layout, sigs, mode);
    auto& pt = types.phases[0];
    // Explicitly force mixed destination banks on `mov r0.yz, r0.yywy`:
    // lane 1 (.y) = Uint32, lane 2 (.z) = Float32.
    const size_t def_y = (size_t(3) << 3) | 1u;
    const size_t def_z = (size_t(3) << 3) | 2u;
    pt.defBank[def_y] = analysis::StorageBank::Uint32;
    pt.defBank[def_z] = analysis::StorageBank::Float32;
    pt.useBank[(size_t(5) << 5) | (size_t(1) << 2) | 2u] =
        analysis::StorageBank::Float32;
    pt.tempBankUsed[0] |=
        static_cast<uint8_t>((1u << static_cast<uint8_t>(analysis::StorageBank::Float32)) | (1u << static_cast<uint8_t>(analysis::StorageBank::Uint32)));
    Options opts;
    opts.mode = mode;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("float2 _w") == std::string::npos);
    CHECK(hlsl.find("uint2 _w") != std::string::npos);
    CHECK(hlsl.find("asfloatbits(_w.y)") != std::string::npos);
  }
}
