// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "test_common.h"

void TestReadableModeNamedCBufferAndFolding() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  // dcl_constantbuffer cb0[2], immediateIndexed
  dxbc::Declaration dcb;
  dcb.opcode = dxbc::Opcode::DclConstantBuffer;
  dcb.cbVec4Size = 2;
  dcb.numOperands = 1;
  dcb.operands[0].type = dxbc::OperandType::ConstantBuffer;
  dcb.operands[0].indexDims = 2;
  dcb.operands[0].indices[0].imm = 0;
  dcb.operands[0].indices[1].imm = 2;
  phase.decls.push_back(dcb);

  dxbc::ReflectionInfo rdef;
  rdef.valid = true;
  dxbc::ReflectionCBuffer cb;
  cb.name = "Params";
  cb.sizeInBytes = 32;
  dxbc::ReflectionVar v0;
  v0.name = "g_color";
  v0.startOffset = 0;
  v0.size = 16;
  v0.type.varClass = dxbc::ShaderVarClass::Vector;
  v0.type.varType = dxbc::ShaderVarType::Float;
  v0.type.rows = 1;
  v0.type.cols = 4;
  dxbc::ReflectionVar v1;
  v1.name = "g_scale";
  v1.startOffset = 16;
  v1.size = 4;
  v1.type.varClass = dxbc::ShaderVarClass::Scalar;
  v1.type.varType = dxbc::ShaderVarType::Float;
  v1.type.rows = 1;
  v1.type.cols = 1;
  cb.vars = {v0, v1};
  rdef.cbuffers.push_back(cb);
  dxbc::ReflectionResource rr;
  rr.name = "Params";
  rr.type = dxbc::ShaderInputType::CBuffer;
  rr.bindPoint = 0;
  rr.cbufferIndex = 0;
  rdef.resources.push_back(rr);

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
  auto make_cb = [](uint32_t row, uint8_t lane) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::ConstantBuffer;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Select1;
    op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    op.indexDims = 2;
    op.indices[0].imm = 0;
    op.indices[1].imm = row;
    return op;
  };

  // r0.x = g_color.x * g_scale (single-use -> should fold in Readable!)
  dxbc::Instruction mul;
  mul.opcode = dxbc::Opcode::Mul;
  mul.numOperands = 3;
  mul.operands[0] = make_temp(0, 1);
  mul.operands[1] = make_cb(0, 0);
  mul.operands[2] = make_cb(1, 0);
  phase.insts.push_back(mul);

  // r1.x = r0.x + g_color.y
  dxbc::Instruction add;
  add.opcode = dxbc::Opcode::Add;
  add.numOperands = 3;
  add.operands[0] = make_temp(1, 1);
  add.operands[1] = make_temp(0, 0, true, 0);
  add.operands[2] = make_cb(0, 1);
  phase.insts.push_back(add);

  // Float comparison + negated if (testNonZero=false) MUST keep !(...) for NaN safety!
  dxbc::Instruction lt;
  lt.opcode = dxbc::Opcode::Lt;
  lt.numOperands = 3;
  lt.operands[0] = make_temp(0, 2);
  lt.operands[1] = make_temp(1, 0, true, 0);
  lt.operands[2] = make_cb(1, 0);
  phase.insts.push_back(lt);

  dxbc::Instruction ifn;
  ifn.opcode = dxbc::Opcode::If;
  ifn.testNonZero = false;
  ifn.numOperands = 1;
  ifn.operands[0] = make_temp(0, 0, true, 1);
  phase.insts.push_back(ifn);

  dxbc::Instruction ei;
  ei.opcode = dxbc::Opcode::EndIf;
  phase.insts.push_back(ei);

  shader.phases.push_back(phase);
  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto* cb0 = layout.FindCBuffer(0);
  CHECK(cb0 != nullptr && cb0->canUseNamedMembers);

  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, Mode::Readable);
  CHECK(!types.phases[0].IsDefSkipped(0));  // mul NOT contracted into add (0-ULP exact!)
  CHECK(types.phases[0].IsDefSkipped(1));   // single-use add folded into lt!

  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  dbg.valid = true;
  dbg.sourceFile = "test.hlsl";
  Options opts;
  opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("// Source: test.hlsl") != std::string::npos);
  CHECK(hlsl.find("packoffset(c0") != std::string::npos);
  CHECK(hlsl.find("g_color.x * g_scale") != std::string::npos);
  CHECK(hlsl.find("if (!(") != std::string::npos);  // NaN-safe float negation!
}

void TestWave1StructMatrixCBufferAndPolish() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Pixel;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  dxbc::Declaration dcb;
  dcb.opcode = dxbc::Opcode::DclConstantBuffer;
  dcb.cbVec4Size = 5;
  dcb.numOperands = 1;
  dcb.operands[0].type = dxbc::OperandType::ConstantBuffer;
  dcb.operands[0].indexDims = 2;
  dcb.operands[0].indices[0].imm = 0;
  dcb.operands[0].indices[1].imm = 5;
  phase.decls.push_back(dcb);

  dxbc::ReflectionInfo rdef;
  rdef.valid = true;
  dxbc::ReflectionCBuffer cb;
  cb.name = "Frame";
  cb.sizeInBytes = 80;
  dxbc::ReflectionVar v_root;
  v_root.name = "globals";
  v_root.startOffset = 0;
  v_root.size = 80;
  v_root.type.varClass = dxbc::ShaderVarClass::Struct;
  v_root.type.typeName = "FrameGlobals";
  dxbc::ReflectionVarType m_mat;
  m_mat.name = "mView";
  m_mat.offset = 0;
  m_mat.varClass = dxbc::ShaderVarClass::MatrixRows;
  m_mat.varType = dxbc::ShaderVarType::Float;
  m_mat.rows = 4;
  m_mat.cols = 4;
  dxbc::ReflectionVarType m_gain;
  m_gain.name = "mGain";
  m_gain.offset = 64;
  m_gain.varClass = dxbc::ShaderVarClass::Scalar;
  m_gain.varType = dxbc::ShaderVarType::Float;
  m_gain.rows = 1;
  m_gain.cols = 1;
  v_root.type.members = {m_mat, m_gain};
  cb.vars = {v_root};
  rdef.cbuffers.push_back(cb);
  dxbc::ReflectionResource rr;
  rr.name = "Frame";
  rr.type = dxbc::ShaderInputType::CBuffer;
  rr.bindPoint = 0;
  rr.cbufferIndex = 0;
  rdef.resources.push_back(rr);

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
  auto make_cb = [](uint32_t row, uint8_t lane) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::ConstantBuffer;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Select1;
    op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    op.indexDims = 2;
    op.indices[0].imm = 0;
    op.indices[1].imm = row;
    return op;
  };
  auto make_imm_f = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // Use r0.x in output/branch so self-move and compound -= aren't folded away.
  // r0.x = mView[1].x + mGain;
  // o_target0.x = r0.x; (extra use keeps r0.x live)
  // r0.x = r0.x; (no-op self-move -> skipped!)
  // r0.x = r0.x + (-mGain); (compound -> r0.x -= mGain;)
  // r1.x = max(r0.x, 0.0); r0.x = min(r1.x, 1.0); -> saturate(r0.x) (r0.x used by o_target0.y too!)
  dxbc::Instruction add1;
  add1.opcode = dxbc::Opcode::Add;
  add1.numOperands = 3;
  add1.operands[0] = make_temp(0, 1);
  add1.operands[1] = make_cb(1, 0);
  add1.operands[2] = make_cb(4, 0);
  phase.insts.push_back(add1);

  dxbc::Operand out_op;
  out_op.type = dxbc::OperandType::Output;
  out_op.numComponents = 4;
  out_op.selMode = dxbc::OperandSelectionMode::Mask;
  out_op.writeMask = 1;
  out_op.indexDims = 1;
  out_op.indices[0].imm = 0;

  dxbc::Instruction o_use1;
  o_use1.opcode = dxbc::Opcode::Mov;
  o_use1.numOperands = 2;
  o_use1.operands[0] = out_op;
  o_use1.operands[1] = make_temp(0, 0, true, 0);
  phase.insts.push_back(o_use1);

  dxbc::Instruction self_mov;
  self_mov.opcode = dxbc::Opcode::Mov;
  self_mov.numOperands = 2;
  self_mov.operands[0] = make_temp(0, 1);
  self_mov.operands[1] = make_temp(0, 0, true, 0);
  phase.insts.push_back(self_mov);

  dxbc::Instruction sub_assign;
  sub_assign.opcode = dxbc::Opcode::Add;
  sub_assign.numOperands = 3;
  sub_assign.operands[0] = make_temp(0, 1);
  sub_assign.operands[1] = make_temp(0, 0, true, 0);
  sub_assign.operands[2] = make_cb(4, 0);
  sub_assign.operands[2].modifier = dxbc::OperandModifier::Neg;
  phase.insts.push_back(sub_assign);

  dxbc::Instruction o_use2;
  o_use2.opcode = dxbc::Opcode::Mov;
  o_use2.numOperands = 2;
  o_use2.operands[0] = out_op;
  o_use2.operands[0].writeMask = 2;
  o_use2.operands[1] = make_temp(0, 0, true, 0);
  phase.insts.push_back(o_use2);

  dxbc::Instruction mx;
  mx.opcode = dxbc::Opcode::Max;
  mx.numOperands = 3;
  mx.operands[0] = make_temp(1, 1);
  mx.operands[1] = make_temp(0, 0, true, 0);
  mx.operands[2] = make_imm_f(0u);
  phase.insts.push_back(mx);

  dxbc::Instruction mn;
  mn.opcode = dxbc::Opcode::Min;
  mn.numOperands = 3;
  mn.operands[0] = make_temp(0, 1);
  mn.operands[1] = make_temp(1, 0, true, 0);
  mn.operands[2] = make_imm_f(0x3F800000u);
  phase.insts.push_back(mn);

  dxbc::Instruction if1;
  if1.opcode = dxbc::Opcode::If;
  if1.testNonZero = true;
  if1.numOperands = 1;
  if1.operands[0] = make_temp(0, 0, true, 0);
  phase.insts.push_back(if1);
  dxbc::Instruction m_a;
  m_a.opcode = dxbc::Opcode::Mov;
  m_a.numOperands = 2;
  m_a.operands[0] = make_temp(0, 2);
  m_a.operands[1] = make_imm_f(0x3F800000u);
  phase.insts.push_back(m_a);
  dxbc::Instruction es;
  es.opcode = dxbc::Opcode::Else;
  phase.insts.push_back(es);
  dxbc::Instruction if2;
  if2.opcode = dxbc::Opcode::If;
  if2.testNonZero = true;
  if2.numOperands = 1;
  if2.operands[0] = make_temp(0, 0, true, 2);
  phase.insts.push_back(if2);
  dxbc::Instruction m_b;
  m_b.opcode = dxbc::Opcode::Mov;
  m_b.numOperands = 2;
  m_b.operands[0] = make_temp(0, 2);
  m_b.operands[1] = make_imm_f(0x40000000u);
  phase.insts.push_back(m_b);
  dxbc::Instruction ei1;
  ei1.opcode = dxbc::Opcode::EndIf;
  phase.insts.push_back(ei1);
  dxbc::Instruction ei2;
  ei2.opcode = dxbc::Opcode::EndIf;
  phase.insts.push_back(ei2);

  shader.phases.push_back(phase);

  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semanticName = "SV_Position";
  sp.systemValue = dxbc::SystemValue::Position;
  sp.componentType = dxbc::RegisterComponentType::Float32;
  sp.reg = 0;
  sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement st;
  st.semanticName = "SV_Target";
  st.semanticIndex = 0;
  st.systemValue = dxbc::SystemValue::Target;
  st.componentType = dxbc::RegisterComponentType::Float32;
  st.reg = 0;
  st.mask = 0xF;
  osgn.push_back(st);

  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto* cb0 = layout.FindCBuffer(0);
  CHECK(cb0 != nullptr && cb0->canUseNamedMembers && cb0->namedVars.size() == 2);
  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, osgn, {}, Mode::Readable, &layout);
  CHECK(sigs.inputs[0].fieldName == "v_pos");
  CHECK(sigs.outputs[0].fieldName == "o0");

  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, Mode::Readable);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("struct PSOut {") == std::string::npos);
  CHECK(hlsl.find("float4 main(") != std::string::npos);
  CHECK(hlsl.find(") : SV_Target0 {") != std::string::npos);
  CHECK(hlsl.find("float4 r0 = 0") != std::string::npos);
  CHECK(hlsl.find("struct FrameGlobals {") != std::string::npos);
  CHECK(hlsl.find("cbuffer Frame : register(b0) {") != std::string::npos);
  CHECK(hlsl.find("FrameGlobals globals : packoffset(c0);") != std::string::npos);
  CHECK(hlsl.find("globals.mView[1].x + globals.mGain") != std::string::npos);
  CHECK(hlsl.find("r0.x = r0.x;") == std::string::npos);
  CHECK(hlsl.find("r0.x -= globals.mGain;") != std::string::npos);
  CHECK(hlsl.find("saturate(r0.x)") != std::string::npos);
  CHECK(hlsl.find("} else if (") != std::string::npos);

  // Verify a struct with a packing gap falls back to flattened packoffset members.
  {
    dxbc::ReflectionInfo gap_rdef = rdef;
    dxbc::ReflectionVarType m_extra = gap_rdef.cbuffers[0].vars[0].type.members[1];
    m_extra.name = "mExtra";
    m_extra.offset = 96;  // gap at offset 80 breaks natural packing
    gap_rdef.cbuffers[0].vars[0].type.members.push_back(m_extra);
    gap_rdef.cbuffers[0].vars[0].size = 112;
    gap_rdef.cbuffers[0].sizeInBytes = 112;
    const auto gap_layout = analysis::BuildShaderLayout(shader, gap_rdef);
    const auto* gcb = gap_layout.FindCBuffer(0);
    CHECK(gcb != nullptr && gcb->canUseNamedMembers);
    CHECK(gap_layout.hoistedCBufferStructs.empty());
    CHECK(gcb->declItems.size() == 3 && !gcb->declItems[0].isStruct && !gcb->declItems[1].isStruct && !gcb->declItems[2].isStruct);
  }
}

void TestWave2MadPreciseAndWhileLoop() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Pixel;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 4;

  dxbc::Phase phase;
  phase.tempCount = 4;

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
  auto make_imm_f = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };
  auto make_out = [](uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Output;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Mask;
    op.writeMask = mask;
    op.indexDims = 1;
    op.indices[0].imm = 0;
    return op;
  };
  auto make_in = [](uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Input;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.swizzle[0] = 0;
    op.swizzle[1] = 1;
    op.swizzle[2] = 2;
    op.swizzle[3] = 3;
    op.indexDims = 1;
    op.indices[0].imm = 0;
    (void)mask;
    return op;
  };

  // inst 0: add r0.xy, v0.xy, (-0.5, -0.5) -> broadcast negative literal fold!
  dxbc::Instruction add_neg;
  add_neg.opcode = dxbc::Opcode::Add;
  add_neg.numOperands = 3;
  add_neg.operands[0] = make_temp(0, 0x3);
  add_neg.operands[1] = make_in(0x3);
  add_neg.operands[2] = make_imm_f(0xBF000000u);  // -0.5f
  phase.insts.push_back(add_neg);

  // inst 1: mad r1.x, r0.x, r0.y, r0.x (c from Add -> NO precise needed)
  dxbc::Instruction mad_clean;
  mad_clean.opcode = dxbc::Opcode::Mad;
  mad_clean.numOperands = 4;
  mad_clean.operands[0] = make_temp(1, 1);
  mad_clean.operands[1] = make_temp(0, 0, true, 0);
  mad_clean.operands[2] = make_temp(0, 0, true, 1);
  mad_clean.operands[3] = make_temp(0, 0, true, 0);
  phase.insts.push_back(mad_clean);

  // inst 2: mul r2.x, r0.x, r0.y
  dxbc::Instruction mul_inst;
  mul_inst.opcode = dxbc::Opcode::Mul;
  mul_inst.numOperands = 3;
  mul_inst.operands[0] = make_temp(2, 1);
  mul_inst.operands[1] = make_temp(0, 0, true, 0);
  mul_inst.operands[2] = make_temp(0, 0, true, 1);
  phase.insts.push_back(mul_inst);

  // inst 3: mad r1.y, r0.x, r0.y, r2.x (c from Mul -> precise NEEDED)
  dxbc::Instruction mad_precise;
  mad_precise.opcode = dxbc::Opcode::Mad;
  mad_precise.numOperands = 4;
  mad_precise.operands[0] = make_temp(1, 2);
  mad_precise.operands[1] = make_temp(0, 0, true, 0);
  mad_precise.operands[2] = make_temp(0, 0, true, 1);
  mad_precise.operands[3] = make_temp(2, 0, true, 0);
  phase.insts.push_back(mad_precise);

  // inst 4: mov r3.x, 0 (int counter)
  dxbc::Instruction mov0;
  mov0.opcode = dxbc::Opcode::Mov;
  mov0.numOperands = 2;
  mov0.operands[0] = make_temp(3, 1);
  mov0.operands[1] = make_imm_f(0u);
  phase.insts.push_back(mov0);

  // inst 5..10: loop { ige r3.y, r3.x, 10; breakc_nz r3.y; iadd r3.x, r3.x, 1; }
  dxbc::Instruction lp;
  lp.opcode = dxbc::Opcode::Loop;
  phase.insts.push_back(lp);
  dxbc::Instruction ige;
  ige.opcode = dxbc::Opcode::IGe;
  ige.numOperands = 3;
  ige.operands[0] = make_temp(3, 2);
  ige.operands[1] = make_temp(3, 0, true, 0);
  ige.operands[2] = make_imm_f(10u);
  phase.insts.push_back(ige);
  dxbc::Instruction bc;
  bc.opcode = dxbc::Opcode::BreakC;
  bc.testNonZero = true;
  bc.numOperands = 1;
  bc.operands[0] = make_temp(3, 0, true, 1);
  phase.insts.push_back(bc);
  dxbc::Instruction inc;
  inc.opcode = dxbc::Opcode::IAdd;
  inc.numOperands = 3;
  inc.operands[0] = make_temp(3, 1);
  inc.operands[1] = make_temp(3, 0, true, 0);
  inc.operands[2] = make_imm_f(1u);
  phase.insts.push_back(inc);
  dxbc::Instruction elp;
  elp.opcode = dxbc::Opcode::EndLoop;
  phase.insts.push_back(elp);

  // Float NaN-safe loop: loop { lt r0.z, r1.x, 1.0; breakc_nz r0.z; ... }
  dxbc::Instruction lp2;
  lp2.opcode = dxbc::Opcode::Loop;
  phase.insts.push_back(lp2);
  dxbc::Instruction flt;
  flt.opcode = dxbc::Opcode::Lt;
  flt.numOperands = 3;
  flt.operands[0] = make_temp(0, 4);
  flt.operands[1] = make_temp(1, 0, true, 0);
  flt.operands[2] = make_imm_f(0x3F800000u);
  phase.insts.push_back(flt);
  dxbc::Instruction bc2;
  bc2.opcode = dxbc::Opcode::BreakC;
  bc2.testNonZero = true;
  bc2.numOperands = 1;
  bc2.operands[0] = make_temp(0, 0, true, 2);
  phase.insts.push_back(bc2);
  dxbc::Instruction add1;
  add1.opcode = dxbc::Opcode::Add;
  add1.numOperands = 3;
  add1.operands[0] = make_temp(1, 1);
  add1.operands[1] = make_temp(1, 0, true, 0);
  add1.operands[2] = make_imm_f(0x3F800000u);
  phase.insts.push_back(add1);
  dxbc::Instruction elp2;
  elp2.opcode = dxbc::Opcode::EndLoop;
  phase.insts.push_back(elp2);

  // Write r1.xy and r3.x to output so nothing is dead.
  dxbc::Instruction o1;
  o1.opcode = dxbc::Opcode::Mov;
  o1.numOperands = 2;
  o1.operands[0] = make_out(0x3);
  o1.operands[1] = make_temp(1, 0, true, 0);
  o1.operands[1].selMode = dxbc::OperandSelectionMode::Swizzle;
  o1.operands[1].swizzle[0] = 0;
  o1.operands[1].swizzle[1] = 1;
  o1.operands[1].swizzle[2] = 0;
  o1.operands[1].swizzle[3] = 0;
  phase.insts.push_back(o1);

  dxbc::Instruction o2;
  o2.opcode = dxbc::Opcode::ItoF;
  o2.numOperands = 2;
  o2.operands[0] = make_out(0x4);
  o2.operands[1] = make_temp(3, 0, true, 0);
  phase.insts.push_back(o2);

  shader.phases.push_back(phase);
  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semanticName = "SV_Position";
  sp.systemValue = dxbc::SystemValue::Position;
  sp.componentType = dxbc::RegisterComponentType::Float32;
  sp.reg = 0;
  sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement st;
  st.semanticName = "SV_Target";
  st.semanticIndex = 0;
  st.systemValue = dxbc::SystemValue::Target;
  st.componentType = dxbc::RegisterComponentType::Float32;
  st.reg = 0;
  st.mask = 0xF;
  osgn.push_back(st);

  analysis::ShaderLayout layout;
  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, osgn, {}, Mode::Readable, &layout);
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, Mode::Readable);
  const auto& pt = types.phases[0];
  CHECK(!pt.MadNeedsPrecise(1));
  CHECK(pt.MadNeedsPrecise(3));

  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("v_pos.xy - 0.5") != std::string::npos);
  CHECK(hlsl.find("precise float _m = mad(") != std::string::npos);
  CHECK(hlsl.find("[loop]\n  for (r3_i.x = 0; r3_i.x < 10; r3_i.x++) {") != std::string::npos);
  CHECK(hlsl.find("[loop]\n  while (!(r1.x < 1.0))") != std::string::npos);
  CHECK(hlsl.find("while (true)") == std::string::npos);
}

void TestWave4PerfLookupsAndPolish() {
  using namespace dxbc2hlsl;
  // 1. O(1) resource lookup (both < 64 and >= 64 fallback).
  analysis::ShaderLayout layout;
  analysis::CBufferLayout c0, c70;
  c0.rangeId = 3;
  c0.name = "cbA";
  c70.rangeId = 70;
  c70.name = "cbB";
  c0.namedVars = {
      {"first", 0, analysis::ValueType::Float32, 4, 0},
      {"arr", 16, analysis::ValueType::Float32, 4, 3},  // 16..63
      {"last", 80, analysis::ValueType::Uint32, 1, 0},  // 80..83 (gap at 64..79)
  };
  layout.cbuffers = {c0, c70};
  layout.cbufferIdx[3] = 0;

  CHECK(layout.FindCBuffer(3) != nullptr && layout.FindCBuffer(3)->name == "cbA");
  CHECK(layout.FindCBuffer(4) == nullptr);
  CHECK(layout.FindCBuffer(70) != nullptr && layout.FindCBuffer(70)->name == "cbB");
  CHECK(layout.FindCBuffer(71) == nullptr);

  // 2. FindNamedVarAt binary search edge cases.
  const auto* cb_a = layout.FindCBuffer(3);
  uint32_t elem = 99;
  uint8_t lane = 99;
  const auto* nv = cb_a->FindNamedVarAt(0, elem, lane);
  CHECK(nv && nv->name == "first" && elem == 0 && lane == 0);
  nv = cb_a->FindNamedVarAt(12, elem, lane);
  CHECK(nv && nv->name == "first" && elem == 0 && lane == 3);
  nv = cb_a->FindNamedVarAt(36, elem, lane);  // arr[1].y
  CHECK(nv && nv->name == "arr" && elem == 1 && lane == 1);
  nv = cb_a->FindNamedVarAt(64, elem, lane);  // gap
  CHECK(nv == nullptr);
  nv = cb_a->FindNamedVarAt(80, elem, lane);
  CHECK(nv && nv->name == "last" && elem == 0 && lane == 0);
  nv = cb_a->FindNamedVarAt(84, elem, lane);  // past end
  CHECK(nv == nullptr);

  // 3. Top-level unary negation paren cleanup: r0.w = -v_pos.y;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Pixel;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 1;
  dxbc::Phase phase;
  phase.tempCount = 1;
  dxbc::Instruction mov_neg;
  mov_neg.opcode = dxbc::Opcode::Mov;
  mov_neg.numOperands = 2;
  mov_neg.operands[0].type = dxbc::OperandType::Temp;
  mov_neg.operands[0].numComponents = 4;
  mov_neg.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  mov_neg.operands[0].writeMask = 8;
  mov_neg.operands[0].indexDims = 1;
  mov_neg.operands[0].indices[0].imm = 0;
  mov_neg.operands[1].type = dxbc::OperandType::Input;
  mov_neg.operands[1].numComponents = 4;
  mov_neg.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  mov_neg.operands[1].swizzle[0] = 1;
  mov_neg.operands[1].modifier = dxbc::OperandModifier::Neg;
  mov_neg.operands[1].indexDims = 1;
  mov_neg.operands[1].indices[0].imm = 0;
  phase.insts.push_back(mov_neg);
  shader.phases.push_back(phase);
  std::vector<dxbc::SignatureElement> isgn;
  dxbc::SignatureElement sp;
  sp.semanticName = "SV_Position";
  sp.systemValue = dxbc::SystemValue::Position;
  sp.componentType = dxbc::RegisterComponentType::Float32;
  sp.reg = 0;
  sp.mask = 0xF;
  isgn.push_back(sp);
  analysis::ShaderLayout empty_layout;
  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, {}, {}, Mode::Readable, &empty_layout);
  const auto types = analysis::AnalyzeTypes(shader, empty_layout, sigs, Mode::Readable);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, empty_layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("r0.w = -v_pos.y;") != std::string::npos);
}

void TestWave5BroadcastCoordParenAndRdef() {
  using namespace dxbc2hlsl;
  // 1. StoreUavTyped on RWTexture2D with broadcast 0u must emit uint2(0u, 0u)
  dxbc::DecodedShader cs;
  cs.stage = dxbc::ShaderStage::Compute;
  cs.major = 5;
  cs.minor = 0;
  cs.tempCount = 1;
  cs.threadGroupSize[0] = cs.threadGroupSize[1] = cs.threadGroupSize[2] = 1;
  dxbc::Phase cph;
  cph.tempCount = 1;
  dxbc::Declaration du;
  du.opcode = dxbc::Opcode::DclUavTyped;
  du.resourceDim = dxbc::ResourceDim::Texture2D;
  du.returnType[0] = dxbc::ReturnType::Float;
  du.numOperands = 1;
  du.operands[0].type = dxbc::OperandType::UnorderedAccessView;
  du.operands[0].indexDims = 1;
  du.operands[0].indices[0].imm = 0;
  cph.decls.push_back(du);
  dxbc::Instruction st;
  st.opcode = dxbc::Opcode::StoreUavTyped;
  st.numOperands = 3;
  st.operands[0] = du.operands[0];
  st.operands[1].type = dxbc::OperandType::Immediate32;
  st.operands[1].numComponents = 4;
  st.operands[1].selMode = dxbc::OperandSelectionMode::Swizzle;
  st.operands[2] = st.operands[1];
  cph.insts.push_back(st);
  cs.phases.push_back(cph);
  dxbc::ReflectionInfo empty_rdef;
  const auto c_layout = analysis::BuildShaderLayout(cs, empty_rdef);
  analysis::SignatureLayout empty_sigs;
  const auto c_types = analysis::AnalyzeTypes(cs, c_layout, empty_sigs, Mode::Readable);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(cs, c_layout, empty_sigs, c_types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("u0[uint2(0u, 0u)]") != std::string::npos);

  // 2. mad((-r0.x), ...) -> mad(-r0.x, ...)
  dxbc::DecodedShader ps;
  ps.stage = dxbc::ShaderStage::Pixel;
  ps.major = 5;
  ps.minor = 0;
  ps.tempCount = 1;
  dxbc::Phase pph;
  pph.tempCount = 1;
  dxbc::Declaration dcb;
  dcb.opcode = dxbc::Opcode::DclConstantBuffer;
  dcb.cbVec4Size = 2;
  dcb.numOperands = 1;
  dcb.operands[0].type = dxbc::OperandType::ConstantBuffer;
  dcb.operands[0].indexDims = 2;
  dcb.operands[0].indices[0].imm = 0;
  dcb.operands[0].indices[1].imm = 2;
  pph.decls.push_back(dcb);
  dxbc::Instruction mad;
  mad.opcode = dxbc::Opcode::Mad;
  mad.numOperands = 4;
  mad.operands[0].type = dxbc::OperandType::Output;
  mad.operands[0].numComponents = 4;
  mad.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  mad.operands[0].writeMask = 1;
  mad.operands[0].indexDims = 1;
  mad.operands[0].indices[0].imm = 0;
  mad.operands[1].type = dxbc::OperandType::Input;
  mad.operands[1].numComponents = 4;
  mad.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  mad.operands[1].swizzle[0] = 0;
  mad.operands[1].modifier = dxbc::OperandModifier::Neg;
  mad.operands[1].indexDims = 1;
  mad.operands[1].indices[0].imm = 0;
  mad.operands[2].type = dxbc::OperandType::ConstantBuffer;
  mad.operands[2].numComponents = 4;
  mad.operands[2].selMode = dxbc::OperandSelectionMode::Select1;
  mad.operands[2].swizzle[0] = 0;
  mad.operands[2].indexDims = 2;
  mad.operands[2].indices[0].imm = 0;
  mad.operands[2].indices[1].imm = 0;
  mad.operands[3] = mad.operands[2];
  mad.operands[3].swizzle[0] = 1;
  pph.insts.push_back(mad);
  ps.phases.push_back(pph);

  // 3. Partial-skip RDEF: unread Double member must not prevent naming Float member.
  dxbc::ReflectionInfo rdef;
  rdef.valid = true;
  dxbc::ReflectionCBuffer cb;
  cb.name = "Partial";
  cb.sizeInBytes = 32;
  dxbc::ReflectionVar vf;
  vf.name = "mScale";
  vf.startOffset = 0;
  vf.size = 4;
  vf.type.varClass = dxbc::ShaderVarClass::Scalar;
  vf.type.varType = dxbc::ShaderVarType::Float;
  vf.type.rows = 1;
  vf.type.cols = 1;
  dxbc::ReflectionVar vf2;
  vf2.name = "mBias";
  vf2.startOffset = 4;
  vf2.size = 4;
  vf2.type.varClass = dxbc::ShaderVarClass::Scalar;
  vf2.type.varType = dxbc::ShaderVarType::Float;
  vf2.type.rows = 1;
  vf2.type.cols = 1;
  dxbc::ReflectionVar vd;
  vd.name = "mUnusedDbl";
  vd.startOffset = 16;
  vd.size = 8;
  vd.type.varClass = dxbc::ShaderVarClass::Scalar;
  vd.type.varType = dxbc::ShaderVarType::Double;
  vd.type.rows = 1;
  vd.type.cols = 1;
  cb.vars = {vf, vf2, vd};
  rdef.cbuffers.push_back(cb);
  dxbc::ReflectionResource rr;
  rr.name = "Partial";
  rr.type = dxbc::ShaderInputType::CBuffer;
  rr.bindPoint = 0;
  rr.cbufferIndex = 0;
  rdef.resources.push_back(rr);

  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semanticName = "SV_Position";
  sp.systemValue = dxbc::SystemValue::Position;
  sp.componentType = dxbc::RegisterComponentType::Float32;
  sp.reg = 0;
  sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement so;
  so.semanticName = "SV_Target";
  so.systemValue = dxbc::SystemValue::Target;
  so.componentType = dxbc::RegisterComponentType::Float32;
  so.reg = 0;
  so.mask = 0xF;
  osgn.push_back(so);

  const auto p_layout = analysis::BuildShaderLayout(ps, rdef);
  CHECK(p_layout.FindCBuffer(0) != nullptr && p_layout.FindCBuffer(0)->canUseNamedMembers);
  const auto p_sigs = analysis::BuildSignatureLayout(ps, isgn, osgn, {}, Mode::Readable, &p_layout);
  const auto p_types = analysis::AnalyzeTypes(ps, p_layout, p_sigs, Mode::Readable);
  CHECK(emit::EmitHlsl(ps, p_layout, p_sigs, p_types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("mad(-v_pos.x, mScale, mBias)") != std::string::npos);
}

void TestWave7MovAbsOnUintTemp() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader cs;
  cs.stage = dxbc::ShaderStage::Compute;
  cs.major = 5;
  cs.minor = 0;
  cs.tempCount = 2;
  cs.threadGroupSize[0] = cs.threadGroupSize[1] = cs.threadGroupSize[2] = 1;
  dxbc::Phase ph;
  ph.tempCount = 2;
  dxbc::Declaration du;
  du.opcode = dxbc::Opcode::DclUavRaw;
  du.resourceDim = dxbc::ResourceDim::RawBuffer;
  du.numOperands = 1;
  du.operands[0].type = dxbc::OperandType::UnorderedAccessView;
  du.operands[0].indexDims = 1;
  du.operands[0].indices[0].imm = 0;
  ph.decls.push_back(du);

  // ld_raw r0.x, 0, u0
  dxbc::Instruction ld;
  ld.opcode = dxbc::Opcode::LdRaw;
  ld.numOperands = 3;
  ld.operands[0].type = dxbc::OperandType::Temp;
  ld.operands[0].numComponents = 4;
  ld.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  ld.operands[0].writeMask = 1;
  ld.operands[0].indexDims = 1;
  ld.operands[0].indices[0].imm = 0;
  ld.operands[1].type = dxbc::OperandType::Immediate32;
  ld.operands[1].numComponents = 4;
  ld.operands[1].selMode = dxbc::OperandSelectionMode::Swizzle;
  ld.operands[2] = du.operands[0];
  ld.operands[2].numComponents = 4;
  ld.operands[2].selMode = dxbc::OperandSelectionMode::Swizzle;
  ph.insts.push_back(ld);

  // mov r1.x, |r0.x|  (Abs modifier on raw uint temp MUST emit abs(asfloat(...)))
  dxbc::Instruction mv;
  mv.opcode = dxbc::Opcode::Mov;
  mv.numOperands = 2;
  mv.operands[0] = ld.operands[0];
  mv.operands[0].indices[0].imm = 1;
  mv.operands[1] = ld.operands[0];
  mv.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  mv.operands[1].modifier = dxbc::OperandModifier::Abs;
  ph.insts.push_back(mv);

  // store_raw u0.x, 4, r1.x
  dxbc::Instruction st;
  st.opcode = dxbc::Opcode::StoreRaw;
  st.numOperands = 3;
  st.operands[0] = du.operands[0];
  st.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  st.operands[0].writeMask = 1;
  st.operands[1] = ld.operands[1];
  st.operands[1].imm32[0] = 4;
  st.operands[2] = mv.operands[0];
  st.operands[2].selMode = dxbc::OperandSelectionMode::Select1;
  ph.insts.push_back(st);

  cs.phases.push_back(ph);
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(cs, rdef);
  analysis::SignatureLayout sigs;
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  std::string hlsl, err;
  for (Mode m : {Mode::Readable, Mode::Exact}) {
    const auto types = analysis::AnalyzeTypes(cs, layout, sigs, m);
    Options opts;
    opts.mode = m;
    CHECK(emit::EmitHlsl(cs, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("abs(asfloat(") != std::string::npos);
  }
}

void TestPhase2ReadabilityPolish() {
  using namespace dxbc2hlsl;
  auto make_temp = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Mask;
    op.writeMask = mask;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_temp_src = [](uint32_t reg, uint8_t s0, uint8_t s1, uint8_t s2,
                          uint8_t s3, dxbc::OperandModifier mod = dxbc::OperandModifier::None) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.swizzle[0] = s0;
    op.swizzle[1] = s1;
    op.swizzle[2] = s2;
    op.swizzle[3] = s3;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    op.modifier = mod;
    return op;
  };
  auto make_imm = [](uint32_t v) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = v;
    return op;
  };

  // 1. VSOut + (-abs(a)) + b -> b - abs(a) + abs() without outer parens
  {
    dxbc::DecodedShader vs;
    vs.stage = dxbc::ShaderStage::Vertex;
    vs.major = 5;
    vs.minor = 0;
    vs.tempCount = 2;
    dxbc::Phase ph;
    ph.tempCount = 2;
    dxbc::Instruction add1;
    add1.opcode = dxbc::Opcode::Add;
    add1.numOperands = 3;
    add1.operands[0] = make_temp(0, 1);
    add1.operands[1] = make_temp_src(1, 0, 0, 0, 0, dxbc::OperandModifier::AbsNeg);
    add1.operands[2] = make_imm(0x3F800000u);
    ph.insts.push_back(add1);
    dxbc::Instruction add2;
    add2.opcode = dxbc::Opcode::Add;
    add2.numOperands = 3;
    add2.operands[0] = make_temp(0, 2);
    add2.operands[1] = make_temp_src(1, 0, 0, 0, 0, dxbc::OperandModifier::Abs);
    add2.operands[2] = make_temp_src(1, 1, 1, 1, 1, dxbc::OperandModifier::Abs);
    ph.insts.push_back(add2);
    dxbc::Instruction mv;
    mv.opcode = dxbc::Opcode::Mov;
    mv.numOperands = 2;
    mv.operands[0].type = dxbc::OperandType::Output;
    mv.operands[0].numComponents = 4;
    mv.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
    mv.operands[0].writeMask = 3;
    mv.operands[0].indexDims = 1;
    mv.operands[0].indices[0].imm = 0;
    mv.operands[1] = make_temp_src(0, 0, 1, 0, 0);
    ph.insts.push_back(mv);
    vs.phases.push_back(ph);
    dxbc::SignatureElement oe;
    oe.semanticName = "SV_Position";
    oe.systemValue = dxbc::SystemValue::Position;
    oe.componentType = dxbc::RegisterComponentType::Float32;
    oe.reg = 0;
    oe.mask = 0xF;
    dxbc::SignatureElement oe2;
    oe2.semanticName = "TEXCOORD";
    oe2.semanticIndex = 0;
    oe2.componentType = dxbc::RegisterComponentType::Float32;
    oe2.reg = 1;
    oe2.mask = 0x3;
    dxbc::ReflectionInfo rdef;
    const auto layout = analysis::BuildShaderLayout(vs, rdef);
    const auto sigs = analysis::BuildSignatureLayout(vs, {}, {oe, oe2}, {}, Mode::Readable, nullptr);
    const auto types = analysis::AnalyzeTypes(vs, layout, sigs, Mode::Readable);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::Readable;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(vs, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("struct VSOut {") != std::string::npos);
    CHECK(hlsl.find("float4 pos : SV_Position;") != std::string::npos);
    CHECK(hlsl.find("float2 texcoord : TEXCOORD0;") != std::string::npos);
    CHECK(hlsl.find("o_pos") == std::string::npos);
    CHECK(hlsl.find("1.0 - abs(r1.x)") != std::string::npos);
    CHECK(hlsl.find("abs(r1.x) + abs(r1.y)") != std::string::npos);
    // Single-output VS uses direct return with no wrapper struct + grouped temp decls
    const auto sigs_single = analysis::BuildSignatureLayout(vs, {}, {oe}, {}, Mode::Readable, nullptr);
    const auto types_single = analysis::AnalyzeTypes(vs, layout, sigs_single, Mode::Readable);
    std::string hlsl_single;
    CHECK(emit::EmitHlsl(vs, layout, sigs_single, types_single, ifce, dbg, opts, hlsl_single, err));
    CHECK(hlsl_single.find("struct VSOut {") == std::string::npos);
    CHECK(hlsl_single.find("float4 main(") != std::string::npos);
    CHECK(hlsl_single.find(") : SV_Position {") != std::string::npos);
    CHECK(hlsl_single.find("float4 r0 = 0, r1 = 0;") != std::string::npos);
  }

  // 2. Folded StructuredBuffer dword index + negative loop-with-continue test
  {
    dxbc::DecodedShader cs;
    cs.stage = dxbc::ShaderStage::Compute;
    cs.major = 5;
    cs.minor = 0;
    cs.tempCount = 3;
    cs.threadGroupSize[0] = cs.threadGroupSize[1] = cs.threadGroupSize[2] = 1;
    dxbc::Phase ph;
    ph.tempCount = 3;
    dxbc::Declaration dt;
    dt.opcode = dxbc::Opcode::DclResourceStructured;
    dt.resourceDim = dxbc::ResourceDim::StructuredBuffer;
    dt.stride = 32;
    dt.numOperands = 1;
    dt.operands[0].type = dxbc::OperandType::Resource;
    dt.operands[0].indexDims = 1;
    dt.operands[0].indices[0].imm = 0;
    ph.decls.push_back(dt);
    // ld_structured r0.xy, 0, 16, t0  -> d[4u], d[5u]
    dxbc::Instruction ld;
    ld.opcode = dxbc::Opcode::LdStructured;
    ld.numOperands = 4;
    ld.operands[0] = make_temp(0, 3);
    ld.operands[1] = make_imm(0u);
    ld.operands[2] = make_imm(16u);
    ld.operands[3] = dt.operands[0];
    ld.operands[3].numComponents = 4;
    ld.operands[3].selMode = dxbc::OperandSelectionMode::Swizzle;
    ld.operands[3].swizzle[0] = 0;
    ld.operands[3].swizzle[1] = 1;
    ph.insts.push_back(ld);
    // Loop with conditional continue MUST remain while (NOT for)!
    dxbc::Instruction lp;
    lp.opcode = dxbc::Opcode::Loop;
    ph.insts.push_back(lp);
    dxbc::Instruction ige;
    ige.opcode = dxbc::Opcode::IGe;
    ige.numOperands = 3;
    ige.operands[0] = make_temp(1, 2);
    ige.operands[1] = make_temp_src(1, 0, 0, 0, 0);
    ige.operands[2] = make_imm(10u);
    ph.insts.push_back(ige);
    dxbc::Instruction bc;
    bc.opcode = dxbc::Opcode::BreakC;
    bc.testNonZero = true;
    bc.numOperands = 1;
    bc.operands[0] = make_temp_src(1, 1, 1, 1, 1);
    ph.insts.push_back(bc);
    dxbc::Instruction ifi;
    ifi.opcode = dxbc::Opcode::If;
    ifi.testNonZero = true;
    ifi.numOperands = 1;
    ifi.operands[0] = make_temp_src(0, 0, 0, 0, 0);
    ph.insts.push_back(ifi);
    dxbc::Instruction cont;
    cont.opcode = dxbc::Opcode::Continue;
    ph.insts.push_back(cont);
    dxbc::Instruction eif;
    eif.opcode = dxbc::Opcode::EndIf;
    ph.insts.push_back(eif);
    dxbc::Instruction inc;
    inc.opcode = dxbc::Opcode::IAdd;
    inc.numOperands = 3;
    inc.operands[0] = make_temp(1, 1);
    inc.operands[1] = make_temp_src(1, 0, 0, 0, 0);
    inc.operands[2] = make_imm(1u);
    ph.insts.push_back(inc);
    dxbc::Instruction elp;
    elp.opcode = dxbc::Opcode::EndLoop;
    ph.insts.push_back(elp);
    cs.phases.push_back(ph);
    dxbc::ReflectionInfo rdef;
    const auto layout = analysis::BuildShaderLayout(cs, rdef);
    analysis::SignatureLayout sigs;
    const auto types = analysis::AnalyzeTypes(cs, layout, sigs, Mode::Readable);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::Readable;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(cs, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find(".d[4u]") != std::string::npos);
    CHECK(hlsl.find(".d[5u]") != std::string::npos);
    CHECK(hlsl.find("[loop]\n  while (") != std::string::npos);
    CHECK(hlsl.find("for (") == std::string::npos);
  }
}

void TestDp4ClobberBlocksFusion() {
  using namespace dxbc2hlsl;
  auto make_temp_dst = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Mask;
    op.writeMask = mask;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_temp_swiz = [](uint32_t reg, uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.swizzle[0] = s0;
    op.swizzle[1] = s1;
    op.swizzle[2] = s2;
    op.swizzle[3] = s3;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_imm = [](uint32_t v) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = v;
    return op;
  };

  dxbc::DecodedShader ps;
  ps.stage = dxbc::ShaderStage::Pixel;
  ps.major = 5;
  ps.minor = 0;
  ps.tempCount = 3;
  dxbc::Phase ph;
  ph.tempCount = 3;

  // mov r0.w, 1.0
  dxbc::Instruction m1;
  m1.opcode = dxbc::Opcode::Mov;
  m1.numOperands = 2;
  m1.operands[0] = make_temp_dst(0, 8);
  m1.operands[1] = make_imm(0x3F800000u);
  ph.insts.push_back(m1);

  // dp4 r2.x, r1.xyzw, r0.xyzw  (reads r0.y/z/w as well as r0.x!)
  dxbc::Instruction dp;
  dp.opcode = dxbc::Opcode::Dp4;
  dp.numOperands = 3;
  dp.operands[0] = make_temp_dst(2, 1);
  dp.operands[1] = make_temp_swiz(1, 0, 1, 2, 3);
  dp.operands[2] = make_temp_swiz(0, 0, 1, 2, 3);
  ph.insts.push_back(dp);

  // mov r0.w, 2.0  (clobbers .w lane read by dp4 -> MUST block fusion!)
  dxbc::Instruction m2;
  m2.opcode = dxbc::Opcode::Mov;
  m2.numOperands = 2;
  m2.operands[0] = make_temp_dst(0, 8);
  m2.operands[1] = make_imm(0x40000000u);
  ph.insts.push_back(m2);

  // add o0.x, r2.x, r0.w
  dxbc::Instruction add;
  add.opcode = dxbc::Opcode::Add;
  add.numOperands = 3;
  add.operands[0].type = dxbc::OperandType::Output;
  add.operands[0].numComponents = 4;
  add.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  add.operands[0].writeMask = 1;
  add.operands[0].indexDims = 1;
  add.operands[0].indices[0].imm = 0;
  add.operands[1] = make_temp_swiz(2, 0, 0, 0, 0);
  add.operands[2] = make_temp_swiz(0, 3, 3, 3, 3);
  ph.insts.push_back(add);

  ps.phases.push_back(ph);
  dxbc::SignatureElement oe;
  oe.semanticName = "SV_Target";
  oe.semanticIndex = 0;
  oe.systemValue = dxbc::SystemValue::Target;
  oe.componentType = dxbc::RegisterComponentType::Float32;
  oe.reg = 0;
  oe.mask = 0xF;
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(ps, rdef);
  const auto sigs = analysis::BuildSignatureLayout(ps, {}, {oe}, {}, Mode::Readable, nullptr);
  const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::Readable);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("r2.x = dot(r1, r0);") != std::string::npos);
  const size_t dot_pos = hlsl.find("r2.x = dot(r1, r0);");
  const size_t clob_pos = hlsl.find("r0.w = 2.0;");
  CHECK(dot_pos != std::string::npos && clob_pos != std::string::npos && dot_pos < clob_pos);
}

void TestDynamicNamedCBufferAndRenoDxFormatting() {
  using namespace dxbc2hlsl;

  auto make_temp_dst = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Mask;
    op.writeMask = mask;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_temp_src = [](uint32_t reg, uint8_t lane) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Select1;
    op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    return op;
  };

  // 1. Dynamically-indexed named cbuffer array (g_vColorGraph[32] at c0,
  //    CB2[32], unused g_vRandomGraph[32] + c64 scalars preserved).
  {
    dxbc::DecodedShader ps;
    ps.stage = dxbc::ShaderStage::Pixel;
    ps.major = 5;
    ps.minor = 0;
    ps.tempCount = 2;
    dxbc::Phase ph;
    ph.tempCount = 2;

    dxbc::Declaration dcb;
    dcb.opcode = dxbc::Opcode::DclConstantBuffer;
    dcb.cbVec4Size = 32;
    dcb.numOperands = 1;
    dcb.operands[0].type = dxbc::OperandType::ConstantBuffer;
    dcb.operands[0].indexDims = 2;
    dcb.operands[0].indices[0].imm = 2;
    dcb.operands[0].indices[1].imm = 32;
    ph.decls.push_back(dcb);

    // relative operand r0.x
    dxbc::Operand rel = make_temp_src(0, 0);
    ps.relativeOperands.push_back(rel);

    // mov r0.x, v0.x
    dxbc::Instruction m0;
    m0.opcode = dxbc::Opcode::Mov;
    m0.numOperands = 2;
    m0.operands[0] = make_temp_dst(0, 1);
    m0.operands[1].type = dxbc::OperandType::Input;
    m0.operands[1].numComponents = 4;
    m0.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
    m0.operands[1].swizzle[0] = 0;
    m0.operands[1].indexDims = 1;
    m0.operands[1].indices[0].imm = 0;
    ph.insts.push_back(m0);

    // mov o0.w, cb2[r0.x + 0].w
    dxbc::Instruction m1;
    m1.opcode = dxbc::Opcode::Mov;
    m1.numOperands = 2;
    m1.operands[0].type = dxbc::OperandType::Output;
    m1.operands[0].numComponents = 4;
    m1.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
    m1.operands[0].writeMask = 8;
    m1.operands[0].indexDims = 1;
    m1.operands[0].indices[0].imm = 0;
    m1.operands[1].type = dxbc::OperandType::ConstantBuffer;
    m1.operands[1].numComponents = 4;
    m1.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
    m1.operands[1].swizzle[0] = 3;
    m1.operands[1].indexDims = 2;
    m1.operands[1].indices[0].rep = dxbc::IndexRep::Imm32;
    m1.operands[1].indices[0].imm = 2;
    m1.operands[1].indices[1].rep = dxbc::IndexRep::Imm32PlusRelative;
    m1.operands[1].indices[1].imm = 0;
    m1.operands[1].indices[1].relOperandIdx = 0;
    ph.insts.push_back(m1);
    ps.phases.push_back(ph);

    dxbc::ReflectionInfo rdef;
    rdef.valid = true;
    dxbc::ReflectionCBuffer cb;
    cb.name = "particle";
    cb.sizeInBytes = 1040;
    dxbc::ReflectionVar v0;
    v0.name = "g_vColorGraph";
    v0.startOffset = 0;
    v0.size = 512;
    v0.type.varClass = dxbc::ShaderVarClass::Vector;
    v0.type.varType = dxbc::ShaderVarType::Float;
    v0.type.rows = 1;
    v0.type.cols = 4;
    v0.type.elements = 32;
    dxbc::ReflectionVar v1;
    v1.name = "g_vRandomGraph";
    v1.startOffset = 512;
    v1.size = 512;
    v1.type = v0.type;
    dxbc::ReflectionVar v2;
    v2.name = "g_fDisplaceFactor";
    v2.startOffset = 1024;
    v2.size = 4;
    v2.type.varClass = dxbc::ShaderVarClass::Scalar;
    v2.type.varType = dxbc::ShaderVarType::Float;
    v2.type.rows = 1;
    v2.type.cols = 1;
    cb.vars = {v0, v1, v2};
    rdef.cbuffers.push_back(cb);
    dxbc::ReflectionResource rr;
    rr.name = "particle";
    rr.type = dxbc::ShaderInputType::CBuffer;
    rr.bindPoint = 2;
    rr.cbufferIndex = 0;
    rdef.resources.push_back(rr);

    dxbc::SignatureElement ie;
    ie.semanticName = "TEXCOORD";
    ie.semanticIndex = 0;
    ie.componentType = dxbc::RegisterComponentType::Uint32;
    ie.reg = 0;
    ie.mask = 0x1;
    dxbc::SignatureElement oe;
    oe.semanticName = "SV_Target";
    oe.semanticIndex = 0;
    oe.systemValue = dxbc::SystemValue::Target;
    oe.componentType = dxbc::RegisterComponentType::Float32;
    oe.reg = 0;
    oe.mask = 0xF;

    const auto layout = analysis::BuildShaderLayout(ps, rdef);
    const auto* c2 = layout.FindCBuffer(2);
    CHECK(c2 != nullptr && c2->canUseNamedMembers);
    const auto sigs = analysis::BuildSignatureLayout(ps, {ie}, {oe}, {}, Mode::Readable, &layout);
    const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::Readable);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::Readable;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("cbuffer particle : register(b2) {") != std::string::npos);
    CHECK(hlsl.find("float4 g_vColorGraph[32] : packoffset(c0);") != std::string::npos);
    CHECK(hlsl.find("float4 g_vRandomGraph[32] : packoffset(c32);") != std::string::npos);
    CHECK(hlsl.find("float g_fDisplaceFactor : packoffset(c64);") != std::string::npos);
    CHECK(hlsl.find("g_vColorGraph[r0_u.x].w") != std::string::npos);
    CHECK(hlsl.find("uint v_texcoord: TEXCOORD0") != std::string::npos);
    CHECK(hlsl.find(") : SV_Target0 {") != std::string::npos);

    // 2. Fallback invariant: if dcl_constantbuffer is larger than matched live
    //    range (e.g. CB2[65] with dynamic access only to g_vColorGraph[32]),
    //    keep raw float4 array with in-cbuffer // RDEF layout comment.
    ps.phases[0].decls[0].cbVec4Size = 65;
    ps.phases[0].decls[0].operands[0].indices[1].imm = 65;
    const auto fb_layout = analysis::BuildShaderLayout(ps, rdef);
    const auto* fbc = fb_layout.FindCBuffer(2);
    CHECK(fbc != nullptr && !fbc->canUseNamedMembers);
    const auto fb_sigs = analysis::BuildSignatureLayout(ps, {ie}, {oe}, {}, Mode::Readable, &fb_layout);
    const auto fb_types = analysis::AnalyzeTypes(ps, fb_layout, fb_sigs, Mode::Readable);
    std::string fb_hlsl;
    CHECK(emit::EmitHlsl(ps, fb_layout, fb_sigs, fb_types, ifce, dbg, opts, fb_hlsl, err));
    CHECK(fb_hlsl.find("cbuffer particle_cb : register(b2) {\n  // RDEF layout:\n") != std::string::npos);
    CHECK(fb_hlsl.find("  //   c64: g_fDisplaceFactor\n  float4 particle[65];\n};") != std::string::npos);
  }

  // 3. Hoisted struct emitted right above its first using cbuffer + Google switch indent
  {
    dxbc::DecodedShader ps;
    ps.stage = dxbc::ShaderStage::Pixel;
    ps.major = 5;
    ps.minor = 0;
    ps.tempCount = 2;
    dxbc::Phase ph;
    ph.tempCount = 2;

    for (uint32_t b : {0u, 1u}) {
      dxbc::Declaration dcb;
      dcb.opcode = dxbc::Opcode::DclConstantBuffer;
      dcb.cbVec4Size = 1;
      dcb.numOperands = 1;
      dcb.operands[0].type = dxbc::OperandType::ConstantBuffer;
      dcb.operands[0].indexDims = 2;
      dcb.operands[0].indices[0].imm = b;
      dcb.operands[0].indices[1].imm = 1;
      ph.decls.push_back(dcb);
    }

    auto make_cb0 = [](uint32_t b) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::ConstantBuffer;
      op.numComponents = 4;
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = 0;
      op.indexDims = 2;
      op.indices[0].imm = b;
      op.indices[1].imm = 0;
      return op;
    };

    dxbc::Instruction sw;
    sw.opcode = dxbc::Opcode::Switch;
    sw.numOperands = 1;
    sw.operands[0] = make_cb0(1);
    ph.insts.push_back(sw);
    dxbc::Instruction cs0;
    cs0.opcode = dxbc::Opcode::Case;
    cs0.numOperands = 1;
    cs0.operands[0].type = dxbc::OperandType::Immediate32;
    cs0.operands[0].imm32[0] = 0;
    ph.insts.push_back(cs0);
    dxbc::Instruction mv;
    mv.opcode = dxbc::Opcode::Mov;
    mv.numOperands = 2;
    mv.operands[0] = make_temp_dst(0, 1);
    mv.operands[1] = make_cb0(0);
    ph.insts.push_back(mv);
    dxbc::Instruction brk;
    brk.opcode = dxbc::Opcode::Break;
    ph.insts.push_back(brk);
    dxbc::Instruction esw;
    esw.opcode = dxbc::Opcode::EndSwitch;
    ph.insts.push_back(esw);
    ps.phases.push_back(ph);

    dxbc::ReflectionInfo rdef;
    rdef.valid = true;
    dxbc::ReflectionCBuffer cb0;
    cb0.name = "PlainCB";
    cb0.sizeInBytes = 16;
    dxbc::ReflectionVar pv;
    pv.name = "g_plain";
    pv.startOffset = 0;
    pv.size = 4;
    pv.type.varClass = dxbc::ShaderVarClass::Scalar;
    pv.type.varType = dxbc::ShaderVarType::Float;
    pv.type.rows = 1;
    pv.type.cols = 1;
    cb0.vars = {pv};
    dxbc::ReflectionCBuffer cb1;
    cb1.name = "StructCB";
    cb1.sizeInBytes = 16;
    dxbc::ReflectionVar sv;
    sv.name = "g_s";
    sv.startOffset = 0;
    sv.size = 16;
    sv.type.varClass = dxbc::ShaderVarClass::Struct;
    sv.type.typeName = "MyBlk";
    dxbc::ReflectionVarType mf;
    mf.name = "mode";
    mf.offset = 0;
    mf.varClass = dxbc::ShaderVarClass::Scalar;
    mf.varType = dxbc::ShaderVarType::Uint;
    mf.rows = 1;
    mf.cols = 1;
    sv.type.members = {mf};
    cb1.vars = {sv};
    rdef.cbuffers = {cb0, cb1};
    dxbc::ReflectionResource rr0;
    rr0.name = "PlainCB";
    rr0.type = dxbc::ShaderInputType::CBuffer;
    rr0.bindPoint = 0;
    rr0.cbufferIndex = 0;
    dxbc::ReflectionResource rr1;
    rr1.name = "StructCB";
    rr1.type = dxbc::ShaderInputType::CBuffer;
    rr1.bindPoint = 1;
    rr1.cbufferIndex = 1;
    rdef.resources = {rr0, rr1};

    const auto layout = analysis::BuildShaderLayout(ps, rdef);
    const auto sigs = analysis::BuildSignatureLayout(ps, {}, {}, {}, Mode::Readable, &layout);
    const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::Readable);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::Readable;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    const size_t plain_pos = hlsl.find("cbuffer PlainCB : register(b0)");
    const size_t st_pos = hlsl.find("struct MyBlk {");
    const size_t scb_pos = hlsl.find("cbuffer StructCB : register(b1)");
    CHECK(plain_pos != std::string::npos && st_pos != std::string::npos && scb_pos != std::string::npos);
    CHECK(plain_pos < st_pos && st_pos < scb_pos);
    CHECK(hlsl.find("};\n\nstruct MyBlk {\n  uint mode;\n};\ncbuffer StructCB : register(b1)") != std::string::npos);
    CHECK(hlsl.find("  switch (g_s.mode) {\n    case 0u:\n      r0.x = g_plain;\n      break;\n  }") != std::string::npos);
  }

  // 4. Hoisted array of structs, blank line after locals, omitted icb.xyzw,
  //    and precedence-aware parens (no float reassociation).
  {
    dxbc::DecodedShader ps;
    ps.stage = dxbc::ShaderStage::Pixel;
    ps.major = 5;
    ps.minor = 0;
    ps.tempCount = 4;
    ps.icb.push_back({0x3F800000u, 0u, 0u, 0u});
    dxbc::Phase ph;
    ph.tempCount = 4;

    dxbc::Declaration dcb;
    dcb.opcode = dxbc::Opcode::DclConstantBuffer;
    dcb.cbVec4Size = 8;
    dcb.numOperands = 1;
    dcb.operands[0].type = dxbc::OperandType::ConstantBuffer;
    dcb.operands[0].indexDims = 2;
    dcb.operands[0].indices[0].imm = 0;
    dcb.operands[0].indices[1].imm = 8;
    ph.decls.push_back(dcb);

    auto make_cb = [](uint32_t row, uint8_t lane) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::ConstantBuffer;
      op.numComponents = 4;
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
      op.indexDims = 2;
      op.indices[0].imm = 0;
      op.indices[1].imm = row;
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

    // r0_u.x = v0.x; r0.y = (float)r0_u.x; r0.z = 1.0 / r0.y -> 1.0 / (float)r0_u.x
    dxbc::Operand in0;
    in0.type = dxbc::OperandType::Input;
    in0.numComponents = 4;
    in0.selMode = dxbc::OperandSelectionMode::Select1;
    in0.swizzle[0] = 0;
    in0.indexDims = 1;
    in0.indices[0].imm = 0;
    dxbc::Instruction m_in;
    m_in.opcode = dxbc::Opcode::UtoF;
    m_in.numOperands = 2;
    m_in.operands[0] = make_temp_dst(0, 2);
    m_in.operands[1] = in0;
    ph.insts.push_back(m_in);
    dxbc::Instruction div1;
    div1.opcode = dxbc::Opcode::Div;
    div1.numOperands = 3;
    div1.operands[0] = make_temp_dst(0, 4);
    div1.operands[1] = make_imm(0x3F800000u);
    div1.operands[2] = make_temp_src(0, 1);
    ph.insts.push_back(div1);

    // r1.x = mLights[1].pos.x + mLights[1].color.x; r1.y = r1.x + 1.0  (keeps parens around +)
    dxbc::Instruction a1;
    a1.opcode = dxbc::Opcode::Add;
    a1.numOperands = 3;
    a1.operands[0] = make_temp_dst(1, 1);
    a1.operands[1] = make_cb(2, 0);
    a1.operands[2] = make_cb(3, 0);
    ph.insts.push_back(a1);
    dxbc::Instruction a2;
    a2.opcode = dxbc::Opcode::Add;
    a2.numOperands = 3;
    a2.operands[0] = make_temp_dst(1, 2);
    a2.operands[1] = make_temp_src(1, 0);
    a2.operands[2] = make_imm(0x3F800000u);
    ph.insts.push_back(a2);

    // r1.z = mLights[0].pos.x - mLights[0].color.x; r1.w = r1.z >= 0.0
    dxbc::Instruction s1;
    s1.opcode = dxbc::Opcode::Add;
    s1.numOperands = 3;
    s1.operands[0] = make_temp_dst(1, 4);
    s1.operands[1] = make_cb(0, 0);
    s1.operands[2] = make_cb(1, 0);
    s1.operands[2].modifier = dxbc::OperandModifier::Neg;
    ph.insts.push_back(s1);
    dxbc::Instruction ge1;
    ge1.opcode = dxbc::Opcode::Ge;
    ge1.numOperands = 3;
    ge1.operands[0] = make_temp_dst(1, 8);
    ge1.operands[1] = make_temp_src(1, 2);
    ge1.operands[2] = make_imm(0u);
    ph.insts.push_back(ge1);

    // r2.x = dot(r3, icb[0].xyzw)
    dxbc::Operand icb_op;
    icb_op.type = dxbc::OperandType::ImmediateConstantBuffer;
    icb_op.numComponents = 4;
    icb_op.selMode = dxbc::OperandSelectionMode::Swizzle;
    icb_op.swizzle[0] = 0;
    icb_op.swizzle[1] = 1;
    icb_op.swizzle[2] = 2;
    icb_op.swizzle[3] = 3;
    icb_op.indexDims = 1;
    icb_op.indices[0].imm = 0;
    dxbc::Operand r3v;
    r3v.type = dxbc::OperandType::Temp;
    r3v.numComponents = 4;
    r3v.selMode = dxbc::OperandSelectionMode::Swizzle;
    r3v.swizzle[0] = 0;
    r3v.swizzle[1] = 1;
    r3v.swizzle[2] = 2;
    r3v.swizzle[3] = 3;
    r3v.indexDims = 1;
    r3v.indices[0].imm = 3;
    dxbc::Instruction dp;
    dp.opcode = dxbc::Opcode::Dp4;
    dp.numOperands = 3;
    dp.operands[0] = make_temp_dst(2, 1);
    dp.operands[1] = r3v;
    dp.operands[2] = icb_op;
    ph.insts.push_back(dp);

    // o0.x = r1.w ? 1.0 : (-1.0)
    dxbc::Instruction mc;
    mc.opcode = dxbc::Opcode::MovC;
    mc.numOperands = 4;
    mc.operands[0].type = dxbc::OperandType::Output;
    mc.operands[0].numComponents = 4;
    mc.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
    mc.operands[0].writeMask = 1;
    mc.operands[0].indexDims = 1;
    mc.operands[0].indices[0].imm = 0;
    mc.operands[1] = make_temp_src(1, 3);
    mc.operands[2] = make_imm(0x3F800000u);
    mc.operands[3] = make_imm(0xBF800000u);
    ph.insts.push_back(mc);

    // o0.y = r1.y; o0.z = r0.z; o0.w = r2.x
    auto emit_out = [&](uint8_t mask, uint32_t reg, uint8_t lane) {
      dxbc::Instruction mv;
      mv.opcode = dxbc::Opcode::Mov;
      mv.numOperands = 2;
      mv.operands[0] = mc.operands[0];
      mv.operands[0].writeMask = mask;
      mv.operands[1] = make_temp_src(reg, lane);
      ph.insts.push_back(mv);
    };
    emit_out(2, 1, 1);
    emit_out(4, 0, 2);
    emit_out(8, 2, 0);
    ps.phases.push_back(ph);

    dxbc::ReflectionInfo rdef;
    rdef.valid = true;
    dxbc::ReflectionCBuffer cb;
    cb.name = "LightsCB";
    cb.sizeInBytes = 128;
    dxbc::ReflectionVar lv;
    lv.name = "mLights";
    lv.startOffset = 0;
    lv.size = 128;
    lv.type.varClass = dxbc::ShaderVarClass::Struct;
    lv.type.typeName = "Light";
    lv.type.elements = 4;
    dxbc::ReflectionVarType lp;
    lp.name = "pos";
    lp.offset = 0;
    lp.varClass = dxbc::ShaderVarClass::Vector;
    lp.varType = dxbc::ShaderVarType::Float;
    lp.rows = 1;
    lp.cols = 4;
    dxbc::ReflectionVarType lc;
    lc.name = "color";
    lc.offset = 16;
    lc.varClass = dxbc::ShaderVarClass::Vector;
    lc.varType = dxbc::ShaderVarType::Float;
    lc.rows = 1;
    lc.cols = 4;
    lv.type.members = {lp, lc};
    cb.vars = {lv};
    rdef.cbuffers.push_back(cb);
    dxbc::ReflectionResource rr;
    rr.name = "LightsCB";
    rr.type = dxbc::ShaderInputType::CBuffer;
    rr.bindPoint = 0;
    rr.cbufferIndex = 0;
    rdef.resources.push_back(rr);

    dxbc::SignatureElement ie;
    ie.semanticName = "TEXCOORD";
    ie.semanticIndex = 0;
    ie.componentType = dxbc::RegisterComponentType::Uint32;
    ie.reg = 0;
    ie.mask = 0x1;
    dxbc::SignatureElement oe;
    oe.semanticName = "SV_Target";
    oe.semanticIndex = 0;
    oe.systemValue = dxbc::SystemValue::Target;
    oe.componentType = dxbc::RegisterComponentType::Float32;
    oe.reg = 0;
    oe.mask = 0xF;

    const auto layout = analysis::BuildShaderLayout(ps, rdef);
    const auto sigs = analysis::BuildSignatureLayout(ps, {ie}, {oe}, {}, Mode::Readable, &layout);
    const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::Readable);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::Readable;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("struct Light {\n  float4 pos;\n  float4 color;\n};\ncbuffer LightsCB : register(b0) {\n  Light mLights[4] : packoffset(c0);\n};") != std::string::npos);
    CHECK(hlsl.find("mLights[1].pos.x + mLights[1].color.x") != std::string::npos);
    CHECK(hlsl.find("1.0 / (float)v_texcoord") != std::string::npos);
    CHECK(hlsl.find("dot(r3, icb[0])") != std::string::npos);
    CHECK(hlsl.find("mLights[0].pos.x - mLights[0].color.x >= 0.0") != std::string::npos);
    CHECK(hlsl.find("? 1.0 : -1.0;") != std::string::npos);
    CHECK(hlsl.find("bool4 r1_b = false;\n\n  ") != std::string::npos);
  }
}
