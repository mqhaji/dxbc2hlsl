// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "test_common.h"

void TestReadableModeNamedCBufferAndFolding() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::COMPUTE;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 2;

  dxbc::Phase phase;
  phase.temp_count = 2;

  // dcl_constantbuffer cb0[2], immediateIndexed
  dxbc::Declaration dcb;
  dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
  dcb.cb_vec4_size = 2;
  dcb.num_operands = 1;
  dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
  dcb.operands[0].index_dims = 2;
  dcb.operands[0].indices[0].imm = 0;
  dcb.operands[0].indices[1].imm = 2;
  phase.decls.push_back(dcb);

  dxbc::ReflectionInfo rdef;
  rdef.valid = true;
  dxbc::ReflectionCBuffer cb;
  cb.name = "Params";
  cb.size_in_bytes = 32;
  dxbc::ReflectionVar v0;
  v0.name = "g_color";
  v0.start_offset = 0;
  v0.size = 16;
  v0.type.var_class = dxbc::ShaderVarClass::VECTOR;
  v0.type.var_type = dxbc::ShaderVarType::FLOAT;
  v0.type.rows = 1;
  v0.type.cols = 4;
  dxbc::ReflectionVar v1;
  v1.name = "g_scale";
  v1.start_offset = 16;
  v1.size = 4;
  v1.type.var_class = dxbc::ShaderVarClass::SCALAR;
  v1.type.var_type = dxbc::ShaderVarType::FLOAT;
  v1.type.rows = 1;
  v1.type.cols = 1;
  cb.vars = {v0, v1};
  rdef.cbuffers.push_back(cb);
  dxbc::ReflectionResource rr;
  rr.name = "Params";
  rr.type = dxbc::ShaderInputType::C_BUFFER;
  rr.bind_point = 0;
  rr.cbuffer_index = 0;
  rdef.resources.push_back(rr);

  auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    if (is_src) {
      op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.sel_mode = dxbc::OperandSelectionMode::MASK;
      op.write_mask = mask;
    }
    return op;
  };
  auto make_cb = [](uint32_t row, uint8_t lane) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::CONSTANT_BUFFER;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
    op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    op.index_dims = 2;
    op.indices[0].imm = 0;
    op.indices[1].imm = row;
    return op;
  };

  // r0.x = g_color.x * g_scale (single-use -> should fold in Readable!)
  dxbc::Instruction mul;
  mul.opcode = dxbc::Opcode::MUL;
  mul.num_operands = 3;
  mul.operands[0] = make_temp(0, 1);
  mul.operands[1] = make_cb(0, 0);
  mul.operands[2] = make_cb(1, 0);
  phase.insts.push_back(mul);

  // r1.x = r0.x + g_color.y
  dxbc::Instruction add;
  add.opcode = dxbc::Opcode::ADD;
  add.num_operands = 3;
  add.operands[0] = make_temp(1, 1);
  add.operands[1] = make_temp(0, 0, true, 0);
  add.operands[2] = make_cb(0, 1);
  phase.insts.push_back(add);

  // Float comparison + negated if (testNonZero=false) MUST keep !(...) for NaN safety!
  dxbc::Instruction lt;
  lt.opcode = dxbc::Opcode::LT;
  lt.num_operands = 3;
  lt.operands[0] = make_temp(0, 2);
  lt.operands[1] = make_temp(1, 0, true, 0);
  lt.operands[2] = make_cb(1, 0);
  phase.insts.push_back(lt);

  dxbc::Instruction ifn;
  ifn.opcode = dxbc::Opcode::IF;
  ifn.test_non_zero = false;
  ifn.num_operands = 1;
  ifn.operands[0] = make_temp(0, 0, true, 1);
  phase.insts.push_back(ifn);

  dxbc::Instruction body_op;
  body_op.opcode = dxbc::Opcode::MOV;
  body_op.num_operands = 2;
  body_op.operands[0] = make_temp(2, 1);
  body_op.operands[1] = make_cb(1, 0);
  phase.insts.push_back(body_op);

  dxbc::Instruction ei;
  ei.opcode = dxbc::Opcode::END_IF;
  phase.insts.push_back(ei);

  shader.phases.push_back(phase);
  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto* cb0 = layout.FindCBuffer(0);
  CHECK(cb0 != nullptr && cb0->can_use_named_members);

  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, Mode::READABLE);
  CHECK(!types.phases[0].IsDefSkipped(0));  // mul NOT contracted into add (0-ULP exact!)
  CHECK(types.phases[0].IsDefSkipped(1));   // single-use add folded into lt!

  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  dbg.valid = true;
  dbg.source_file = "test.hlsl";
  Options opts;
  opts.mode = Mode::READABLE;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("// Source: test.hlsl") != std::string::npos);
  CHECK(hlsl.find("packoffset(c0") != std::string::npos);
  CHECK(hlsl.find("g_color.x * g_scale") != std::string::npos);
  CHECK(hlsl.find("if (!r0_b.y)") != std::string::npos && hlsl.find(">=") == std::string::npos);  // NaN-safe float negation without redundant parens!
}

void TestStructMatrixCBufferAndFormatting() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::PIXEL;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 2;

  dxbc::Phase phase;
  phase.temp_count = 2;

  dxbc::Declaration dcb;
  dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
  dcb.cb_vec4_size = 5;
  dcb.num_operands = 1;
  dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
  dcb.operands[0].index_dims = 2;
  dcb.operands[0].indices[0].imm = 0;
  dcb.operands[0].indices[1].imm = 5;
  phase.decls.push_back(dcb);

  dxbc::ReflectionInfo rdef;
  rdef.valid = true;
  dxbc::ReflectionCBuffer cb;
  cb.name = "Frame";
  cb.size_in_bytes = 80;
  dxbc::ReflectionVar v_root;
  v_root.name = "globals";
  v_root.start_offset = 0;
  v_root.size = 80;
  v_root.type.var_class = dxbc::ShaderVarClass::STRUCT;
  v_root.type.type_name = "FrameGlobals";
  dxbc::ReflectionVarType m_mat;
  m_mat.name = "mView";
  m_mat.offset = 0;
  m_mat.var_class = dxbc::ShaderVarClass::MATRIX_ROWS;
  m_mat.var_type = dxbc::ShaderVarType::FLOAT;
  m_mat.rows = 4;
  m_mat.cols = 4;
  dxbc::ReflectionVarType m_gain;
  m_gain.name = "mGain";
  m_gain.offset = 64;
  m_gain.var_class = dxbc::ShaderVarClass::SCALAR;
  m_gain.var_type = dxbc::ShaderVarType::FLOAT;
  m_gain.rows = 1;
  m_gain.cols = 1;
  v_root.type.members = {m_mat, m_gain};
  cb.vars = {v_root};
  rdef.cbuffers.push_back(cb);
  dxbc::ReflectionResource rr;
  rr.name = "Frame";
  rr.type = dxbc::ShaderInputType::C_BUFFER;
  rr.bind_point = 0;
  rr.cbuffer_index = 0;
  rdef.resources.push_back(rr);

  auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    if (is_src) {
      op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.sel_mode = dxbc::OperandSelectionMode::MASK;
      op.write_mask = mask;
    }
    return op;
  };
  auto make_cb = [](uint32_t row, uint8_t lane) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::CONSTANT_BUFFER;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
    op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    op.index_dims = 2;
    op.indices[0].imm = 0;
    op.indices[1].imm = row;
    return op;
  };
  auto make_imm_f = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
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
  add1.opcode = dxbc::Opcode::ADD;
  add1.num_operands = 3;
  add1.operands[0] = make_temp(0, 1);
  add1.operands[1] = make_cb(1, 0);
  add1.operands[2] = make_cb(4, 0);
  phase.insts.push_back(add1);

  dxbc::Operand out_op;
  out_op.type = dxbc::OperandType::OUTPUT;
  out_op.num_components = 4;
  out_op.sel_mode = dxbc::OperandSelectionMode::MASK;
  out_op.write_mask = 1;
  out_op.index_dims = 1;
  out_op.indices[0].imm = 0;

  dxbc::Instruction o_use1;
  o_use1.opcode = dxbc::Opcode::MOV;
  o_use1.num_operands = 2;
  o_use1.operands[0] = out_op;
  o_use1.operands[1] = make_temp(0, 0, true, 0);
  phase.insts.push_back(o_use1);

  dxbc::Instruction self_mov;
  self_mov.opcode = dxbc::Opcode::MOV;
  self_mov.num_operands = 2;
  self_mov.operands[0] = make_temp(0, 1);
  self_mov.operands[1] = make_temp(0, 0, true, 0);
  phase.insts.push_back(self_mov);

  dxbc::Instruction sub_assign;
  sub_assign.opcode = dxbc::Opcode::ADD;
  sub_assign.num_operands = 3;
  sub_assign.operands[0] = make_temp(0, 1);
  sub_assign.operands[1] = make_temp(0, 0, true, 0);
  sub_assign.operands[2] = make_cb(4, 0);
  sub_assign.operands[2].modifier = dxbc::OperandModifier::NEG;
  phase.insts.push_back(sub_assign);

  dxbc::Instruction o_use2;
  o_use2.opcode = dxbc::Opcode::MOV;
  o_use2.num_operands = 2;
  o_use2.operands[0] = out_op;
  o_use2.operands[0].write_mask = 2;
  o_use2.operands[1] = make_temp(0, 0, true, 0);
  phase.insts.push_back(o_use2);

  dxbc::Instruction mx;
  mx.opcode = dxbc::Opcode::MAX;
  mx.num_operands = 3;
  mx.operands[0] = make_temp(1, 1);
  mx.operands[1] = make_temp(0, 0, true, 0);
  mx.operands[2] = make_imm_f(0u);
  phase.insts.push_back(mx);

  dxbc::Instruction mn;
  mn.opcode = dxbc::Opcode::MIN;
  mn.num_operands = 3;
  mn.operands[0] = make_temp(0, 1);
  mn.operands[1] = make_temp(1, 0, true, 0);
  mn.operands[2] = make_imm_f(0x3F800000u);
  phase.insts.push_back(mn);

  dxbc::Instruction if1;
  if1.opcode = dxbc::Opcode::IF;
  if1.test_non_zero = true;
  if1.num_operands = 1;
  if1.operands[0] = make_temp(0, 0, true, 0);
  phase.insts.push_back(if1);
  dxbc::Instruction m_a;
  m_a.opcode = dxbc::Opcode::MOV;
  m_a.num_operands = 2;
  m_a.operands[0] = make_temp(0, 2);
  m_a.operands[1] = make_imm_f(0x3F800000u);
  phase.insts.push_back(m_a);
  dxbc::Instruction es;
  es.opcode = dxbc::Opcode::ELSE;
  phase.insts.push_back(es);
  dxbc::Instruction if2;
  if2.opcode = dxbc::Opcode::IF;
  if2.test_non_zero = true;
  if2.num_operands = 1;
  if2.operands[0] = make_temp(0, 0, true, 2);
  phase.insts.push_back(if2);
  dxbc::Instruction m_b;
  m_b.opcode = dxbc::Opcode::MOV;
  m_b.num_operands = 2;
  m_b.operands[0] = make_temp(0, 2);
  m_b.operands[1] = make_imm_f(0x40000000u);
  phase.insts.push_back(m_b);
  dxbc::Instruction ei1;
  ei1.opcode = dxbc::Opcode::END_IF;
  phase.insts.push_back(ei1);
  dxbc::Instruction ei2;
  ei2.opcode = dxbc::Opcode::END_IF;
  phase.insts.push_back(ei2);

  shader.phases.push_back(phase);

  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semantic_name = "SV_Position";
  sp.system_value = dxbc::SystemValue::POSITION;
  sp.component_type = dxbc::RegisterComponentType::FLOAT32;
  sp.reg = 0;
  sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement st;
  st.semantic_name = "SV_Target";
  st.semantic_index = 0;
  st.system_value = dxbc::SystemValue::TARGET;
  st.component_type = dxbc::RegisterComponentType::FLOAT32;
  st.reg = 0;
  st.mask = 0xF;
  osgn.push_back(st);

  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto* cb0 = layout.FindCBuffer(0);
  CHECK(cb0 != nullptr && cb0->can_use_named_members && cb0->named_vars.size() == 2);
  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, osgn, {}, Mode::READABLE, &layout);
  CHECK(sigs.inputs[0].field_name == "v_pos");
  CHECK(sigs.outputs[0].field_name == "o0");

  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, Mode::READABLE);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::READABLE;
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
    gap_rdef.cbuffers[0].size_in_bytes = 112;
    const auto gap_layout = analysis::BuildShaderLayout(shader, gap_rdef);
    const auto* gcb = gap_layout.FindCBuffer(0);
    CHECK(gcb != nullptr && gcb->can_use_named_members);
    CHECK(gap_layout.hoisted_c_buffer_structs.empty());
    CHECK(gcb->decl_items.size() == 3 && !gcb->decl_items[0].is_struct && !gcb->decl_items[1].is_struct && !gcb->decl_items[2].is_struct);
  }
}

void TestMadPreciseAndWhileLoop() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::PIXEL;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 4;

  dxbc::Phase phase;
  phase.temp_count = 4;

  auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    if (is_src) {
      op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.sel_mode = dxbc::OperandSelectionMode::MASK;
      op.write_mask = mask;
    }
    return op;
  };
  auto make_imm_f = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };
  auto make_out = [](uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::OUTPUT;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::MASK;
    op.write_mask = mask;
    op.index_dims = 1;
    op.indices[0].imm = 0;
    return op;
  };
  auto make_in = [](uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::INPUT;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.swizzle[0] = 0;
    op.swizzle[1] = 1;
    op.swizzle[2] = 2;
    op.swizzle[3] = 3;
    op.index_dims = 1;
    op.indices[0].imm = 0;
    (void)mask;
    return op;
  };

  // inst 0: add r0.xy, v0.xy, (-0.5, -0.5) -> broadcast negative literal fold!
  dxbc::Instruction add_neg;
  add_neg.opcode = dxbc::Opcode::ADD;
  add_neg.num_operands = 3;
  add_neg.operands[0] = make_temp(0, 0x3);
  add_neg.operands[1] = make_in(0x3);
  add_neg.operands[2] = make_imm_f(0xBF000000u);  // -0.5f
  phase.insts.push_back(add_neg);

  // inst 1: mad r1.x, r0.x, r0.y, r0.x (c from Add -> NO precise needed)
  dxbc::Instruction mad_clean;
  mad_clean.opcode = dxbc::Opcode::MAD;
  mad_clean.num_operands = 4;
  mad_clean.operands[0] = make_temp(1, 1);
  mad_clean.operands[1] = make_temp(0, 0, true, 0);
  mad_clean.operands[2] = make_temp(0, 0, true, 1);
  mad_clean.operands[3] = make_temp(0, 0, true, 0);
  phase.insts.push_back(mad_clean);

  // inst 2: mul r2.x, r0.x, r0.y
  dxbc::Instruction mul_inst;
  mul_inst.opcode = dxbc::Opcode::MUL;
  mul_inst.num_operands = 3;
  mul_inst.operands[0] = make_temp(2, 1);
  mul_inst.operands[1] = make_temp(0, 0, true, 0);
  mul_inst.operands[2] = make_temp(0, 0, true, 1);
  phase.insts.push_back(mul_inst);

  // inst 3: mad r1.y, r0.x, r0.y, r2.x (c from Mul -> precise NEEDED)
  dxbc::Instruction mad_precise;
  mad_precise.opcode = dxbc::Opcode::MAD;
  mad_precise.num_operands = 4;
  mad_precise.operands[0] = make_temp(1, 2);
  mad_precise.operands[1] = make_temp(0, 0, true, 0);
  mad_precise.operands[2] = make_temp(0, 0, true, 1);
  mad_precise.operands[3] = make_temp(2, 0, true, 0);
  phase.insts.push_back(mad_precise);

  // inst 4: mov r3.x, 0 (int counter)
  dxbc::Instruction mov0;
  mov0.opcode = dxbc::Opcode::MOV;
  mov0.num_operands = 2;
  mov0.operands[0] = make_temp(3, 1);
  mov0.operands[1] = make_imm_f(0u);
  phase.insts.push_back(mov0);

  // inst 5..10: loop { ige r3.y, r3.x, 10; breakc_nz r3.y; iadd r3.x, r3.x, 1; }
  dxbc::Instruction lp;
  lp.opcode = dxbc::Opcode::LOOP;
  phase.insts.push_back(lp);
  dxbc::Instruction ige;
  ige.opcode = dxbc::Opcode::I_GE;
  ige.num_operands = 3;
  ige.operands[0] = make_temp(3, 2);
  ige.operands[1] = make_temp(3, 0, true, 0);
  ige.operands[2] = make_imm_f(10u);
  phase.insts.push_back(ige);
  dxbc::Instruction bc;
  bc.opcode = dxbc::Opcode::BREAK_C;
  bc.test_non_zero = true;
  bc.num_operands = 1;
  bc.operands[0] = make_temp(3, 0, true, 1);
  phase.insts.push_back(bc);
  dxbc::Instruction inc;
  inc.opcode = dxbc::Opcode::I_ADD;
  inc.num_operands = 3;
  inc.operands[0] = make_temp(3, 1);
  inc.operands[1] = make_temp(3, 0, true, 0);
  inc.operands[2] = make_imm_f(1u);
  phase.insts.push_back(inc);
  dxbc::Instruction elp;
  elp.opcode = dxbc::Opcode::END_LOOP;
  phase.insts.push_back(elp);

  // Float NaN-safe loop: loop { lt r0.z, r1.x, 1.0; breakc_nz r0.z; ... }
  dxbc::Instruction lp2;
  lp2.opcode = dxbc::Opcode::LOOP;
  phase.insts.push_back(lp2);
  dxbc::Instruction flt;
  flt.opcode = dxbc::Opcode::LT;
  flt.num_operands = 3;
  flt.operands[0] = make_temp(0, 4);
  flt.operands[1] = make_temp(1, 0, true, 0);
  flt.operands[2] = make_imm_f(0x3F800000u);
  phase.insts.push_back(flt);
  dxbc::Instruction bc2;
  bc2.opcode = dxbc::Opcode::BREAK_C;
  bc2.test_non_zero = true;
  bc2.num_operands = 1;
  bc2.operands[0] = make_temp(0, 0, true, 2);
  phase.insts.push_back(bc2);
  dxbc::Instruction add1;
  add1.opcode = dxbc::Opcode::ADD;
  add1.num_operands = 3;
  add1.operands[0] = make_temp(1, 1);
  add1.operands[1] = make_temp(1, 0, true, 0);
  add1.operands[2] = make_imm_f(0x3F800000u);
  phase.insts.push_back(add1);
  dxbc::Instruction elp2;
  elp2.opcode = dxbc::Opcode::END_LOOP;
  phase.insts.push_back(elp2);

  // Write r1.xy and r3.x to output so nothing is dead.
  dxbc::Instruction o1;
  o1.opcode = dxbc::Opcode::MOV;
  o1.num_operands = 2;
  o1.operands[0] = make_out(0x3);
  o1.operands[1] = make_temp(1, 0, true, 0);
  o1.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
  o1.operands[1].swizzle[0] = 0;
  o1.operands[1].swizzle[1] = 1;
  o1.operands[1].swizzle[2] = 0;
  o1.operands[1].swizzle[3] = 0;
  phase.insts.push_back(o1);

  dxbc::Instruction o2;
  o2.opcode = dxbc::Opcode::ITO_F;
  o2.num_operands = 2;
  o2.operands[0] = make_out(0x4);
  o2.operands[1] = make_temp(3, 0, true, 0);
  phase.insts.push_back(o2);

  shader.phases.push_back(phase);
  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semantic_name = "SV_Position";
  sp.system_value = dxbc::SystemValue::POSITION;
  sp.component_type = dxbc::RegisterComponentType::FLOAT32;
  sp.reg = 0;
  sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement st;
  st.semantic_name = "SV_Target";
  st.semantic_index = 0;
  st.system_value = dxbc::SystemValue::TARGET;
  st.component_type = dxbc::RegisterComponentType::FLOAT32;
  st.reg = 0;
  st.mask = 0xF;
  osgn.push_back(st);

  analysis::ShaderLayout layout;
  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, osgn, {}, Mode::READABLE, &layout);
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, Mode::READABLE);
  const auto& pt = types.phases[0];
  CHECK(!pt.MadNeedsPrecise(1));
  CHECK(pt.MadNeedsPrecise(3));

  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::READABLE;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("v_pos.xy - 0.5") != std::string::npos);
  CHECK(hlsl.find("dxbc_mad") == std::string::npos);
  CHECK(hlsl.find("precise float _m0 = mad(") != std::string::npos);
  CHECK(hlsl.find("{\n  precise float") == std::string::npos);
  CHECK(hlsl.find("[loop]\n  for (r3_i.x = 0; r3_i.x < 10; r3_i.x++) {") != std::string::npos);
  CHECK(hlsl.find("[loop]\n  while (!(r1.x < 1.0))") != std::string::npos);
  CHECK(hlsl.find("while (true)") == std::string::npos);
}

void TestLookupTablesAndFormatting() {
  using namespace dxbc2hlsl;
  // 1. O(1) resource lookup (both < 64 and >= 64 fallback).
  analysis::ShaderLayout layout;
  analysis::CBufferLayout c0, c70;
  c0.range_id = 3;
  c0.name = "cbA";
  c70.range_id = 70;
  c70.name = "cbB";
  c0.named_vars = {
      {"first", 0, analysis::ValueType::FLOAT32, 4, 0},
      {"arr", 16, analysis::ValueType::FLOAT32, 4, 3},  // 16..63
      {"last", 80, analysis::ValueType::UINT32, 1, 0},  // 80..83 (gap at 64..79)
  };
  layout.cbuffers = {c0, c70};
  layout.cbuffer_idx[3] = 0;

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
  shader.stage = dxbc::ShaderStage::PIXEL;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 1;
  dxbc::Phase phase;
  phase.temp_count = 1;
  dxbc::Instruction mov_neg;
  mov_neg.opcode = dxbc::Opcode::MOV;
  mov_neg.num_operands = 2;
  mov_neg.operands[0].type = dxbc::OperandType::TEMP;
  mov_neg.operands[0].num_components = 4;
  mov_neg.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
  mov_neg.operands[0].write_mask = 8;
  mov_neg.operands[0].index_dims = 1;
  mov_neg.operands[0].indices[0].imm = 0;
  mov_neg.operands[1].type = dxbc::OperandType::INPUT;
  mov_neg.operands[1].num_components = 4;
  mov_neg.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
  mov_neg.operands[1].swizzle[0] = 1;
  mov_neg.operands[1].modifier = dxbc::OperandModifier::NEG;
  mov_neg.operands[1].index_dims = 1;
  mov_neg.operands[1].indices[0].imm = 0;
  phase.insts.push_back(mov_neg);
  shader.phases.push_back(phase);
  std::vector<dxbc::SignatureElement> isgn;
  dxbc::SignatureElement sp;
  sp.semantic_name = "SV_Position";
  sp.system_value = dxbc::SystemValue::POSITION;
  sp.component_type = dxbc::RegisterComponentType::FLOAT32;
  sp.reg = 0;
  sp.mask = 0xF;
  isgn.push_back(sp);
  analysis::ShaderLayout empty_layout;
  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, {}, {}, Mode::READABLE, &empty_layout);
  const auto types = analysis::AnalyzeTypes(shader, empty_layout, sigs, Mode::READABLE);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::READABLE;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, empty_layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("r0.w = -v_pos.y;") != std::string::npos);
}

void TestBroadcastCoordAndPartialRdef() {
  using namespace dxbc2hlsl;
  // 1. StoreUavTyped on RWTexture2D with broadcast 0u must emit uint2(0u, 0u)
  dxbc::DecodedShader cs;
  cs.stage = dxbc::ShaderStage::COMPUTE;
  cs.major = 5;
  cs.minor = 0;
  cs.temp_count = 1;
  cs.thread_group_size[0] = cs.thread_group_size[1] = cs.thread_group_size[2] = 1;
  dxbc::Phase cph;
  cph.temp_count = 1;
  dxbc::Declaration du;
  du.opcode = dxbc::Opcode::DCL_UAV_TYPED;
  du.resource_dim = dxbc::ResourceDim::TEXTURE2_D;
  du.return_type[0] = dxbc::ReturnType::FLOAT;
  du.num_operands = 1;
  du.operands[0].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
  du.operands[0].index_dims = 1;
  du.operands[0].indices[0].imm = 0;
  cph.decls.push_back(du);
  dxbc::Instruction st;
  st.opcode = dxbc::Opcode::STORE_UAV_TYPED;
  st.num_operands = 3;
  st.operands[0] = du.operands[0];
  st.operands[1].type = dxbc::OperandType::IMMEDIATE32;
  st.operands[1].num_components = 4;
  st.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
  st.operands[2] = st.operands[1];
  cph.insts.push_back(st);
  cs.phases.push_back(cph);
  dxbc::ReflectionInfo empty_rdef;
  const auto c_layout = analysis::BuildShaderLayout(cs, empty_rdef);
  analysis::SignatureLayout empty_sigs;
  const auto c_types = analysis::AnalyzeTypes(cs, c_layout, empty_sigs, Mode::READABLE);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::READABLE;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(cs, c_layout, empty_sigs, c_types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("u0[uint2(0u, 0u)]") != std::string::npos);

  // 2. mad((-r0.x), ...) -> mad(-r0.x, ...)
  dxbc::DecodedShader ps;
  ps.stage = dxbc::ShaderStage::PIXEL;
  ps.major = 5;
  ps.minor = 0;
  ps.temp_count = 1;
  dxbc::Phase pph;
  pph.temp_count = 1;
  dxbc::Declaration dcb;
  dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
  dcb.cb_vec4_size = 2;
  dcb.num_operands = 1;
  dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
  dcb.operands[0].index_dims = 2;
  dcb.operands[0].indices[0].imm = 0;
  dcb.operands[0].indices[1].imm = 2;
  pph.decls.push_back(dcb);
  dxbc::Instruction mad;
  mad.opcode = dxbc::Opcode::MAD;
  mad.num_operands = 4;
  mad.operands[0].type = dxbc::OperandType::OUTPUT;
  mad.operands[0].num_components = 4;
  mad.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
  mad.operands[0].write_mask = 1;
  mad.operands[0].index_dims = 1;
  mad.operands[0].indices[0].imm = 0;
  mad.operands[1].type = dxbc::OperandType::INPUT;
  mad.operands[1].num_components = 4;
  mad.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
  mad.operands[1].swizzle[0] = 0;
  mad.operands[1].modifier = dxbc::OperandModifier::NEG;
  mad.operands[1].index_dims = 1;
  mad.operands[1].indices[0].imm = 0;
  mad.operands[2].type = dxbc::OperandType::CONSTANT_BUFFER;
  mad.operands[2].num_components = 4;
  mad.operands[2].sel_mode = dxbc::OperandSelectionMode::SELECT1;
  mad.operands[2].swizzle[0] = 0;
  mad.operands[2].index_dims = 2;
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
  cb.size_in_bytes = 32;
  dxbc::ReflectionVar vf;
  vf.name = "mScale";
  vf.start_offset = 0;
  vf.size = 4;
  vf.type.var_class = dxbc::ShaderVarClass::SCALAR;
  vf.type.var_type = dxbc::ShaderVarType::FLOAT;
  vf.type.rows = 1;
  vf.type.cols = 1;
  dxbc::ReflectionVar vf2;
  vf2.name = "mBias";
  vf2.start_offset = 4;
  vf2.size = 4;
  vf2.type.var_class = dxbc::ShaderVarClass::SCALAR;
  vf2.type.var_type = dxbc::ShaderVarType::FLOAT;
  vf2.type.rows = 1;
  vf2.type.cols = 1;
  dxbc::ReflectionVar vd;
  vd.name = "mUnusedDbl";
  vd.start_offset = 16;
  vd.size = 8;
  vd.type.var_class = dxbc::ShaderVarClass::SCALAR;
  vd.type.var_type = dxbc::ShaderVarType::DOUBLE;
  vd.type.rows = 1;
  vd.type.cols = 1;
  cb.vars = {vf, vf2, vd};
  rdef.cbuffers.push_back(cb);
  dxbc::ReflectionResource rr;
  rr.name = "Partial";
  rr.type = dxbc::ShaderInputType::C_BUFFER;
  rr.bind_point = 0;
  rr.cbuffer_index = 0;
  rdef.resources.push_back(rr);

  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semantic_name = "SV_Position";
  sp.system_value = dxbc::SystemValue::POSITION;
  sp.component_type = dxbc::RegisterComponentType::FLOAT32;
  sp.reg = 0;
  sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement so;
  so.semantic_name = "SV_Target";
  so.system_value = dxbc::SystemValue::TARGET;
  so.component_type = dxbc::RegisterComponentType::FLOAT32;
  so.reg = 0;
  so.mask = 0xF;
  osgn.push_back(so);

  const auto p_layout = analysis::BuildShaderLayout(ps, rdef);
  CHECK(p_layout.FindCBuffer(0) != nullptr && p_layout.FindCBuffer(0)->can_use_named_members);
  const auto p_sigs = analysis::BuildSignatureLayout(ps, isgn, osgn, {}, Mode::READABLE, &p_layout);
  const auto p_types = analysis::AnalyzeTypes(ps, p_layout, p_sigs, Mode::READABLE);
  CHECK(emit::EmitHlsl(ps, p_layout, p_sigs, p_types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("mad(-v_pos.x, mScale, mBias)") != std::string::npos);
}

void TestMovAbsOnUintTemp() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader cs;
  cs.stage = dxbc::ShaderStage::COMPUTE;
  cs.major = 5;
  cs.minor = 0;
  cs.temp_count = 2;
  cs.thread_group_size[0] = cs.thread_group_size[1] = cs.thread_group_size[2] = 1;
  dxbc::Phase ph;
  ph.temp_count = 2;
  dxbc::Declaration du;
  du.opcode = dxbc::Opcode::DCL_UAV_RAW;
  du.resource_dim = dxbc::ResourceDim::RAW_BUFFER;
  du.num_operands = 1;
  du.operands[0].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
  du.operands[0].index_dims = 1;
  du.operands[0].indices[0].imm = 0;
  ph.decls.push_back(du);

  // ld_raw r0.x, 0, u0
  dxbc::Instruction ld;
  ld.opcode = dxbc::Opcode::LD_RAW;
  ld.num_operands = 3;
  ld.operands[0].type = dxbc::OperandType::TEMP;
  ld.operands[0].num_components = 4;
  ld.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
  ld.operands[0].write_mask = 1;
  ld.operands[0].index_dims = 1;
  ld.operands[0].indices[0].imm = 0;
  ld.operands[1].type = dxbc::OperandType::IMMEDIATE32;
  ld.operands[1].num_components = 4;
  ld.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
  ld.operands[2] = du.operands[0];
  ld.operands[2].num_components = 4;
  ld.operands[2].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
  ph.insts.push_back(ld);

  // mov r1.x, |r0.x|  (Abs modifier on raw uint temp MUST emit abs(asfloat(...)))
  dxbc::Instruction mv;
  mv.opcode = dxbc::Opcode::MOV;
  mv.num_operands = 2;
  mv.operands[0] = ld.operands[0];
  mv.operands[0].indices[0].imm = 1;
  mv.operands[1] = ld.operands[0];
  mv.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
  mv.operands[1].modifier = dxbc::OperandModifier::ABS;
  ph.insts.push_back(mv);

  // store_raw u0.x, 4, r1.x
  dxbc::Instruction st;
  st.opcode = dxbc::Opcode::STORE_RAW;
  st.num_operands = 3;
  st.operands[0] = du.operands[0];
  st.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
  st.operands[0].write_mask = 1;
  st.operands[1] = ld.operands[1];
  st.operands[1].imm32[0] = 4;
  st.operands[2] = mv.operands[0];
  st.operands[2].sel_mode = dxbc::OperandSelectionMode::SELECT1;
  ph.insts.push_back(st);

  cs.phases.push_back(ph);
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(cs, rdef);
  analysis::SignatureLayout sigs;
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  std::string hlsl, err;
  for (Mode m : {Mode::READABLE, Mode::EXACT}) {
    const auto types = analysis::AnalyzeTypes(cs, layout, sigs, m);
    Options opts;
    opts.mode = m;
    CHECK(emit::EmitHlsl(cs, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("abs(asfloat(") != std::string::npos);
  }
}

void TestReadabilityFormatting() {
  using namespace dxbc2hlsl;
  auto make_temp = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::MASK;
    op.write_mask = mask;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_temp_src = [](uint32_t reg, uint8_t s0, uint8_t s1, uint8_t s2,
                          uint8_t s3, dxbc::OperandModifier mod = dxbc::OperandModifier::NONE) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.swizzle[0] = s0;
    op.swizzle[1] = s1;
    op.swizzle[2] = s2;
    op.swizzle[3] = s3;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    op.modifier = mod;
    return op;
  };
  auto make_imm = [](uint32_t v) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = v;
    return op;
  };

  // 1. VSOut + (-abs(a)) + b -> b - abs(a) + abs() without outer parens
  {
    dxbc::DecodedShader vs;
    vs.stage = dxbc::ShaderStage::VERTEX;
    vs.major = 5;
    vs.minor = 0;
    vs.temp_count = 2;
    dxbc::Phase ph;
    ph.temp_count = 2;
    dxbc::Instruction add1;
    add1.opcode = dxbc::Opcode::ADD;
    add1.num_operands = 3;
    add1.operands[0] = make_temp(0, 1);
    add1.operands[1] = make_temp_src(1, 0, 0, 0, 0, dxbc::OperandModifier::ABS_NEG);
    add1.operands[2] = make_imm(0x3F800000u);
    ph.insts.push_back(add1);
    dxbc::Instruction add2;
    add2.opcode = dxbc::Opcode::ADD;
    add2.num_operands = 3;
    add2.operands[0] = make_temp(0, 2);
    add2.operands[1] = make_temp_src(1, 0, 0, 0, 0, dxbc::OperandModifier::ABS);
    add2.operands[2] = make_temp_src(1, 1, 1, 1, 1, dxbc::OperandModifier::ABS);
    ph.insts.push_back(add2);
    dxbc::Instruction mv;
    mv.opcode = dxbc::Opcode::MOV;
    mv.num_operands = 2;
    mv.operands[0].type = dxbc::OperandType::OUTPUT;
    mv.operands[0].num_components = 4;
    mv.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
    mv.operands[0].write_mask = 3;
    mv.operands[0].index_dims = 1;
    mv.operands[0].indices[0].imm = 0;
    mv.operands[1] = make_temp_src(0, 0, 1, 0, 0);
    ph.insts.push_back(mv);
    vs.phases.push_back(ph);
    dxbc::SignatureElement oe;
    oe.semantic_name = "SV_Position";
    oe.system_value = dxbc::SystemValue::POSITION;
    oe.component_type = dxbc::RegisterComponentType::FLOAT32;
    oe.reg = 0;
    oe.mask = 0xF;
    dxbc::SignatureElement oe2;
    oe2.semantic_name = "TEXCOORD";
    oe2.semantic_index = 0;
    oe2.component_type = dxbc::RegisterComponentType::FLOAT32;
    oe2.reg = 1;
    oe2.mask = 0x3;
    dxbc::ReflectionInfo rdef;
    const auto layout = analysis::BuildShaderLayout(vs, rdef);
    const auto sigs = analysis::BuildSignatureLayout(vs, {}, {oe, oe2}, {}, Mode::READABLE, nullptr);
    const auto types = analysis::AnalyzeTypes(vs, layout, sigs, Mode::READABLE);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::READABLE;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(vs, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("struct VSOut {") != std::string::npos);
    CHECK(hlsl.find("float4 pos : SV_Position;") != std::string::npos);
    CHECK(hlsl.find("float2 texcoord : TEXCOORD0;") != std::string::npos);
    CHECK(hlsl.find("o_pos") == std::string::npos);
    CHECK(hlsl.find("1.0 - abs(r1.x)") != std::string::npos);
    CHECK(hlsl.find("abs(r1.x) + abs(r1.y)") != std::string::npos);
    // Single-output VS uses direct return with no wrapper struct + grouped temp decls
    const auto sigs_single = analysis::BuildSignatureLayout(vs, {}, {oe}, {}, Mode::READABLE, nullptr);
    const auto types_single = analysis::AnalyzeTypes(vs, layout, sigs_single, Mode::READABLE);
    std::string hlsl_single;
    CHECK(emit::EmitHlsl(vs, layout, sigs_single, types_single, ifce, dbg, opts, hlsl_single, err));
    CHECK(hlsl_single.find("struct VSOut {") == std::string::npos);
    CHECK(hlsl_single.find("float4 main(") != std::string::npos);
    CHECK(hlsl_single.find(") : SV_Position {") != std::string::npos);
    CHECK(hlsl_single.find("float4 r0, r1 = 0;") != std::string::npos);
  }

  // 2. Folded StructuredBuffer dword index + negative loop-with-continue test
  {
    dxbc::DecodedShader cs;
    cs.stage = dxbc::ShaderStage::COMPUTE;
    cs.major = 5;
    cs.minor = 0;
    cs.temp_count = 3;
    cs.thread_group_size[0] = cs.thread_group_size[1] = cs.thread_group_size[2] = 1;
    dxbc::Phase ph;
    ph.temp_count = 3;
    dxbc::Declaration dt;
    dt.opcode = dxbc::Opcode::DCL_RESOURCE_STRUCTURED;
    dt.resource_dim = dxbc::ResourceDim::STRUCTURED_BUFFER;
    dt.stride = 32;
    dt.num_operands = 1;
    dt.operands[0].type = dxbc::OperandType::RESOURCE;
    dt.operands[0].index_dims = 1;
    dt.operands[0].indices[0].imm = 0;
    ph.decls.push_back(dt);
    // ld_structured r0.xy, 0, 16, t0  -> d[4u], d[5u]
    dxbc::Instruction ld;
    ld.opcode = dxbc::Opcode::LD_STRUCTURED;
    ld.num_operands = 4;
    ld.operands[0] = make_temp(0, 3);
    ld.operands[1] = make_imm(0u);
    ld.operands[2] = make_imm(16u);
    ld.operands[3] = dt.operands[0];
    ld.operands[3].num_components = 4;
    ld.operands[3].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    ld.operands[3].swizzle[0] = 0;
    ld.operands[3].swizzle[1] = 1;
    ph.insts.push_back(ld);
    // Loop with conditional continue MUST remain while (NOT for)!
    dxbc::Instruction lp;
    lp.opcode = dxbc::Opcode::LOOP;
    ph.insts.push_back(lp);
    dxbc::Instruction ige;
    ige.opcode = dxbc::Opcode::I_GE;
    ige.num_operands = 3;
    ige.operands[0] = make_temp(1, 2);
    ige.operands[1] = make_temp_src(1, 0, 0, 0, 0);
    ige.operands[2] = make_imm(10u);
    ph.insts.push_back(ige);
    dxbc::Instruction bc;
    bc.opcode = dxbc::Opcode::BREAK_C;
    bc.test_non_zero = true;
    bc.num_operands = 1;
    bc.operands[0] = make_temp_src(1, 1, 1, 1, 1);
    ph.insts.push_back(bc);
    dxbc::Instruction ifi;
    ifi.opcode = dxbc::Opcode::IF;
    ifi.test_non_zero = true;
    ifi.num_operands = 1;
    ifi.operands[0] = make_temp_src(0, 0, 0, 0, 0);
    ph.insts.push_back(ifi);
    dxbc::Instruction cont;
    cont.opcode = dxbc::Opcode::CONTINUE;
    ph.insts.push_back(cont);
    dxbc::Instruction eif;
    eif.opcode = dxbc::Opcode::END_IF;
    ph.insts.push_back(eif);
    dxbc::Instruction inc;
    inc.opcode = dxbc::Opcode::I_ADD;
    inc.num_operands = 3;
    inc.operands[0] = make_temp(1, 1);
    inc.operands[1] = make_temp_src(1, 0, 0, 0, 0);
    inc.operands[2] = make_imm(1u);
    ph.insts.push_back(inc);
    dxbc::Instruction elp;
    elp.opcode = dxbc::Opcode::END_LOOP;
    ph.insts.push_back(elp);
    cs.phases.push_back(ph);
    dxbc::ReflectionInfo rdef;
    const auto layout = analysis::BuildShaderLayout(cs, rdef);
    analysis::SignatureLayout sigs;
    const auto types = analysis::AnalyzeTypes(cs, layout, sigs, Mode::READABLE);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::READABLE;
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
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::MASK;
    op.write_mask = mask;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_temp_swiz = [](uint32_t reg, uint8_t s0, uint8_t s1, uint8_t s2, uint8_t s3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.swizzle[0] = s0;
    op.swizzle[1] = s1;
    op.swizzle[2] = s2;
    op.swizzle[3] = s3;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_imm = [](uint32_t v) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = v;
    return op;
  };

  dxbc::DecodedShader ps;
  ps.stage = dxbc::ShaderStage::PIXEL;
  ps.major = 5;
  ps.minor = 0;
  ps.temp_count = 3;
  dxbc::Phase ph;
  ph.temp_count = 3;

  // mov r0.w, 1.0
  dxbc::Instruction m1;
  m1.opcode = dxbc::Opcode::MOV;
  m1.num_operands = 2;
  m1.operands[0] = make_temp_dst(0, 8);
  m1.operands[1] = make_imm(0x3F800000u);
  ph.insts.push_back(m1);

  // dp4 r2.x, r1.xyzw, r0.xyzw  (reads r0.y/z/w as well as r0.x!)
  dxbc::Instruction dp;
  dp.opcode = dxbc::Opcode::DP4;
  dp.num_operands = 3;
  dp.operands[0] = make_temp_dst(2, 1);
  dp.operands[1] = make_temp_swiz(1, 0, 1, 2, 3);
  dp.operands[2] = make_temp_swiz(0, 0, 1, 2, 3);
  ph.insts.push_back(dp);

  // mov r0.w, 2.0  (clobbers .w lane read by dp4 -> MUST block fusion!)
  dxbc::Instruction m2;
  m2.opcode = dxbc::Opcode::MOV;
  m2.num_operands = 2;
  m2.operands[0] = make_temp_dst(0, 8);
  m2.operands[1] = make_imm(0x40000000u);
  ph.insts.push_back(m2);

  // add o0.x, r2.x, r0.w
  dxbc::Instruction add;
  add.opcode = dxbc::Opcode::ADD;
  add.num_operands = 3;
  add.operands[0].type = dxbc::OperandType::OUTPUT;
  add.operands[0].num_components = 4;
  add.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
  add.operands[0].write_mask = 1;
  add.operands[0].index_dims = 1;
  add.operands[0].indices[0].imm = 0;
  add.operands[1] = make_temp_swiz(2, 0, 0, 0, 0);
  add.operands[2] = make_temp_swiz(0, 3, 3, 3, 3);
  ph.insts.push_back(add);

  ps.phases.push_back(ph);
  dxbc::SignatureElement oe;
  oe.semantic_name = "SV_Target";
  oe.semantic_index = 0;
  oe.system_value = dxbc::SystemValue::TARGET;
  oe.component_type = dxbc::RegisterComponentType::FLOAT32;
  oe.reg = 0;
  oe.mask = 0xF;
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(ps, rdef);
  const auto sigs = analysis::BuildSignatureLayout(ps, {}, {oe}, {}, Mode::READABLE, nullptr);
  const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::READABLE);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::READABLE;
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
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::MASK;
    op.write_mask = mask;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_temp_src = [](uint32_t reg, uint8_t lane) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
    op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };

  // 1. Dynamically-indexed named cbuffer array (g_vColorGraph[32] at c0,
  //    CB2[32], unused g_vRandomGraph[32] + c64 scalars preserved).
  {
    dxbc::DecodedShader ps;
    ps.stage = dxbc::ShaderStage::PIXEL;
    ps.major = 5;
    ps.minor = 0;
    ps.temp_count = 2;
    dxbc::Phase ph;
    ph.temp_count = 2;

    dxbc::Declaration dcb;
    dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
    dcb.cb_vec4_size = 32;
    dcb.num_operands = 1;
    dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
    dcb.operands[0].index_dims = 2;
    dcb.operands[0].indices[0].imm = 2;
    dcb.operands[0].indices[1].imm = 32;
    ph.decls.push_back(dcb);

    // relative operand r0.x
    dxbc::Operand rel = make_temp_src(0, 0);
    ps.relative_operands.push_back(rel);

    // mov r0.x, v0.x
    dxbc::Instruction m0;
    m0.opcode = dxbc::Opcode::MOV;
    m0.num_operands = 2;
    m0.operands[0] = make_temp_dst(0, 1);
    m0.operands[1].type = dxbc::OperandType::INPUT;
    m0.operands[1].num_components = 4;
    m0.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
    m0.operands[1].swizzle[0] = 0;
    m0.operands[1].index_dims = 1;
    m0.operands[1].indices[0].imm = 0;
    ph.insts.push_back(m0);

    // mov o0.w, cb2[r0.x + 0].w
    dxbc::Instruction m1;
    m1.opcode = dxbc::Opcode::MOV;
    m1.num_operands = 2;
    m1.operands[0].type = dxbc::OperandType::OUTPUT;
    m1.operands[0].num_components = 4;
    m1.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
    m1.operands[0].write_mask = 8;
    m1.operands[0].index_dims = 1;
    m1.operands[0].indices[0].imm = 0;
    m1.operands[1].type = dxbc::OperandType::CONSTANT_BUFFER;
    m1.operands[1].num_components = 4;
    m1.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
    m1.operands[1].swizzle[0] = 3;
    m1.operands[1].index_dims = 2;
    m1.operands[1].indices[0].rep = dxbc::IndexRep::IMM32;
    m1.operands[1].indices[0].imm = 2;
    m1.operands[1].indices[1].rep = dxbc::IndexRep::IMM32_PLUS_RELATIVE;
    m1.operands[1].indices[1].imm = 0;
    m1.operands[1].indices[1].rel_operand_idx = 0;
    ph.insts.push_back(m1);
    ps.phases.push_back(ph);

    dxbc::ReflectionInfo rdef;
    rdef.valid = true;
    dxbc::ReflectionCBuffer cb;
    cb.name = "particle";
    cb.size_in_bytes = 1040;
    dxbc::ReflectionVar v0;
    v0.name = "g_vColorGraph";
    v0.start_offset = 0;
    v0.size = 512;
    v0.type.var_class = dxbc::ShaderVarClass::VECTOR;
    v0.type.var_type = dxbc::ShaderVarType::FLOAT;
    v0.type.rows = 1;
    v0.type.cols = 4;
    v0.type.elements = 32;
    dxbc::ReflectionVar v1;
    v1.name = "g_vRandomGraph";
    v1.start_offset = 512;
    v1.size = 512;
    v1.type = v0.type;
    dxbc::ReflectionVar v2;
    v2.name = "g_fDisplaceFactor";
    v2.start_offset = 1024;
    v2.size = 4;
    v2.type.var_class = dxbc::ShaderVarClass::SCALAR;
    v2.type.var_type = dxbc::ShaderVarType::FLOAT;
    v2.type.rows = 1;
    v2.type.cols = 1;
    cb.vars = {v0, v1, v2};
    rdef.cbuffers.push_back(cb);
    dxbc::ReflectionResource rr;
    rr.name = "particle";
    rr.type = dxbc::ShaderInputType::C_BUFFER;
    rr.bind_point = 2;
    rr.cbuffer_index = 0;
    rdef.resources.push_back(rr);

    dxbc::SignatureElement ie;
    ie.semantic_name = "TEXCOORD";
    ie.semantic_index = 0;
    ie.component_type = dxbc::RegisterComponentType::UINT32;
    ie.reg = 0;
    ie.mask = 0x1;
    dxbc::SignatureElement oe;
    oe.semantic_name = "SV_Target";
    oe.semantic_index = 0;
    oe.system_value = dxbc::SystemValue::TARGET;
    oe.component_type = dxbc::RegisterComponentType::FLOAT32;
    oe.reg = 0;
    oe.mask = 0xF;

    const auto layout = analysis::BuildShaderLayout(ps, rdef);
    const auto* c2 = layout.FindCBuffer(2);
    CHECK(c2 != nullptr && c2->can_use_named_members);
    const auto sigs = analysis::BuildSignatureLayout(ps, {ie}, {oe}, {}, Mode::READABLE, &layout);
    const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::READABLE);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::READABLE;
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
    ps.phases[0].decls[0].cb_vec4_size = 65;
    ps.phases[0].decls[0].operands[0].indices[1].imm = 65;
    const auto fb_layout = analysis::BuildShaderLayout(ps, rdef);
    const auto* fbc = fb_layout.FindCBuffer(2);
    CHECK(fbc != nullptr && !fbc->can_use_named_members);
    const auto fb_sigs = analysis::BuildSignatureLayout(ps, {ie}, {oe}, {}, Mode::READABLE, &fb_layout);
    const auto fb_types = analysis::AnalyzeTypes(ps, fb_layout, fb_sigs, Mode::READABLE);
    std::string fb_hlsl;
    CHECK(emit::EmitHlsl(ps, fb_layout, fb_sigs, fb_types, ifce, dbg, opts, fb_hlsl, err));
    CHECK(fb_hlsl.find("cbuffer particle_cb : register(b2) {\n  // RDEF layout:\n") != std::string::npos);
    CHECK(fb_hlsl.find("  //   c64: g_fDisplaceFactor\n  float4 particle[65];\n};") != std::string::npos);
  }

  // 3. Hoisted struct emitted right above its first using cbuffer + Google switch indent
  {
    dxbc::DecodedShader ps;
    ps.stage = dxbc::ShaderStage::PIXEL;
    ps.major = 5;
    ps.minor = 0;
    ps.temp_count = 2;
    dxbc::Phase ph;
    ph.temp_count = 2;

    for (uint32_t b : {0u, 1u}) {
      dxbc::Declaration dcb;
      dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
      dcb.cb_vec4_size = 1;
      dcb.num_operands = 1;
      dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
      dcb.operands[0].index_dims = 2;
      dcb.operands[0].indices[0].imm = b;
      dcb.operands[0].indices[1].imm = 1;
      ph.decls.push_back(dcb);
    }

    auto make_cb0 = [](uint32_t b) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::CONSTANT_BUFFER;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
      op.swizzle[0] = 0;
      op.index_dims = 2;
      op.indices[0].imm = b;
      op.indices[1].imm = 0;
      return op;
    };

    dxbc::Instruction sw;
    sw.opcode = dxbc::Opcode::SWITCH;
    sw.num_operands = 1;
    sw.operands[0] = make_cb0(1);
    ph.insts.push_back(sw);
    dxbc::Instruction cs0;
    cs0.opcode = dxbc::Opcode::CASE;
    cs0.num_operands = 1;
    cs0.operands[0].type = dxbc::OperandType::IMMEDIATE32;
    cs0.operands[0].imm32[0] = 0;
    ph.insts.push_back(cs0);
    dxbc::Instruction mv;
    mv.opcode = dxbc::Opcode::MOV;
    mv.num_operands = 2;
    mv.operands[0] = make_temp_dst(0, 1);
    mv.operands[1] = make_cb0(0);
    ph.insts.push_back(mv);
    dxbc::Instruction brk;
    brk.opcode = dxbc::Opcode::BREAK;
    ph.insts.push_back(brk);
    dxbc::Instruction esw;
    esw.opcode = dxbc::Opcode::END_SWITCH;
    ph.insts.push_back(esw);
    ps.phases.push_back(ph);

    dxbc::ReflectionInfo rdef;
    rdef.valid = true;
    dxbc::ReflectionCBuffer cb0;
    cb0.name = "PlainCB";
    cb0.size_in_bytes = 16;
    dxbc::ReflectionVar pv;
    pv.name = "g_plain";
    pv.start_offset = 0;
    pv.size = 4;
    pv.type.var_class = dxbc::ShaderVarClass::SCALAR;
    pv.type.var_type = dxbc::ShaderVarType::FLOAT;
    pv.type.rows = 1;
    pv.type.cols = 1;
    cb0.vars = {pv};
    dxbc::ReflectionCBuffer cb1;
    cb1.name = "StructCB";
    cb1.size_in_bytes = 16;
    dxbc::ReflectionVar sv;
    sv.name = "g_s";
    sv.start_offset = 0;
    sv.size = 16;
    sv.type.var_class = dxbc::ShaderVarClass::STRUCT;
    sv.type.type_name = "MyBlk";
    dxbc::ReflectionVarType mf;
    mf.name = "mode";
    mf.offset = 0;
    mf.var_class = dxbc::ShaderVarClass::SCALAR;
    mf.var_type = dxbc::ShaderVarType::UINT;
    mf.rows = 1;
    mf.cols = 1;
    sv.type.members = {mf};
    cb1.vars = {sv};
    rdef.cbuffers = {cb0, cb1};
    dxbc::ReflectionResource rr0;
    rr0.name = "PlainCB";
    rr0.type = dxbc::ShaderInputType::C_BUFFER;
    rr0.bind_point = 0;
    rr0.cbuffer_index = 0;
    dxbc::ReflectionResource rr1;
    rr1.name = "StructCB";
    rr1.type = dxbc::ShaderInputType::C_BUFFER;
    rr1.bind_point = 1;
    rr1.cbuffer_index = 1;
    rdef.resources = {rr0, rr1};

    const auto layout = analysis::BuildShaderLayout(ps, rdef);
    const auto sigs = analysis::BuildSignatureLayout(ps, {}, {}, {}, Mode::READABLE, &layout);
    const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::READABLE);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::READABLE;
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
    ps.stage = dxbc::ShaderStage::PIXEL;
    ps.major = 5;
    ps.minor = 0;
    ps.temp_count = 4;
    ps.icb.push_back({0x3F800000u, 0u, 0u, 0u});
    dxbc::Phase ph;
    ph.temp_count = 4;

    dxbc::Declaration dcb;
    dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
    dcb.cb_vec4_size = 8;
    dcb.num_operands = 1;
    dcb.operands[0].type = dxbc::OperandType::CONSTANT_BUFFER;
    dcb.operands[0].index_dims = 2;
    dcb.operands[0].indices[0].imm = 0;
    dcb.operands[0].indices[1].imm = 8;
    ph.decls.push_back(dcb);

    auto make_cb = [](uint32_t row, uint8_t lane) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::CONSTANT_BUFFER;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
      op.index_dims = 2;
      op.indices[0].imm = 0;
      op.indices[1].imm = row;
      return op;
    };
    auto make_imm = [](uint32_t bits) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::IMMEDIATE32;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
      return op;
    };

    // r0_u.x = v0.x; r0.y = (float)r0_u.x; r0.z = 1.0 / r0.y -> 1.0 / (float)r0_u.x
    dxbc::Operand in0;
    in0.type = dxbc::OperandType::INPUT;
    in0.num_components = 4;
    in0.sel_mode = dxbc::OperandSelectionMode::SELECT1;
    in0.swizzle[0] = 0;
    in0.index_dims = 1;
    in0.indices[0].imm = 0;
    dxbc::Instruction m_in;
    m_in.opcode = dxbc::Opcode::UTO_F;
    m_in.num_operands = 2;
    m_in.operands[0] = make_temp_dst(0, 2);
    m_in.operands[1] = in0;
    ph.insts.push_back(m_in);
    dxbc::Instruction div1;
    div1.opcode = dxbc::Opcode::DIV;
    div1.num_operands = 3;
    div1.operands[0] = make_temp_dst(0, 4);
    div1.operands[1] = make_imm(0x3F800000u);
    div1.operands[2] = make_temp_src(0, 1);
    ph.insts.push_back(div1);

    // r1.x = mLights[1].pos.x + mLights[1].color.x; r1.y = r1.x + 1.0  (keeps parens around +)
    dxbc::Instruction a1;
    a1.opcode = dxbc::Opcode::ADD;
    a1.num_operands = 3;
    a1.operands[0] = make_temp_dst(1, 1);
    a1.operands[1] = make_cb(2, 0);
    a1.operands[2] = make_cb(3, 0);
    ph.insts.push_back(a1);
    dxbc::Instruction a2;
    a2.opcode = dxbc::Opcode::ADD;
    a2.num_operands = 3;
    a2.operands[0] = make_temp_dst(1, 2);
    a2.operands[1] = make_temp_src(1, 0);
    a2.operands[2] = make_imm(0x3F800000u);
    ph.insts.push_back(a2);

    // r1.z = mLights[0].pos.x - mLights[0].color.x; r1.w = r1.z >= 0.0
    dxbc::Instruction s1;
    s1.opcode = dxbc::Opcode::ADD;
    s1.num_operands = 3;
    s1.operands[0] = make_temp_dst(1, 4);
    s1.operands[1] = make_cb(0, 0);
    s1.operands[2] = make_cb(1, 0);
    s1.operands[2].modifier = dxbc::OperandModifier::NEG;
    ph.insts.push_back(s1);
    dxbc::Instruction ge1;
    ge1.opcode = dxbc::Opcode::GE;
    ge1.num_operands = 3;
    ge1.operands[0] = make_temp_dst(1, 8);
    ge1.operands[1] = make_temp_src(1, 2);
    ge1.operands[2] = make_imm(0u);
    ph.insts.push_back(ge1);

    // r2.x = dot(r3, icb[0].xyzw)
    dxbc::Operand icb_op;
    icb_op.type = dxbc::OperandType::IMMEDIATE_CONSTANT_BUFFER;
    icb_op.num_components = 4;
    icb_op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    icb_op.swizzle[0] = 0;
    icb_op.swizzle[1] = 1;
    icb_op.swizzle[2] = 2;
    icb_op.swizzle[3] = 3;
    icb_op.index_dims = 1;
    icb_op.indices[0].imm = 0;
    dxbc::Operand r3v;
    r3v.type = dxbc::OperandType::TEMP;
    r3v.num_components = 4;
    r3v.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    r3v.swizzle[0] = 0;
    r3v.swizzle[1] = 1;
    r3v.swizzle[2] = 2;
    r3v.swizzle[3] = 3;
    r3v.index_dims = 1;
    r3v.indices[0].imm = 3;
    dxbc::Instruction dp;
    dp.opcode = dxbc::Opcode::DP4;
    dp.num_operands = 3;
    dp.operands[0] = make_temp_dst(2, 1);
    dp.operands[1] = r3v;
    dp.operands[2] = icb_op;
    ph.insts.push_back(dp);

    // o0.x = r1.w ? 1.0 : (-1.0)
    dxbc::Instruction mc;
    mc.opcode = dxbc::Opcode::MOV_C;
    mc.num_operands = 4;
    mc.operands[0].type = dxbc::OperandType::OUTPUT;
    mc.operands[0].num_components = 4;
    mc.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
    mc.operands[0].write_mask = 1;
    mc.operands[0].index_dims = 1;
    mc.operands[0].indices[0].imm = 0;
    mc.operands[1] = make_temp_src(1, 3);
    mc.operands[2] = make_imm(0x3F800000u);
    mc.operands[3] = make_imm(0xBF800000u);
    ph.insts.push_back(mc);

    // o0.y = r1.y; o0.z = r0.z; o0.w = r2.x
    auto emit_out = [&](uint8_t mask, uint32_t reg, uint8_t lane) {
      dxbc::Instruction mv;
      mv.opcode = dxbc::Opcode::MOV;
      mv.num_operands = 2;
      mv.operands[0] = mc.operands[0];
      mv.operands[0].write_mask = mask;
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
    cb.size_in_bytes = 128;
    dxbc::ReflectionVar lv;
    lv.name = "mLights";
    lv.start_offset = 0;
    lv.size = 128;
    lv.type.var_class = dxbc::ShaderVarClass::STRUCT;
    lv.type.type_name = "Light";
    lv.type.elements = 4;
    dxbc::ReflectionVarType lp;
    lp.name = "pos";
    lp.offset = 0;
    lp.var_class = dxbc::ShaderVarClass::VECTOR;
    lp.var_type = dxbc::ShaderVarType::FLOAT;
    lp.rows = 1;
    lp.cols = 4;
    dxbc::ReflectionVarType lc;
    lc.name = "color";
    lc.offset = 16;
    lc.var_class = dxbc::ShaderVarClass::VECTOR;
    lc.var_type = dxbc::ShaderVarType::FLOAT;
    lc.rows = 1;
    lc.cols = 4;
    lv.type.members = {lp, lc};
    cb.vars = {lv};
    rdef.cbuffers.push_back(cb);
    dxbc::ReflectionResource rr;
    rr.name = "LightsCB";
    rr.type = dxbc::ShaderInputType::C_BUFFER;
    rr.bind_point = 0;
    rr.cbuffer_index = 0;
    rdef.resources.push_back(rr);

    dxbc::SignatureElement ie;
    ie.semantic_name = "TEXCOORD";
    ie.semantic_index = 0;
    ie.component_type = dxbc::RegisterComponentType::UINT32;
    ie.reg = 0;
    ie.mask = 0x1;
    dxbc::SignatureElement oe;
    oe.semantic_name = "SV_Target";
    oe.semantic_index = 0;
    oe.system_value = dxbc::SystemValue::TARGET;
    oe.component_type = dxbc::RegisterComponentType::FLOAT32;
    oe.reg = 0;
    oe.mask = 0xF;

    const auto layout = analysis::BuildShaderLayout(ps, rdef);
    const auto sigs = analysis::BuildSignatureLayout(ps, {ie}, {oe}, {}, Mode::READABLE, &layout);
    const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::READABLE);
    dxbc::IfceInfo ifce;
    dxbc::DebugInfo dbg;
    Options opts;
    opts.mode = Mode::READABLE;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("struct Light {\n  float4 pos;\n  float4 color;\n};\ncbuffer LightsCB : register(b0) {\n  Light mLights[4] : packoffset(c0);\n};") != std::string::npos);
    CHECK(hlsl.find("mLights[1].pos.x + mLights[1].color.x") != std::string::npos);
    CHECK(hlsl.find("1.0 / (float)v_texcoord") != std::string::npos);
    CHECK(hlsl.find("dot(r3, icb[0])") != std::string::npos);
    CHECK(hlsl.find("mLights[0].pos.x - mLights[0].color.x >= 0.0") != std::string::npos);
    CHECK(hlsl.find("? 1.0 : -1.0;") != std::string::npos);
    CHECK(hlsl.find("bool4 r1_b;\n\n  ") != std::string::npos);
  }

  // Selective zero-initialization: omit `= 0` when definitely initialized,
  // keep `= 0` when a lane is conditionally written or partially output.
  {
    auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t lane = 0) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::TEMP;
      op.num_components = 4;
      op.index_dims = 1;
      op.indices[0].imm = reg;
      if (is_src) {
        op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
        op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
      } else {
        op.sel_mode = dxbc::OperandSelectionMode::MASK;
        op.write_mask = mask;
      }
      return op;
    };
    auto make_imm = [](uint32_t v) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::IMMEDIATE32;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = v;
      return op;
    };
    auto run_ps = [&](std::vector<dxbc::Instruction> insts) {
      dxbc::DecodedShader ps;
      ps.stage = dxbc::ShaderStage::PIXEL;
      ps.major = 5;
      ps.minor = 0;
      ps.temp_count = 3;
      dxbc::Phase ph;
      ph.temp_count = 3;
      ph.insts = std::move(insts);
      ps.phases.push_back(ph);
      dxbc::SignatureElement ie;
      ie.semantic_name = "TEXCOORD";
      ie.component_type = dxbc::RegisterComponentType::FLOAT32;
      ie.reg = 0;
      ie.mask = 0xF;
      dxbc::SignatureElement oe;
      oe.semantic_name = "SV_Target";
      oe.system_value = dxbc::SystemValue::TARGET;
      oe.component_type = dxbc::RegisterComponentType::FLOAT32;
      oe.reg = 0;
      oe.mask = 0xF;
      dxbc::ReflectionInfo rdef;
      const auto layout = analysis::BuildShaderLayout(ps, rdef);
      const auto sigs = analysis::BuildSignatureLayout(ps, {ie}, {oe}, {}, Mode::READABLE, &layout);
      const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::READABLE);
      dxbc::IfceInfo ifce;
      dxbc::DebugInfo dbg;
      Options opts;
      opts.mode = Mode::READABLE;
      std::string hlsl, err;
      CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
      return hlsl;
    };

    // Case A: straight-line full write -> neither o0 nor r0 needs `= 0`.
    dxbc::Instruction add0;
    add0.opcode = dxbc::Opcode::ADD;
    add0.num_operands = 3;
    add0.operands[0] = make_temp(0, 0xFu);
    add0.operands[1] = make_imm(0x3F800000u);
    add0.operands[2] = make_imm(0x40000000u);
    dxbc::Instruction add1;
    add1.opcode = dxbc::Opcode::ADD;
    add1.num_operands = 3;
    add1.operands[0].type = dxbc::OperandType::OUTPUT;
    add1.operands[0].num_components = 4;
    add1.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
    add1.operands[0].write_mask = 0xFu;
    add1.operands[0].index_dims = 1;
    add1.operands[0].indices[0].imm = 0;
    add1.operands[1] = make_temp(0, 0, true, 0);
    add1.operands[2] = make_imm(0x3F800000u);
    const std::string h_full = run_ps({add0, add1});
    CHECK(h_full.find("float4 o0;\n") != std::string::npos);
    CHECK(h_full.find("float4 r0;\n") != std::string::npos);

    // Case B: conditional temp write & partial output write -> both keep `= 0`.
    dxbc::Instruction if_i;
    if_i.opcode = dxbc::Opcode::IF;
    if_i.test_non_zero = true;
    if_i.num_operands = 1;
    if_i.operands[0].type = dxbc::OperandType::INPUT;
    if_i.operands[0].num_components = 4;
    if_i.operands[0].sel_mode = dxbc::OperandSelectionMode::SELECT1;
    if_i.operands[0].index_dims = 1;
    if_i.operands[0].indices[0].imm = 0;
    dxbc::Instruction mv_cond;
    mv_cond.opcode = dxbc::Opcode::MOV;
    mv_cond.num_operands = 2;
    mv_cond.operands[0] = make_temp(1, 1);
    mv_cond.operands[1] = make_imm(0x3F800000u);
    dxbc::Instruction ei;
    ei.opcode = dxbc::Opcode::END_IF;
    dxbc::Instruction out_part;
    out_part.opcode = dxbc::Opcode::MOV;
    out_part.num_operands = 2;
    out_part.operands[0].type = dxbc::OperandType::OUTPUT;
    out_part.operands[0].num_components = 4;
    out_part.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
    out_part.operands[0].write_mask = 0x3u;  // .xy only
    out_part.operands[0].index_dims = 1;
    out_part.operands[0].indices[0].imm = 0;
    out_part.operands[1] = make_temp(1, 0, true, 0);
    const std::string h_part = run_ps({if_i, mv_cond, ei, out_part});
    CHECK(h_part.find("float4 o0 = 0;\n") != std::string::npos);
    CHECK(h_part.find("float4 r1 = 0;\n") != std::string::npos);
  }

  // Tier A + B readability regressions
  {
    CHECK(emit::FormatSint32(0x80000000u) == "asint(0x80000000u)");

    auto make_temp = [](uint32_t reg, uint8_t mask, bool is_src = false, uint8_t lane = 0) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::TEMP;
      op.num_components = 4;
      op.index_dims = 1;
      op.indices[0].imm = reg;
      if (is_src) {
        op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
        op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
      } else {
        op.sel_mode = dxbc::OperandSelectionMode::MASK;
        op.write_mask = mask;
      }
      return op;
    };
    auto make_imm = [](uint32_t v) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::IMMEDIATE32;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = v;
      return op;
    };
    auto make_cb = [](uint32_t slot, uint32_t row, uint8_t l0, uint8_t l1, uint8_t l2, uint8_t l3) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::CONSTANT_BUFFER;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      op.swizzle[0] = l0;
      op.swizzle[1] = l1;
      op.swizzle[2] = l2;
      op.swizzle[3] = l3;
      op.index_dims = 2;
      op.indices[0].imm = slot;
      op.indices[1].imm = row;
      return op;
    };
    auto make_temp_swiz = [](uint32_t reg, uint8_t l0, uint8_t l1, uint8_t l2, uint8_t l3) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::TEMP;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      op.swizzle[0] = l0;
      op.swizzle[1] = l1;
      op.swizzle[2] = l2;
      op.swizzle[3] = l3;
      op.index_dims = 1;
      op.indices[0].imm = reg;
      return op;
    };
    auto make_out_m = [](uint32_t reg, uint8_t mask) {
      dxbc::Operand op;
      op.type = dxbc::OperandType::OUTPUT;
      op.num_components = 4;
      op.sel_mode = dxbc::OperandSelectionMode::MASK;
      op.write_mask = mask;
      op.index_dims = 1;
      op.indices[0].imm = reg;
      return op;
    };
    auto run_ps = [&](std::vector<dxbc::Instruction> insts,
                      const std::vector<dxbc::Declaration>& extra_decls = {}) {
      dxbc::DecodedShader ps;
      ps.stage = dxbc::ShaderStage::PIXEL;
      ps.major = 5;
      ps.minor = 0;
      ps.temp_count = 4;
      dxbc::Phase ph;
      ph.temp_count = 4;
      dxbc::Declaration dcb;
      dcb.opcode = dxbc::Opcode::DCL_CONSTANT_BUFFER;
      dcb.cb_vec4_size = 4;
      dcb.num_operands = 1;
      dcb.operands[0] = make_cb(0, 4, 0, 1, 2, 3);
      ph.decls.push_back(dcb);
      for (const auto& d : extra_decls) ph.decls.push_back(d);
      dxbc::Declaration dout;
      dout.opcode = dxbc::Opcode::DCL_OUTPUT;
      dout.num_operands = 1;
      dout.operands[0] = make_out_m(0, 0xFu);
      ph.decls.push_back(dout);
      ph.insts = std::move(insts);
      ps.phases.push_back(std::move(ph));
      dxbc::ReflectionInfo rdef;
      const auto layout = analysis::BuildShaderLayout(ps, rdef);
      analysis::SignatureLayout sigs;
      analysis::SigField o0;
      o0.reg = 0;
      o0.mask = 0xFu;
      o0.first_lane = 0;
      o0.lane_count = 4;
      o0.type = analysis::ValueType::FLOAT32;
      o0.field_name = "o0";
      o0.semantic = "SV_Target0";
      sigs.outputs.push_back(o0);
      const auto types = analysis::AnalyzeTypes(ps, layout, sigs, Mode::READABLE);
      dxbc::IfceInfo ifce;
      dxbc::DebugInfo dbg;
      Options opts;
      opts.mode = Mode::READABLE;
      std::string hlsl, err;
      CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
      return hlsl;
    };

    // Commutative compound assignment: add r0.xyz, -cb0[0].xyz, r0.xyz -> r0.xyz -= cb0[0].xyz;
    {
      dxbc::Instruction mv0;
      mv0.opcode = dxbc::Opcode::MOV;
      mv0.num_operands = 2;
      mv0.operands[0] = make_temp(0, 0x7u);
      mv0.operands[1] = make_cb(0, 1, 0, 1, 2, 3);
      dxbc::Instruction use_mv0;
      use_mv0.opcode = dxbc::Opcode::MOV;
      use_mv0.num_operands = 2;
      use_mv0.operands[0] = make_out_m(0, 0x8u);
      use_mv0.operands[1] = make_temp(0, 0, true, 0);
      dxbc::Instruction add_neg;
      add_neg.opcode = dxbc::Opcode::ADD;
      add_neg.num_operands = 3;
      add_neg.operands[0] = make_temp(0, 0x7u);
      add_neg.operands[1] = make_cb(0, 0, 0, 1, 2, 3);
      add_neg.operands[1].modifier = dxbc::OperandModifier::NEG;
      add_neg.operands[2] = make_temp_swiz(0, 0, 1, 2, 3);
      dxbc::Instruction mul_c;
      mul_c.opcode = dxbc::Opcode::MUL;
      mul_c.num_operands = 3;
      mul_c.operands[0] = make_temp(0, 0x7u);
      mul_c.operands[1] = make_cb(0, 2, 0, 0, 0, 0);
      mul_c.operands[2] = make_temp_swiz(0, 0, 1, 2, 3);
      dxbc::Instruction out_i;
      out_i.opcode = dxbc::Opcode::MOV;
      out_i.num_operands = 2;
      out_i.operands[0] = make_out_m(0, 0x7u);
      out_i.operands[1] = make_temp_swiz(0, 0, 1, 2, 3);
      const auto h = run_ps({mv0, use_mv0, add_neg, mul_c, out_i});
      CHECK(h.find("r0.xyz -= cb0[0].xyz;") != std::string::npos);
      CHECK(h.find("r0.xyz *= cb0[2].x;") != std::string::npos);
    }

    // Integer imul low-only *= and udiv quotient-only /=
    {
      dxbc::Instruction ld;
      ld.opcode = dxbc::Opcode::U_SHR;
      ld.num_operands = 3;
      ld.operands[0] = make_temp(0, 1);
      ld.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      ld.operands[2] = make_imm(1u);
      dxbc::Instruction use_ld;
      use_ld.opcode = dxbc::Opcode::MOV;
      use_ld.num_operands = 2;
      use_ld.operands[0] = make_out_m(0, 2);
      use_ld.operands[1] = make_temp(0, 0, true, 0);
      dxbc::Operand null_op;
      null_op.type = dxbc::OperandType::Null;
      dxbc::Instruction im;
      im.opcode = dxbc::Opcode::I_MUL;
      im.num_operands = 4;
      im.operands[0] = null_op;
      im.operands[1] = make_temp(0, 1);
      im.operands[2] = make_imm(3u);
      im.operands[3] = make_temp(0, 0, true, 0);
      dxbc::Instruction ud;
      ud.opcode = dxbc::Opcode::U_DIV;
      ud.num_operands = 4;
      ud.operands[0] = make_temp(0, 1);
      ud.operands[1] = null_op;
      ud.operands[2] = make_temp(0, 0, true, 0);
      ud.operands[3] = make_imm(5u);
      dxbc::Instruction out_i;
      out_i.opcode = dxbc::Opcode::MOV;
      out_i.num_operands = 2;
      out_i.operands[0] = make_out_m(0, 1);
      out_i.operands[1] = make_temp(0, 0, true, 0);
      const auto h = run_ps({ld, use_ld, im, ud, out_i});
      CHECK(h.find("r0_u.x *= 3u;") != std::string::npos);
      CHECK(h.find("r0_u.x /= 5u;") != std::string::npos);
    }

    // Float !(a != b) -> a == b, float !(a < b) kept as !(...) for NaN safety,
    // Yoda flip, and float sign-test x >= -x -> x >= 0.0.
    {
      dxbc::Instruction ne;
      ne.opcode = dxbc::Opcode::NE;
      ne.num_operands = 3;
      ne.operands[0] = make_temp(0, 1);
      ne.operands[1] = make_imm(0u);
      ne.operands[2] = make_cb(0, 0, 0, 0, 0, 0);
      dxbc::Instruction if_ne;
      if_ne.opcode = dxbc::Opcode::IF;
      if_ne.test_non_zero = false;
      if_ne.num_operands = 1;
      if_ne.operands[0] = make_temp(0, 0, true, 0);
      dxbc::Instruction body1;
      body1.opcode = dxbc::Opcode::MOV;
      body1.num_operands = 2;
      body1.operands[0] = make_out_m(0, 1);
      body1.operands[1] = make_imm(0x3F800000u);
      dxbc::Instruction ei1;
      ei1.opcode = dxbc::Opcode::END_IF;

      dxbc::Instruction ge_neg;
      ge_neg.opcode = dxbc::Opcode::GE;
      ge_neg.num_operands = 3;
      ge_neg.operands[0] = make_temp(0, 2);
      ge_neg.operands[1] = make_cb(0, 0, 1, 1, 1, 1);
      ge_neg.operands[2] = make_cb(0, 0, 1, 1, 1, 1);
      ge_neg.operands[2].modifier = dxbc::OperandModifier::NEG;
      dxbc::Instruction if_ge;
      if_ge.opcode = dxbc::Opcode::IF;
      if_ge.test_non_zero = true;
      if_ge.num_operands = 1;
      if_ge.operands[0] = make_temp(0, 0, true, 1);
      dxbc::Instruction body2 = body1;
      body2.operands[0] = make_out_m(0, 2);
      dxbc::Instruction ei2 = ei1;

      // Empty if (...) {} must be omitted completely.
      dxbc::Instruction empty_lt;
      empty_lt.opcode = dxbc::Opcode::LT;
      empty_lt.num_operands = 3;
      empty_lt.operands[0] = make_temp(1, 1);
      empty_lt.operands[1] = make_cb(0, 0, 2, 2, 2, 2);
      empty_lt.operands[2] = make_imm(0u);
      dxbc::Instruction empty_if;
      empty_if.opcode = dxbc::Opcode::IF;
      empty_if.test_non_zero = true;
      empty_if.num_operands = 1;
      empty_if.operands[0] = make_temp(1, 0, true, 0);
      dxbc::Instruction noop_xor;
      noop_xor.opcode = dxbc::Opcode::XOR;
      noop_xor.num_operands = 3;
      noop_xor.operands[0] = make_temp(2, 1);
      noop_xor.operands[1] = make_temp(2, 0, true, 0);
      noop_xor.operands[2] = make_imm(0u);
      dxbc::Instruction empty_ei = ei1;

      // Constant-condition movc -> direct branch
      dxbc::Instruction mc;
      mc.opcode = dxbc::Opcode::MOV_C;
      mc.num_operands = 4;
      mc.operands[0] = make_out_m(0, 4);
      mc.operands[1] = make_imm(0xFFFFFFFFu);
      mc.operands[2] = make_cb(0, 1, 0, 0, 0, 0);
      mc.operands[3] = make_imm(0u);

      const auto h = run_ps({ne, if_ne, body1, ei1, ge_neg, if_ge, body2, ei2,
                             empty_lt, empty_if, noop_xor, empty_ei, mc});
      CHECK(h.find("if (cb0[0].x == 0.0)") != std::string::npos);
      CHECK(h.find("if (cb0[0].y >= 0.0)") != std::string::npos);
      CHECK(h.find("cb0[0].z < 0.0") == std::string::npos);
      CHECK(h.find("^ 0u") == std::string::npos);
      CHECK(h.find("true ?") == std::string::npos);
      CHECK(h.find("o0.z = cb0[1].x;") != std::string::npos);
    }

    // Fused * inside comparison without redundant parens & RES_INFO 2D omits _ri2
    {
      dxbc::Declaration tex;
      tex.opcode = dxbc::Opcode::DCL_RESOURCE;
      tex.resource_dim = dxbc::ResourceDim::TEXTURE2_D;
      tex.return_type[0] = tex.return_type[1] = tex.return_type[2] = tex.return_type[3] = dxbc::ReturnType::FLOAT;
      dxbc::Operand t0;
      t0.type = dxbc::OperandType::RESOURCE;
      t0.num_components = 4;
      t0.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      t0.swizzle[0] = 0;
      t0.swizzle[1] = 1;
      t0.swizzle[2] = 2;
      t0.swizzle[3] = 3;
      t0.index_dims = 1;
      t0.indices[0].imm = 0;
      tex.num_operands = 1;
      tex.operands[0] = t0;

      dxbc::Instruction ri;
      ri.opcode = dxbc::Opcode::RES_INFO;
      ri.res_info_return = dxbc::ResInfoReturnType::FLOAT;
      ri.num_operands = 3;
      ri.operands[0] = make_out_m(0, 0x3u);
      ri.operands[1] = make_imm(0u);
      ri.operands[2] = t0;

      dxbc::Instruction m;
      m.opcode = dxbc::Opcode::MUL;
      m.num_operands = 3;
      m.operands[0] = make_temp(0, 1);
      m.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      m.operands[2] = make_cb(0, 0, 1, 1, 1, 1);
      dxbc::Instruction ge;
      ge.opcode = dxbc::Opcode::GE;
      ge.num_operands = 3;
      ge.operands[0] = make_temp(0, 2);
      ge.operands[1] = make_imm(0x41200000u);  // 10.0
      ge.operands[2] = make_temp(0, 0, true, 0);
      dxbc::Instruction if_ge;
      if_ge.opcode = dxbc::Opcode::IF;
      if_ge.test_non_zero = true;
      if_ge.num_operands = 1;
      if_ge.operands[0] = make_temp(0, 0, true, 1);
      dxbc::Instruction b;
      b.opcode = dxbc::Opcode::MOV;
      b.num_operands = 2;
      b.operands[0] = make_out_m(0, 4);
      b.operands[1] = make_imm(0x3F800000u);
      dxbc::Instruction ei;
      ei.opcode = dxbc::Opcode::END_IF;

      const auto h = run_ps({ri, m, ge, if_ge, b, ei}, {tex});
      CHECK(h.find("_ri2") == std::string::npos);
      CHECK(h.find("r0_b.y = cb0[0].x * cb0[0].y <= 10.0;") != std::string::npos);
    }

    // min16float cast without triple parens
    {
      dxbc::Instruction mv1;
      mv1.opcode = dxbc::Opcode::MOV;
      mv1.num_operands = 2;
      mv1.operands[0] = make_temp(0, 0x3u);
      mv1.operands[0].min_precision = dxbc::MinPrecision::FLOAT16;
      mv1.operands[1] = make_cb(0, 0, 0, 1, 2, 3);
      dxbc::Instruction mad;
      mad.opcode = dxbc::Opcode::MAD;
      mad.num_operands = 4;
      mad.operands[0] = make_out_m(0, 0x3u);
      mad.operands[1] = make_temp_swiz(0, 0, 1, 0, 1);
      mad.operands[1].min_precision = dxbc::MinPrecision::FLOAT16;
      mad.operands[2] = make_imm(0x3F000000u);
      mad.operands[3] = make_cb(0, 1, 0, 1, 2, 3);
      const auto h = run_ps({mv1, mad});
      CHECK(h.find("((min16float") == std::string::npos);
    }

    // Early-return if/else keeps `= 0` on r1 (avoids FXC X4000) while
    // pre-initialized r0 still omits `= 0`.
    {
      dxbc::Instruction init_r0;
      init_r0.opcode = dxbc::Opcode::ADD;
      init_r0.num_operands = 3;
      init_r0.operands[0] = make_temp(0, 1);
      init_r0.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      init_r0.operands[2] = make_imm(0x3F800000u);
      dxbc::Instruction if_c;
      if_c.opcode = dxbc::Opcode::IF;
      if_c.test_non_zero = true;
      if_c.num_operands = 1;
      if_c.operands[0] = make_cb(0, 0, 1, 1, 1, 1);
      dxbc::Instruction set_r1;
      set_r1.opcode = dxbc::Opcode::ADD;
      set_r1.num_operands = 3;
      set_r1.operands[0] = make_temp(1, 1);
      set_r1.operands[1] = make_temp(0, 0, true, 0);
      set_r1.operands[2] = make_imm(0x3F800000u);
      dxbc::Instruction el_c;
      el_c.opcode = dxbc::Opcode::ELSE;
      dxbc::Instruction ret_c;
      ret_c.opcode = dxbc::Opcode::RET;
      dxbc::Instruction ei_c;
      ei_c.opcode = dxbc::Opcode::END_IF;
      dxbc::Instruction out_c;
      out_c.opcode = dxbc::Opcode::ADD;
      out_c.num_operands = 3;
      out_c.operands[0] = make_out_m(0, 1);
      out_c.operands[1] = make_temp(0, 0, true, 0);
      out_c.operands[2] = make_temp(1, 0, true, 0);
      const auto h = run_ps({init_r0, if_c, set_r1, el_c, ret_c, ei_c, out_c});
      CHECK(h.find("r0, r1 = 0;") != std::string::npos);
    }

    // Unsigned I_EQ/I_NE, unsigned I_ADD sub, I_MAD +=, abs(), idempotent
    // min/max, -0.0 vector ADD, * 1.0 / / 1.0, and non-imm for init.
    {
      // 1. I_EQ with uint temp + 1 -> r0_u.x == 1u; negative -1 stays signed.
      dxbc::Instruction u_src;
      u_src.opcode = dxbc::Opcode::FTO_U;
      u_src.num_operands = 2;
      u_src.operands[0] = make_temp(0, 1);
      u_src.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      dxbc::Instruction eq_pos;
      eq_pos.opcode = dxbc::Opcode::I_EQ;
      eq_pos.num_operands = 3;
      eq_pos.operands[0] = make_temp(1, 1);
      eq_pos.operands[1] = make_temp(0, 0, true, 0);
      eq_pos.operands[2] = make_imm(1u);
      dxbc::Instruction eq_neg;
      eq_neg.opcode = dxbc::Opcode::I_EQ;
      eq_neg.num_operands = 3;
      eq_neg.operands[0] = make_temp(1, 2);
      eq_neg.operands[1] = make_temp(0, 0, true, 0);
      eq_neg.operands[2] = make_imm(0xFFFFFFFFu);
      dxbc::Instruction mv_out;
      mv_out.opcode = dxbc::Opcode::MOV_C;
      mv_out.num_operands = 4;
      mv_out.operands[0] = make_out_m(0, 1);
      mv_out.operands[1] = make_temp(1, 0, true, 0);
      mv_out.operands[2] = make_imm(0x3F800000u);
      mv_out.operands[3] = make_imm(0u);
      dxbc::Instruction mv_out2 = mv_out;
      mv_out2.operands[0] = make_out_m(0, 2);
      mv_out2.operands[1] = make_temp(1, 0, true, 1);
      const auto h_cmp = run_ps({u_src, eq_pos, eq_neg, mv_out, mv_out2});
      CHECK(h_cmp.find("r0_u.x == 1u") != std::string::npos);
      CHECK(h_cmp.find("asint(r0_u.x) == -1") != std::string::npos);

      // 2. Unsigned I_ADD with NEG -> r0_u.x - r1_u.x (no asuint(asint(...))).
      dxbc::Instruction u_a = u_src;
      dxbc::Instruction u_b = u_src;
      u_b.operands[0] = make_temp(1, 1);
      u_b.operands[1] = make_cb(0, 0, 1, 1, 1, 1);
      dxbc::Instruction isub;
      isub.opcode = dxbc::Opcode::I_ADD;
      isub.num_operands = 3;
      isub.operands[0] = make_temp(2, 1);
      isub.operands[1] = make_temp(0, 0, true, 0);
      isub.operands[2] = make_temp(1, 0, true, 0);
      isub.operands[2].modifier = dxbc::OperandModifier::NEG;
      dxbc::Instruction iout;
      iout.opcode = dxbc::Opcode::UTO_F;
      iout.num_operands = 2;
      iout.operands[0] = make_out_m(0, 1);
      iout.operands[1] = make_temp(2, 0, true, 0);
      const auto h_sub = run_ps({u_a, u_b, isub, iout});
      CHECK(h_sub.find("asuint(asint(") == std::string::npos);
      CHECK(h_sub.find(" - ") != std::string::npos);

      // 3. I_MAD compound += (use non-fusable op so r0_u.x is live before imad).
      dxbc::Instruction u_a_div;
      u_a_div.opcode = dxbc::Opcode::U_DIV;
      u_a_div.num_operands = 4;
      u_a_div.operands[0] = make_temp(0, 1);
      u_a_div.operands[1].type = dxbc::OperandType::Null;
      u_a_div.operands[2] = make_cb(0, 0, 0, 0, 0, 0);
      u_a_div.operands[3] = make_imm(3u);
      dxbc::Instruction imad;
      imad.opcode = dxbc::Opcode::I_MAD;
      imad.num_operands = 4;
      imad.operands[0] = make_temp(0, 1);
      imad.operands[1] = make_temp(1, 0, true, 0);
      imad.operands[2] = make_imm(3u);
      imad.operands[3] = make_temp(0, 0, true, 0);
      dxbc::Instruction imad_out = iout;
      imad_out.operands[1] = make_temp(0, 0, true, 0);
      const auto h_imad = run_ps({u_a_div, u_b, imad, imad_out});
      CHECK(h_imad.find("r0_u.x += ") != std::string::npos);

      // 4. max(x, -x) -> abs(x), min(x, x) -> x, min(x, min(x, y)) -> min(x, y).
      dxbc::Instruction mx_abs;
      mx_abs.opcode = dxbc::Opcode::MAX;
      mx_abs.num_operands = 3;
      mx_abs.operands[0] = make_out_m(0, 1);
      mx_abs.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      mx_abs.operands[2] = make_cb(0, 0, 0, 0, 0, 0);
      mx_abs.operands[2].modifier = dxbc::OperandModifier::NEG;
      dxbc::Instruction mn_self;
      mn_self.opcode = dxbc::Opcode::MIN;
      mn_self.num_operands = 3;
      mn_self.operands[0] = make_out_m(0, 2);
      mn_self.operands[1] = make_cb(0, 0, 1, 1, 1, 1);
      mn_self.operands[2] = make_cb(0, 0, 1, 1, 1, 1);
      dxbc::Instruction mn_inner;
      mn_inner.opcode = dxbc::Opcode::MIN;
      mn_inner.num_operands = 3;
      mn_inner.operands[0] = make_temp(0, 1);
      mn_inner.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      mn_inner.operands[2] = make_cb(0, 0, 1, 1, 1, 1);
      dxbc::Instruction mn_outer;
      mn_outer.opcode = dxbc::Opcode::MIN;
      mn_outer.num_operands = 3;
      mn_outer.operands[0] = make_out_m(0, 4);
      mn_outer.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      mn_outer.operands[2] = make_temp(0, 0, true, 0);
      const auto h_mm = run_ps({mx_abs, mn_self, mn_inner, mn_outer});
      CHECK(h_mm.find("abs(cb0[0].x)") != std::string::npos);
      CHECK(h_mm.find("min(cb0[0].y, cb0[0].y)") == std::string::npos);
      CHECK(h_mm.find("min(cb0[0].x, min(") == std::string::npos);

      // 5. r0.xyz += float3(-0.0, -0.0, -1.0) -> r0.xyz -= float3(0.0, 0.0, 1.0).
      dxbc::Instruction mv_v;
      mv_v.opcode = dxbc::Opcode::MOV;
      mv_v.num_operands = 2;
      mv_v.operands[0] = make_temp(0, 7);
      mv_v.operands[1] = make_cb(0, 0, 0, 1, 2, 3);
      dxbc::Instruction add_nz;
      add_nz.opcode = dxbc::Opcode::ADD;
      add_nz.num_operands = 3;
      add_nz.operands[0] = make_temp(0, 7);
      add_nz.operands[1] = make_temp_swiz(0, 0, 1, 2, 3);
      add_nz.operands[2] = make_imm(0x80000000u);
      add_nz.operands[2].imm32[2] = 0xBF800000u;
      dxbc::Instruction out_v;
      out_v.opcode = dxbc::Opcode::MOV;
      out_v.num_operands = 2;
      out_v.operands[0] = make_out_m(0, 7);
      out_v.operands[1] = make_temp_swiz(0, 0, 1, 2, 3);
      const auto h_nz = run_ps({mv_v, add_nz, out_v});
      CHECK(h_nz.find("- float3(0.0, 0.0, 1.0)") != std::string::npos);
      CHECK(h_nz.find("-0.0") == std::string::npos);

      // 6. mul x, 1.0 / div x, 1.0 -> x; mul_sat x, 1.0 -> saturate(x).
      dxbc::Instruction m1;
      m1.opcode = dxbc::Opcode::MUL;
      m1.num_operands = 3;
      m1.operands[0] = make_out_m(0, 1);
      m1.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      m1.operands[2] = make_imm(0x3F800000u);
      dxbc::Instruction d1 = m1;
      d1.opcode = dxbc::Opcode::DIV;
      d1.operands[0] = make_out_m(0, 2);
      d1.operands[1] = make_cb(0, 0, 1, 1, 1, 1);
      dxbc::Instruction ms = m1;
      ms.saturate = true;
      ms.operands[0] = make_out_m(0, 4);
      ms.operands[1] = make_cb(0, 0, 2, 2, 2, 2);
      const auto h_id = run_ps({m1, d1, ms});
      CHECK(h_id.find("* 1.0") == std::string::npos);
      CHECK(h_id.find("/ 1.0") == std::string::npos);
      CHECK(h_id.find("saturate(cb0[0].z)") != std::string::npos);

      // 7. Non-immediate MOV init folded into `for (r0_u.x = cb0[0].x; ...)`.
      dxbc::Instruction init_ni;
      init_ni.opcode = dxbc::Opcode::MOV;
      init_ni.num_operands = 2;
      init_ni.operands[0] = make_temp(0, 1);
      init_ni.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      dxbc::Instruction lp;
      lp.opcode = dxbc::Opcode::LOOP;
      dxbc::Instruction bc_ge;
      bc_ge.opcode = dxbc::Opcode::U_GE;
      bc_ge.num_operands = 3;
      bc_ge.operands[0] = make_temp(1, 1);
      bc_ge.operands[1] = make_temp(0, 0, true, 0);
      bc_ge.operands[2] = make_imm(8u);
      dxbc::Instruction brk;
      brk.opcode = dxbc::Opcode::BREAK_C;
      brk.test_non_zero = true;
      brk.num_operands = 1;
      brk.operands[0] = make_temp(1, 0, true, 0);
      dxbc::Instruction acc;
      acc.opcode = dxbc::Opcode::ADD;
      acc.num_operands = 3;
      acc.operands[0] = make_temp(2, 1);
      acc.operands[1] = make_temp(2, 0, true, 0);
      acc.operands[2] = make_imm(0x3F800000u);
      dxbc::Instruction step;
      step.opcode = dxbc::Opcode::I_ADD;
      step.num_operands = 3;
      step.operands[0] = make_temp(0, 1);
      step.operands[1] = make_temp(0, 0, true, 0);
      step.operands[2] = make_imm(1u);
      dxbc::Instruction elp;
      elp.opcode = dxbc::Opcode::END_LOOP;
      dxbc::Instruction init_acc;
      init_acc.opcode = dxbc::Opcode::MOV;
      init_acc.num_operands = 2;
      init_acc.operands[0] = make_temp(2, 1);
      init_acc.operands[1] = make_imm(0u);
      dxbc::Instruction lout;
      lout.opcode = dxbc::Opcode::MOV;
      lout.num_operands = 2;
      lout.operands[0] = make_out_m(0, 1);
      lout.operands[1] = make_temp(2, 0, true, 0);
      const auto h_for = run_ps({init_acc, init_ni, lp, bc_ge, brk, acc, step, elp, lout});
      CHECK(h_for.find("for (r0_u.x = asuint(cb0[0].x);") != std::string::npos);

      // 8. SameSingleLaneProd with non-.x mask (.yzw) + swizzled scalar broadcast (.xwww).
      dxbc::Instruction dp3_w;
      dp3_w.opcode = dxbc::Opcode::DP3;
      dp3_w.num_operands = 3;
      dp3_w.operands[0] = make_temp(0, 8);  // r0.w
      dp3_w.operands[1] = make_cb(0, 0, 0, 1, 2, 3);
      dp3_w.operands[2] = make_cb(0, 0, 0, 1, 2, 3);
      dxbc::Instruction rsq_w;
      rsq_w.opcode = dxbc::Opcode::RSQ;
      rsq_w.num_operands = 2;
      rsq_w.operands[0] = make_temp(0, 8);  // r0.w
      rsq_w.operands[1] = make_temp(0, 0, true, 3);
      dxbc::Instruction mul_yzw;
      mul_yzw.opcode = dxbc::Opcode::MUL;
      mul_yzw.num_operands = 3;
      mul_yzw.operands[0] = make_out_m(0, 0xEu);  // .yzw
      mul_yzw.operands[1] = make_temp_swiz(0, 0, 3, 3, 3);
      mul_yzw.operands[2] = make_cb(0, 0, 0, 0, 1, 2);
      const auto h_norm = run_ps({dp3_w, rsq_w, mul_yzw});
      CHECK(h_norm.find("normalize(cb0[0].xyz)") != std::string::npos);
    }

    // Self-no-op and 0xffffffff before discard, SELECT_ZERO uint compare,
    // mad(x, 1.0, c), add x, -0.0, De Morgan inversion, and float-ALU LD_RAW.
    {
      // 1. Self-no-op `and r0.z, r0.z, 0xffffffff` before discard vanishes and
      // keeps the comparison in BOOL.
      dxbc::Instruction lt_d;
      lt_d.opcode = dxbc::Opcode::LT;
      lt_d.num_operands = 3;
      lt_d.operands[0] = make_temp(0, 4);
      lt_d.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      lt_d.operands[2] = make_imm(0u);
      dxbc::Instruction and_id;
      and_id.opcode = dxbc::Opcode::AND;
      and_id.num_operands = 3;
      and_id.operands[0] = make_temp(0, 4);
      and_id.operands[1] = make_temp(0, 0, true, 2);
      and_id.operands[2] = make_imm(0xFFFFFFFFu);
      dxbc::Instruction disc;
      disc.opcode = dxbc::Opcode::DISCARD;
      disc.test_non_zero = true;
      disc.num_operands = 1;
      disc.operands[0] = make_temp(0, 0, true, 2);
      dxbc::Instruction out_d;
      out_d.opcode = dxbc::Opcode::MOV;
      out_d.num_operands = 2;
      out_d.operands[0] = make_out_m(0, 1);
      out_d.operands[1] = make_imm(0x3F800000u);
      const auto h_disc = run_ps({lt_d, and_id, disc, out_d});
      CHECK(h_disc.find("0xffffffffu") == std::string::npos);
      CHECK(h_disc.find("if (cb0[0].x < 0.0) discard;") != std::string::npos);

      // 2. mad(r0.y, 1.0, 0.5) -> r0.y += 0.5; and add x, -0.0 omitted.
      dxbc::Instruction init_y;
      init_y.opcode = dxbc::Opcode::ADD;
      init_y.num_operands = 3;
      init_y.operands[0] = make_temp(0, 2);
      init_y.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      init_y.operands[2] = make_cb(0, 0, 1, 1, 1, 1);
      dxbc::Instruction mad1;
      mad1.opcode = dxbc::Opcode::MAD;
      mad1.num_operands = 4;
      mad1.operands[0] = make_temp(0, 2);
      mad1.operands[1] = make_temp(0, 0, true, 1);
      mad1.operands[2] = make_imm(0x3F800000u);
      mad1.operands[3] = make_imm(0x3F000000u);
      dxbc::Instruction add_neg0;
      add_neg0.opcode = dxbc::Opcode::ADD;
      add_neg0.num_operands = 3;
      add_neg0.operands[0] = make_out_m(0, 2);
      add_neg0.operands[1] = make_temp(0, 0, true, 1);
      add_neg0.operands[2] = make_imm(0x80000000u);
      const auto h_m1 = run_ps({init_y, mad1, add_neg0});
      CHECK(h_m1.find("mad(") == std::string::npos);
      CHECK(h_m1.find("r0.y += 0.5;") != std::string::npos);
      CHECK(h_m1.find("-0.0") == std::string::npos);

      // 3. SELECT_ZERO with unsigned I_EQ -> no asint(...).
      dxbc::Instruction u_load;
      u_load.opcode = dxbc::Opcode::FTO_U;
      u_load.num_operands = 2;
      u_load.operands[0] = make_temp(0, 1);
      u_load.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
      dxbc::Instruction ieq;
      ieq.opcode = dxbc::Opcode::I_EQ;
      ieq.num_operands = 3;
      ieq.operands[0] = make_temp(1, 1);
      ieq.operands[1] = make_temp(0, 0, true, 0);
      ieq.operands[2] = make_imm(2u);
      dxbc::Instruction sel1;
      sel1.opcode = dxbc::Opcode::AND;
      sel1.num_operands = 3;
      sel1.operands[0] = make_out_m(0, 1);
      sel1.operands[1] = make_temp(1, 0, true, 0);
      sel1.operands[2] = make_imm(0x3F800000u);
      const auto h_sz = run_ps({u_load, ieq, sel1});
      CHECK(h_sz.find("asint(") == std::string::npos);
      CHECK(h_sz.find("== 2u") != std::string::npos);

      // 4. De Morgan inversion on integer BOOL_AND inside BREAK_C.
      dxbc::Instruction lp;
      lp.opcode = dxbc::Opcode::LOOP;
      dxbc::Instruction c_a;
      c_a.opcode = dxbc::Opcode::U_LT;
      c_a.num_operands = 3;
      c_a.operands[0] = make_temp(0, 1);
      c_a.operands[1] = make_temp(2, 0, true, 0);
      c_a.operands[2] = make_imm(4u);
      dxbc::Instruction c_b;
      c_b.opcode = dxbc::Opcode::I_NE;
      c_b.num_operands = 3;
      c_b.operands[0] = make_temp(0, 2);
      c_b.operands[1] = make_temp(2, 0, true, 1);
      c_b.operands[2] = make_imm(9u);
      dxbc::Instruction b_and;
      b_and.opcode = dxbc::Opcode::AND;
      b_and.num_operands = 3;
      b_and.operands[0] = make_temp(0, 1);
      b_and.operands[1] = make_temp(0, 0, true, 0);
      b_and.operands[2] = make_temp(0, 0, true, 1);
      dxbc::Instruction brk_z;
      brk_z.opcode = dxbc::Opcode::BREAK_C;
      brk_z.test_non_zero = false;
      brk_z.num_operands = 1;
      brk_z.operands[0] = make_temp(0, 0, true, 0);
      dxbc::Instruction elp;
      elp.opcode = dxbc::Opcode::END_LOOP;
      dxbc::Instruction init_r2;
      init_r2.opcode = dxbc::Opcode::MOV;
      init_r2.num_operands = 2;
      init_r2.operands[0] = make_temp(2, 3);
      init_r2.operands[1] = make_imm(0u);
      dxbc::Instruction step_r2;
      step_r2.opcode = dxbc::Opcode::I_ADD;
      step_r2.num_operands = 3;
      step_r2.operands[0] = make_temp(2, 1);
      step_r2.operands[1] = make_temp(2, 0, true, 0);
      step_r2.operands[2] = make_imm(1u);
      dxbc::Instruction out_dm;
      out_dm.opcode = dxbc::Opcode::UTO_F;
      out_dm.num_operands = 2;
      out_dm.operands[0] = make_out_m(0, 1);
      out_dm.operands[1] = make_temp(2, 0, true, 0);
      const auto h_dm = run_ps({init_r2, lp, c_a, c_b, b_and, brk_z, step_r2, elp, out_dm});
      CHECK(h_dm.find("!(") == std::string::npos);

      // 5. LD_RAW feeding pure float ALU uses asfloat(...) instead of asfloatbits(...).
      dxbc::Declaration raw_srv;
      raw_srv.opcode = dxbc::Opcode::DCL_RESOURCE_RAW;
      raw_srv.num_operands = 1;
      raw_srv.operands[0].type = dxbc::OperandType::RESOURCE;
      raw_srv.operands[0].index_dims = 1;
      raw_srv.operands[0].indices[0].imm = 0;
      dxbc::Instruction ldr;
      ldr.opcode = dxbc::Opcode::LD_RAW;
      ldr.num_operands = 3;
      ldr.operands[0] = make_temp(0, 1);
      ldr.operands[1] = make_imm(0u);
      ldr.operands[2].type = dxbc::OperandType::RESOURCE;
      ldr.operands[2].num_components = 4;
      ldr.operands[2].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
      ldr.operands[2].index_dims = 1;
      ldr.operands[2].indices[0].imm = 0;
      dxbc::Instruction fmul;
      fmul.opcode = dxbc::Opcode::MUL;
      fmul.num_operands = 3;
      fmul.operands[0] = make_out_m(0, 1);
      fmul.operands[1] = make_temp(0, 0, true, 0);
      fmul.operands[2] = make_imm(0x40000000u);
      const auto h_ldr = run_ps({ldr, fmul}, {raw_srv});
      CHECK(h_ldr.find("asfloatbits(") == std::string::npos);
      CHECK(h_ldr.find("asfloat(") != std::string::npos);

      // 6. Special PS outputs drop leading 'o' in READABLE mode and keep it in EXACT mode.
      {
        auto emit_special_ps = [&](const std::vector<dxbc::SignatureElement>& osgn,
                                   const std::vector<dxbc::Instruction>& insts,
                                   Mode m) {
          dxbc::DecodedShader ps;
          ps.stage = dxbc::ShaderStage::PIXEL;
          ps.major = 5;
          ps.minor = 0;
          dxbc::Phase ph;
          ph.insts = insts;
          ps.phases.push_back(ph);
          dxbc::ReflectionInfo rdef;
          const auto layout = analysis::BuildShaderLayout(ps, rdef);
          const auto sigs = analysis::BuildSignatureLayout(ps, {}, osgn, {}, m, &layout);
          const auto types = analysis::AnalyzeTypes(ps, layout, sigs, m);
          dxbc::IfceInfo ifce;
          dxbc::DebugInfo dbg;
          Options opts;
          opts.mode = m;
          std::string hlsl, err;
          CHECK(emit::EmitHlsl(ps, layout, sigs, types, ifce, dbg, opts, hlsl, err));
          return hlsl;
        };
        dxbc::SignatureElement rt;
        rt.semantic_name = "SV_Target";
        rt.semantic_index = 0;
        rt.system_value = dxbc::SystemValue::TARGET;
        rt.component_type = dxbc::RegisterComponentType::FLOAT32;
        rt.reg = 0;
        rt.mask = 0xF;
        dxbc::SignatureElement dep;
        dep.semantic_name = "SV_Depth";
        dep.system_value = dxbc::SystemValue::DEPTH;
        dep.component_type = dxbc::RegisterComponentType::FLOAT32;
        dep.reg = 0xFFFFFFFFu;
        dep.mask = 1;
        dxbc::SignatureElement cov;
        cov.semantic_name = "SV_Coverage";
        cov.system_value = dxbc::SystemValue::COVERAGE;
        cov.component_type = dxbc::RegisterComponentType::UINT32;
        cov.reg = 0xFFFFFFFFu;
        cov.mask = 1;

        dxbc::Instruction m_rt;
        m_rt.opcode = dxbc::Opcode::MOV;
        m_rt.num_operands = 2;
        m_rt.operands[0] = make_out_m(0, 0xFu);
        m_rt.operands[1] = make_imm(0x3F800000u);
        dxbc::Instruction m_dep;
        m_dep.opcode = dxbc::Opcode::MOV;
        m_dep.num_operands = 2;
        m_dep.operands[0].type = dxbc::OperandType::OUTPUT_DEPTH;
        m_dep.operands[0].num_components = 1;
        m_dep.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
        m_dep.operands[1] = make_imm(0x3F000000u);
        dxbc::Instruction m_cov;
        m_cov.opcode = dxbc::Opcode::MOV;
        m_cov.num_operands = 2;
        m_cov.operands[0].type = dxbc::OperandType::OUTPUT_COVERAGE_MASK;
        m_cov.operands[0].num_components = 1;
        m_cov.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
        m_cov.operands[1] = make_imm(1u);

        dxbc::Instruction ret;
        ret.opcode = dxbc::Opcode::RET;

        const auto h_mrt_r = emit_special_ps({rt, dep, cov}, {m_rt, m_dep, m_cov, ret}, Mode::READABLE);
        CHECK(h_mrt_r.find("float depth : SV_Depth;") != std::string::npos);
        CHECK(h_mrt_r.find("uint coverage : SV_Coverage;") != std::string::npos);
        CHECK(h_mrt_r.find("o.depth = ") != std::string::npos);
        CHECK(h_mrt_r.find("o.coverage = ") != std::string::npos);
        CHECK(h_mrt_r.find("oDepth") == std::string::npos);
        CHECK(h_mrt_r.find("oMask") == std::string::npos);

        const auto h_mrt_e = emit_special_ps({rt, dep, cov}, {m_rt, m_dep, m_cov, ret}, Mode::EXACT);
        CHECK(h_mrt_e.find("float oDepth : SV_Depth;") != std::string::npos);
        CHECK(h_mrt_e.find("uint oMask : SV_Coverage;") != std::string::npos);
        CHECK(h_mrt_e.find("o.oDepth = ") != std::string::npos);
        CHECK(h_mrt_e.find("o.oMask = ") != std::string::npos);

        const auto h_dep_only = emit_special_ps({dep}, {m_dep, ret}, Mode::READABLE);
        CHECK(h_dep_only.find("float main() : SV_Depth {") != std::string::npos);
        CHECK(h_dep_only.find("depth = ") != std::string::npos);
        CHECK(h_dep_only.find("return depth;") != std::string::npos);
      }

      // 7. RES_INFO on typed UAV emits u0.GetDimensions(...) without mip arg.
      {
        dxbc::DecodedShader cs;
        cs.stage = dxbc::ShaderStage::COMPUTE;
        cs.major = 5;
        cs.minor = 0;
        cs.temp_count = 1;
        cs.thread_group_size[0] = cs.thread_group_size[1] = cs.thread_group_size[2] = 1;
        dxbc::Phase ph;
        ph.temp_count = 1;
        dxbc::Declaration du;
        du.opcode = dxbc::Opcode::DCL_UAV_TYPED;
        du.resource_dim = dxbc::ResourceDim::TEXTURE2_D;
        du.num_operands = 1;
        du.operands[0].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
        du.operands[0].index_dims = 1;
        du.operands[0].indices[0].imm = 0;
        ph.decls.push_back(du);

        dxbc::Instruction ri;
        ri.opcode = dxbc::Opcode::RES_INFO;
        ri.res_info_return = dxbc::ResInfoReturnType::UINT;
        ri.num_operands = 3;
        ri.operands[0] = make_temp(0, 3);
        ri.operands[1] = make_imm(0u);
        ri.operands[2].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
        ri.operands[2].num_components = 4;
        ri.operands[2].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
        ri.operands[2].swizzle[0] = 0;
        ri.operands[2].swizzle[1] = 1;
        ri.operands[2].swizzle[2] = 2;
        ri.operands[2].swizzle[3] = 3;
        ri.operands[2].index_dims = 1;
        ri.operands[2].indices[0].imm = 0;
        ph.insts.push_back(ri);

        dxbc::Instruction st;
        st.opcode = dxbc::Opcode::STORE_UAV_TYPED;
        st.num_operands = 3;
        st.operands[0] = du.operands[0];
        st.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
        st.operands[0].write_mask = 0xFu;
        st.operands[1] = make_imm(0u);
        st.operands[2] = make_temp_swiz(0, 0, 1, 0, 1);
        ph.insts.push_back(st);

        cs.phases.push_back(ph);
        dxbc::ReflectionInfo rdef;
        const auto layout = analysis::BuildShaderLayout(cs, rdef);
        analysis::SignatureLayout sigs;
        dxbc::IfceInfo ifce;
        dxbc::DebugInfo dbg;
        for (Mode m : {Mode::READABLE, Mode::EXACT}) {
          const auto types = analysis::AnalyzeTypes(cs, layout, sigs, m);
          Options opts;
          opts.mode = m;
          std::string hlsl, err;
          CHECK(emit::EmitHlsl(cs, layout, sigs, types, ifce, dbg, opts, hlsl, err));
          CHECK(hlsl.find("u0.GetDimensions(_ri0, _ri1);") != std::string::npos);
          CHECK(hlsl.find("t0.GetDimensions") == std::string::npos);
          CHECK(hlsl.find("GetDimensions(0u") == std::string::npos);
        }
      }

      // 8. Op::DEBUG_BREAK emits /* debugbreak */ in both modes.
      {
        dxbc::DecodedShader ds;
        ds.stage = dxbc::ShaderStage::COMPUTE;
        ds.major = 5;
        ds.minor = 0;
        ds.thread_group_size[0] = ds.thread_group_size[1] = ds.thread_group_size[2] = 1;
        dxbc::Phase ph;
        dxbc::Instruction db;
        db.opcode = dxbc::Opcode::DEBUG_BREAK;
        ph.insts.push_back(db);
        dxbc::Instruction ret;
        ret.opcode = dxbc::Opcode::RET;
        ph.insts.push_back(ret);
        ds.phases.push_back(ph);
        dxbc::ReflectionInfo rdef;
        const auto layout = analysis::BuildShaderLayout(ds, rdef);
        analysis::SignatureLayout sigs;
        dxbc::IfceInfo ifce;
        dxbc::DebugInfo dbg;
        for (Mode m : {Mode::READABLE, Mode::EXACT}) {
          const auto types = analysis::AnalyzeTypes(ds, layout, sigs, m);
          Options opts;
          opts.mode = m;
          std::string hlsl, err;
          CHECK(emit::EmitHlsl(ds, layout, sigs, types, ifce, dbg, opts, hlsl, err));
          CHECK(hlsl.find("/* debugbreak */") != std::string::npos);
        }
      }

      // 9. GS raw arrays read vicp[0][0] as a vector and avoid asuint(asfloat(...)) on uint4 oRaw writes.
      {
        dxbc::DecodedShader gs;
        gs.stage = dxbc::ShaderStage::GEOMETRY;
        gs.major = 5;
        gs.minor = 0;
        dxbc::Phase ph;
        dxbc::Declaration dip;
        dip.opcode = dxbc::Opcode::DCL_GS_INPUT_PRIMITIVE;
        dip.gs_input_prim = dxbc::GsPrimitive::POINT;
        ph.decls.push_back(dip);
        dxbc::Declaration dmax;
        dmax.opcode = dxbc::Opcode::DCL_MAX_OUTPUT_VERTEX_COUNT;
        dmax.gs_max_vertex_count = 2;
        ph.decls.push_back(dmax);
        dxbc::Declaration din;
        din.opcode = dxbc::Opcode::DCL_INPUT_SIV;
        din.num_operands = 1;
        din.operands[0].type = dxbc::OperandType::INPUT;
        din.operands[0].index_dims = 2;
        din.operands[0].indices[0].imm = 1;
        din.operands[0].indices[1].imm = 0;
        din.operands[0].write_mask = 0xFu;
        ph.decls.push_back(din);
        dxbc::Declaration dstr;
        dstr.opcode = dxbc::Opcode::DCL_STREAM;
        dstr.num_operands = 1;
        dstr.operands[0].type = dxbc::OperandType::STREAM;
        dstr.operands[0].index_dims = 1;
        dstr.operands[0].indices[0].imm = 0;
        ph.decls.push_back(dstr);
        dxbc::Declaration dtopo;
        dtopo.opcode = dxbc::Opcode::DCL_GS_OUTPUT_PRIMITIVE_TOPOLOGY;
        dtopo.gs_output_topo = dxbc::GsPrimitiveTopology::POINT_LIST;
        ph.decls.push_back(dtopo);
        dxbc::Declaration dout0;
        dout0.opcode = dxbc::Opcode::DCL_OUTPUT_SIV;
        dout0.num_operands = 1;
        dout0.operands[0].type = dxbc::OperandType::OUTPUT;
        dout0.operands[0].index_dims = 1;
        dout0.operands[0].indices[0].imm = 0;
        dout0.operands[0].write_mask = 0xFu;
        ph.decls.push_back(dout0);
        dxbc::Declaration dout1;
        dout1.opcode = dxbc::Opcode::DCL_OUTPUT;
        dout1.num_operands = 1;
        dout1.operands[0].type = dxbc::OperandType::OUTPUT;
        dout1.operands[0].index_dims = 1;
        dout1.operands[0].indices[0].imm = 1;
        dout1.operands[0].write_mask = 0x1u;
        ph.decls.push_back(dout1);

        // mov o0.xyzw, v[0][0].xyzw
        dxbc::Instruction mv0;
        mv0.opcode = dxbc::Opcode::MOV;
        mv0.num_operands = 2;
        mv0.operands[0].type = dxbc::OperandType::OUTPUT;
        mv0.operands[0].num_components = 4;
        mv0.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
        mv0.operands[0].write_mask = 0xFu;
        mv0.operands[0].index_dims = 1;
        mv0.operands[0].indices[0].imm = 0;
        mv0.operands[1].type = dxbc::OperandType::INPUT;
        mv0.operands[1].num_components = 4;
        mv0.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
        mv0.operands[1].swizzle[0] = 0;
        mv0.operands[1].swizzle[1] = 1;
        mv0.operands[1].swizzle[2] = 2;
        mv0.operands[1].swizzle[3] = 3;
        mv0.operands[1].index_dims = 2;
        mv0.operands[1].indices[0].imm = 0;
        mv0.operands[1].indices[1].imm = 0;
        ph.insts.push_back(mv0);

        // xor o1.x, l(19u), v[0][0].x
        dxbc::Instruction xr;
        xr.opcode = dxbc::Opcode::XOR;
        xr.num_operands = 3;
        xr.operands[0].type = dxbc::OperandType::OUTPUT;
        xr.operands[0].num_components = 4;
        xr.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
        xr.operands[0].write_mask = 0x1u;
        xr.operands[0].index_dims = 1;
        xr.operands[0].indices[0].imm = 1;
        xr.operands[1] = make_imm(19u);
        xr.operands[2].type = dxbc::OperandType::INPUT;
        xr.operands[2].num_components = 4;
        xr.operands[2].sel_mode = dxbc::OperandSelectionMode::SELECT1;
        xr.operands[2].swizzle[0] = 0;
        xr.operands[2].index_dims = 2;
        xr.operands[2].indices[0].imm = 0;
        xr.operands[2].indices[1].imm = 0;
        ph.insts.push_back(xr);

        dxbc::Instruction em;
        em.opcode = dxbc::Opcode::EMIT_STREAM;
        em.num_operands = 1;
        em.operands[0].type = dxbc::OperandType::STREAM;
        em.operands[0].index_dims = 1;
        em.operands[0].indices[0].imm = 0;
        ph.insts.push_back(em);
        gs.phases.push_back(ph);

        dxbc::SignatureElement ipos;
        ipos.semantic_name = "SV_Position";
        ipos.system_value = dxbc::SystemValue::POSITION;
        ipos.component_type = dxbc::RegisterComponentType::FLOAT32;
        ipos.reg = 0;
        ipos.mask = 0xFu;
        dxbc::SignatureElement opos = ipos;
        dxbc::SignatureElement oidx;
        oidx.semantic_name = "TEXCOORD";
        oidx.semantic_index = 0;
        oidx.component_type = dxbc::RegisterComponentType::UINT32;
        oidx.reg = 1;
        oidx.mask = 0x1u;
        dxbc::ReflectionInfo rdef;
        const auto layout = analysis::BuildShaderLayout(gs, rdef);
        const auto sigs = analysis::BuildSignatureLayout(gs, {ipos}, {opos, oidx}, {}, Mode::READABLE, &layout);
        const auto types = analysis::AnalyzeTypes(gs, layout, sigs, Mode::READABLE);
        dxbc::IfceInfo ifce;
        dxbc::DebugInfo dbg;
        Options opts;
        opts.mode = Mode::READABLE;
        std::string hlsl, err;
        CHECK(emit::EmitHlsl(gs, layout, sigs, types, ifce, dbg, opts, hlsl, err));
        CHECK(hlsl.find("oRaw[0] = asuint(vicp[0][0]);") != std::string::npos);
        CHECK(hlsl.find("asuint(asfloat(") == std::string::npos);
      }

      // 10. Regression tests for audit fixes: dmovc lane, ubfe/ibfe >=32,
      // multi-lane hi-only umul, mismatched sincos masks, interface sysvals.
      {
        // 10a. double2 D_MOV_C reads cond.x for _dr0 and cond.y for _dr1.
        dxbc::Instruction dmc;
        dmc.opcode = dxbc::Opcode::D_MOV_C;
        dmc.num_operands = 4;
        dmc.operands[0] = make_temp(0, 0xFu);
        dmc.operands[1] = make_cb(0, 0, 0, 1, 0, 0);
        dmc.operands[2] = make_temp_swiz(2, 0, 1, 2, 3);
        dmc.operands[3] = make_temp_swiz(3, 0, 1, 2, 3);
        dxbc::Instruction dout;
        dout.opcode = dxbc::Opcode::MOV;
        dout.num_operands = 2;
        dout.operands[0] = make_out_m(0, 0xFu);
        dout.operands[1] = make_temp_swiz(0, 0, 1, 2, 3);
        const auto h_dmc = run_ps({dmc, dout});
        CHECK(h_dmc.find("double _dr0 = ((asuint(cb0[0].x) != 0u)") != std::string::npos);
        CHECK(h_dmc.find("double _dr1 = ((asuint(cb0[0].y) != 0u)") != std::string::npos);

        // 10b. Constant U_BFE / I_BFE inline; dynamic U_BFE / I_BFE emit helpers guarding wm + om >= 32u.
        dxbc::Instruction ub;
        ub.opcode = dxbc::Opcode::U_BFE;
        ub.num_operands = 4;
        ub.operands[0] = make_temp(0, 1);
        ub.operands[1] = make_imm(16u);
        ub.operands[2] = make_imm(20u);
        ub.operands[3] = make_cb(0, 0, 0, 0, 0, 0);
        dxbc::Instruction ib = ub;
        ib.opcode = dxbc::Opcode::I_BFE;
        ib.operands[0] = make_temp(0, 2);
        dxbc::Instruction uout;
        uout.opcode = dxbc::Opcode::MOV;
        uout.num_operands = 2;
        uout.operands[0] = make_out_m(0, 3);
        uout.operands[1] = make_temp_swiz(0, 0, 1, 0, 0);
        const auto h_bfe_const = run_ps({ub, ib, uout});
        CHECK(h_bfe_const.find("dxbc_ubfe") == std::string::npos);
        CHECK(h_bfe_const.find("dxbc_ibfe") == std::string::npos);
        CHECK(h_bfe_const.find(">> 20u") != std::string::npos);

        dxbc::Instruction ubd = ub;
        ubd.operands[1] = make_cb(0, 0, 1, 1, 1, 1);
        ubd.operands[2] = make_cb(0, 0, 2, 2, 2, 2);
        dxbc::Instruction ibd = ubd;
        ibd.opcode = dxbc::Opcode::I_BFE;
        ibd.operands[0] = make_temp(0, 2);
        const auto h_bfe = run_ps({ubd, ibd, uout});
        const size_t p_u = h_bfe.find("uint dxbc_ubfe(");
        const size_t p_i = h_bfe.find("int dxbc_ibfe(");
        CHECK(p_u != std::string::npos && h_bfe.find("if (wm + om >= 32u) return src >> om;", p_u) != std::string::npos);
        CHECK(p_i != std::string::npos && h_bfe.find("if (wm + om >= 32u) return src >> om;", p_i) != std::string::npos);

        // 10b2. Constant BFI / U_BFE / I_BFE inline forms (om==0, middle bits, wm==0, wm+om>=32).
        auto make_bfi = [&](uint8_t dst_mask, uint32_t w, uint32_t o) {
          dxbc::Instruction bi;
          bi.opcode = dxbc::Opcode::BFI;
          bi.num_operands = 5;
          bi.operands[0] = make_temp(0, dst_mask);
          bi.operands[1] = make_imm(w);
          bi.operands[2] = make_imm(o);
          bi.operands[3] = make_cb(0, 0, 0, 0, 0, 0);
          bi.operands[4] = make_cb(0, 0, 1, 1, 1, 1);
          return bi;
        };
        auto make_out4 = make_out_m(0, 0xFu);
        dxbc::Instruction out4_mov;
        out4_mov.opcode = dxbc::Opcode::MOV;
        out4_mov.num_operands = 2;
        out4_mov.operands[0] = make_out4;
        out4_mov.operands[1] = make_temp_swiz(0, 0, 1, 2, 3);
        const auto h_bfi_c = run_ps({make_bfi(1, 8u, 0u), make_bfi(2, 8u, 8u), make_bfi(4, 8u, 24u), make_bfi(8, 0u, 4u), out4_mov});
        CHECK(h_bfi_c.find("dxbc_bfi") == std::string::npos);
        CHECK(h_bfi_c.find("& 0xffu") != std::string::npos);
        CHECK(h_bfi_c.find("<< 8u") != std::string::npos);
        CHECK(h_bfi_c.find("<< 24u") != std::string::npos);

        dxbc::Instruction ub0 = ub;
        ub0.operands[0] = make_temp(0, 1);
        ub0.operands[1] = make_imm(8u);
        ub0.operands[2] = make_imm(0u);
        dxbc::Instruction ubm = ub;
        ubm.operands[0] = make_temp(0, 2);
        ubm.operands[1] = make_imm(8u);
        ubm.operands[2] = make_imm(4u);
        dxbc::Instruction ubz = ub;
        ubz.operands[0] = make_temp(0, 4);
        ubz.operands[1] = make_imm(0u);
        ubz.operands[2] = make_imm(4u);
        dxbc::Instruction ibm = ib;
        ibm.operands[0] = make_temp(0, 8);
        ibm.operands[1] = make_imm(8u);
        ibm.operands[2] = make_imm(4u);
        const auto h_bfe_m = run_ps({ub0, ubm, ubz, ibm, out4_mov});
        CHECK(h_bfe_m.find("dxbc_ubfe") == std::string::npos);
        CHECK(h_bfe_m.find("dxbc_ibfe") == std::string::npos);
        CHECK(h_bfe_m.find("& 0xffu") != std::string::npos);
        CHECK(h_bfe_m.find(">> 4u) & 0xffu") != std::string::npos);
        CHECK(h_bfe_m.find("<< 20u) >> 24u") != std::string::npos);

        // 10b3. FIRST_BIT_HIGH collapse (3-op unsigned & 4-op signed) and standalone atomic inline.
        {
          dxbc::Instruction fbh;
          fbh.opcode = dxbc::Opcode::FIRST_BIT_HI;
          fbh.num_operands = 2;
          fbh.operands[0] = make_temp(1, 1);
          fbh.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          dxbc::Instruction iadd;
          iadd.opcode = dxbc::Opcode::I_ADD;
          iadd.num_operands = 3;
          iadd.operands[0] = make_temp(1, 2);
          iadd.operands[1] = make_temp_swiz(1, 0, 0, 0, 0);
          iadd.operands[1].modifier = dxbc::OperandModifier::NEG;
          iadd.operands[2] = make_imm(31u);
          dxbc::Instruction mc;
          mc.opcode = dxbc::Opcode::MOV_C;
          mc.num_operands = 4;
          mc.operands[0] = make_out_m(0, 1);
          mc.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          mc.operands[2] = make_temp_swiz(1, 1, 1, 1, 1);
          mc.operands[3] = make_imm(0xFFFFFFFFu);
          const auto h_fbh3 = run_ps({fbh, iadd, mc});
          CHECK(h_fbh3.find("dxbc_firstbit_hi") == std::string::npos);
          CHECK(h_fbh3.find("firstbithigh(") != std::string::npos);
        }
        {
          dxbc::Instruction fbsh;
          fbsh.opcode = dxbc::Opcode::FIRST_BIT_S_HI;
          fbsh.num_operands = 2;
          fbsh.operands[0] = make_temp(1, 1);
          fbsh.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          dxbc::Instruction ieq_inst;
          ieq_inst.opcode = dxbc::Opcode::I_EQ;
          ieq_inst.num_operands = 3;
          ieq_inst.operands[0] = make_temp(1, 2);
          ieq_inst.operands[1] = make_temp_swiz(1, 0, 0, 0, 0);
          ieq_inst.operands[2] = make_imm(0xFFFFFFFFu);
          dxbc::Instruction iadd;
          iadd.opcode = dxbc::Opcode::I_ADD;
          iadd.num_operands = 3;
          iadd.operands[0] = make_temp(1, 4);
          iadd.operands[1] = make_temp_swiz(1, 0, 0, 0, 0);
          iadd.operands[1].modifier = dxbc::OperandModifier::NEG;
          iadd.operands[2] = make_imm(31u);
          dxbc::Instruction mc;
          mc.opcode = dxbc::Opcode::MOV_C;
          mc.num_operands = 4;
          mc.operands[0] = make_out_m(0, 1);
          mc.operands[1] = make_temp_swiz(1, 1, 1, 1, 1);
          mc.operands[2] = make_imm(0xFFFFFFFFu);
          mc.operands[3] = make_temp_swiz(1, 2, 2, 2, 2);
          const auto h_fbh4 = run_ps({fbsh, ieq_inst, iadd, mc});
          CHECK(h_fbh4.find("dxbc_firstbit_shi") == std::string::npos);
          CHECK(h_fbh4.find("firstbithigh(") != std::string::npos);
        }
        {
          dxbc::Instruction fbh;
          fbh.opcode = dxbc::Opcode::FIRST_BIT_HI;
          fbh.num_operands = 2;
          fbh.operands[0] = make_temp(0, 1);
          fbh.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          dxbc::Instruction fbsh = fbh;
          fbsh.opcode = dxbc::Opcode::FIRST_BIT_S_HI;
          fbsh.operands[0] = make_temp(0, 2);
          const auto h_fb_raw = run_ps({fbh, fbsh, uout});
          CHECK(h_fb_raw.find("dxbc_firstbit_hi") == std::string::npos);
          CHECK(h_fb_raw.find("dxbc_firstbit_shi") == std::string::npos);
          CHECK(h_fb_raw.find("== 0u ? -1 : 31 - firstbithigh(") != std::string::npos);
          CHECK(h_fb_raw.find("== 0 || ") != std::string::npos);
        }

        // 10c. Multi-lane hi-only U_MUL unpacks per lane.
        dxbc::Instruction um;
        um.opcode = dxbc::Opcode::U_MUL;
        um.num_operands = 4;
        um.operands[0] = make_temp(0, 3);
        um.operands[1].type = dxbc::OperandType::Null;
        um.operands[2] = make_cb(0, 0, 0, 1, 0, 1);
        um.operands[3] = make_cb(0, 0, 2, 3, 2, 3);
        const auto h_um = run_ps({um, uout});
        CHECK(h_um.find("uint2(dxbc_umul_hi(_ma.x, _mb.x), dxbc_umul_hi(_ma.y, _mb.y))") != std::string::npos);

        // 10d. SIN_COS with mismatched dest masks reads each dest's own source lanes.
        dxbc::Instruction sc;
        sc.opcode = dxbc::Opcode::SIN_COS;
        sc.num_operands = 3;
        sc.operands[0] = make_temp(0, 1);  // .x
        sc.operands[1] = make_temp(0, 2);  // .y
        sc.operands[2] = make_cb(0, 0, 0, 1, 2, 3);
        const auto h_sc = run_ps({sc, uout});
        CHECK(h_sc.find("_sc_s = sin(") != std::string::npos);
        CHECK(h_sc.find(".x)") != std::string::npos);
        CHECK(h_sc.find("_sc_c = cos(") != std::string::npos);
        CHECK(h_sc.find(".y)") != std::string::npos);

        // 10e. EmitInterfaceShader forwards SV_Coverage / SV_PrimitiveID params & copies.
        dxbc::DecodedShader ifs;
        ifs.stage = dxbc::ShaderStage::PIXEL;
        ifs.major = 5;
        ifs.minor = 0;
        ifs.temp_count = 1;
        dxbc::Phase iph;
        iph.temp_count = 1;
        dxbc::Declaration di;
        di.opcode = dxbc::Opcode::DCL_INTERFACE;
        di.interface_id = 0;
        di.interface_table_length = 1;
        di.interface_array_length = 1;
        di.table_entries = {0};
        iph.decls.push_back(di);
        dxbc::Declaration dfb;
        dfb.opcode = dxbc::Opcode::DCL_FUNCTION_BODY;
        dfb.func_body_id = 0;
        iph.decls.push_back(dfb);
        dxbc::Declaration dft;
        dft.opcode = dxbc::Opcode::DCL_FUNCTION_TABLE;
        dft.func_table_id = 0;
        dft.table_entries = {0};
        iph.decls.push_back(dft);
        dxbc::Declaration dcov;
        dcov.opcode = dxbc::Opcode::DCL_INPUT_PS_SGV;
        dcov.num_operands = 1;
        dcov.operands[0].type = dxbc::OperandType::INPUT_COVERAGE_MASK;
        dcov.operands[0].index_dims = 1;
        iph.decls.push_back(dcov);
        dxbc::Instruction icall;
        icall.opcode = dxbc::Opcode::INTERFACE_CALL;
        icall.num_operands = 1;
        icall.operands[0].type = dxbc::OperandType::INTERFACE;
        icall.operands[0].index_dims = 2;
        icall.operands[0].indices[0].imm = 0;
        icall.operands[0].indices[1].imm = 0;
        iph.insts.push_back(icall);
        dxbc::Instruction iret;
        iret.opcode = dxbc::Opcode::RET;
        iph.insts.push_back(iret);
        dxbc::Instruction ilbl;
        ilbl.opcode = dxbc::Opcode::LABEL;
        ilbl.num_operands = 1;
        ilbl.operands[0].type = dxbc::OperandType::FUNCTION_BODY;
        ilbl.operands[0].index_dims = 1;
        ilbl.operands[0].indices[0].imm = 0;
        iph.insts.push_back(ilbl);
        dxbc::Instruction imov;
        imov.opcode = dxbc::Opcode::MOV;
        imov.num_operands = 2;
        imov.operands[0] = make_out_m(0, 1);
        imov.operands[1].type = dxbc::OperandType::INPUT_COVERAGE_MASK;
        imov.operands[1].num_components = 1;
        imov.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
        iph.insts.push_back(imov);
        iph.insts.push_back(iret);
        ifs.phases.push_back(iph);
        dxbc::SignatureElement o0;
        o0.semantic_name = "SV_Target";
        o0.system_value = dxbc::SystemValue::TARGET;
        o0.component_type = dxbc::RegisterComponentType::UINT32;
        o0.reg = 0;
        o0.mask = 0xFu;
        dxbc::ReflectionInfo i_rdef;
        const auto i_layout = analysis::BuildShaderLayout(ifs, i_rdef);
        const auto i_sigs = analysis::BuildSignatureLayout(ifs, {}, {o0}, {}, Mode::READABLE, &i_layout);
        const auto i_types = analysis::AnalyzeTypes(ifs, i_layout, i_sigs, Mode::READABLE);
        dxbc::IfceInfo i_ifce;
        dxbc::DebugInfo i_dbg;
        Options i_opts;
        i_opts.mode = Mode::READABLE;
        std::string i_hlsl, i_err;
        CHECK(emit::EmitHlsl(ifs, i_layout, i_sigs, i_types, i_ifce, i_dbg, i_opts, i_hlsl, i_err));
        CHECK(i_hlsl.find("uint _in_vCoverage: SV_Coverage") != std::string::npos);
        CHECK(i_hlsl.find("vCoverage = _in_vCoverage;") != std::string::npos);
        CHECK(i_hlsl.find("void fp0_m0();") != std::string::npos);
        CHECK(i_hlsl.find("fp0.fp0_m0();") != std::string::npos);

        // Preserve real IFCE class names when present (and support shared classes across interfaces).
        dxbc::IfceInfo named_ifce;
        named_ifce.valid = true;
        dxbc::ClassTypeInfo ct;
        ct.name = "MyShaderClass";
        ct.id = 0;
        ct.cb_stride = 2;
        named_ifce.class_types.push_back(ct);
        named_ifce.table_id_to_type_id[0] = 0;
        std::string i_named_hlsl, i_named_err;
        CHECK(emit::EmitHlsl(ifs, i_layout, i_sigs, i_types, named_ifce, i_dbg, i_opts, i_named_hlsl, i_named_err));
        CHECK(i_named_hlsl.find("class MyShaderClass : IFp0 {") != std::string::npos);
        CHECK(i_named_hlsl.find("float4 _this_cb[2];") != std::string::npos);
        CHECK(i_named_hlsl.find("void fp0_m0() {") != std::string::npos);

        // 10f. Multi-lane immediate shift drops redundant & 31u; multi-lane I_SHR casts to uintN.
        {
          dxbc::Instruction ushr;
          ushr.opcode = dxbc::Opcode::U_SHR;
          ushr.num_operands = 3;
          ushr.operands[0] = make_temp(0, 3);
          ushr.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          ushr.operands[2].type = dxbc::OperandType::IMMEDIATE32;
          ushr.operands[2].num_components = 2;
          ushr.operands[2].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
          ushr.operands[2].swizzle[0] = 0;
          ushr.operands[2].swizzle[1] = 1;
          ushr.operands[2].imm32[0] = 4u;
          ushr.operands[2].imm32[1] = 33u;
          const auto h_ushr = run_ps({ushr, uout});
          CHECK(h_ushr.find(">> uint2(4u, 1u)") != std::string::npos);
          CHECK(h_ushr.find("& 31u") == std::string::npos);

          dxbc::Instruction ishr;
          ishr.opcode = dxbc::Opcode::I_SHR;
          ishr.num_operands = 3;
          ishr.operands[0] = make_temp(0, 3);
          ishr.operands[1] = make_cb(0, 0, 0, 1, 0, 1);
          ishr.operands[2] = make_cb(0, 0, 2, 3, 2, 3);
          const auto h_ishr = run_ps({ishr, uout});
          CHECK(h_ishr.find("((uint2)asint(cb0[0].zw) & 31u)") != std::string::npos);
        }

        // 10g. Integer I_ADD with 0u simplifies away `+ 0u`.
        {
          dxbc::Instruction a_op;
          a_op.opcode = dxbc::Opcode::AND;
          a_op.num_operands = 3;
          a_op.operands[0] = make_temp(0, 1);
          a_op.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          a_op.operands[2] = make_cb(0, 0, 1, 1, 1, 1);
          dxbc::Instruction iadd0;
          iadd0.opcode = dxbc::Opcode::I_ADD;
          iadd0.num_operands = 3;
          iadd0.operands[0] = make_temp(0, 1);
          iadd0.operands[1] = make_temp_swiz(0, 0, 0, 0, 0);
          iadd0.operands[2] = make_imm(0u);
          dxbc::Instruction mout;
          mout.opcode = dxbc::Opcode::MOV;
          mout.num_operands = 2;
          mout.operands[0] = make_out_m(0, 1);
          mout.operands[1] = make_temp_swiz(0, 0, 0, 0, 0);
          const auto h_add0 = run_ps({a_op, iadd0, mout});
          CHECK(h_add0.find("+ 0u") == std::string::npos);
        }

        // 10h. Structured UAV store with dynamic offset uses d[_so] on lane 0 (no _so + 0u).
        {
          dxbc::DecodedShader cs;
          cs.stage = dxbc::ShaderStage::COMPUTE;
          cs.major = 5;
          cs.minor = 0;
          cs.temp_count = 1;
          cs.thread_group_size[0] = 1;
          cs.thread_group_size[1] = 1;
          cs.thread_group_size[2] = 1;
          dxbc::Phase cph;
          cph.temp_count = 1;
          dxbc::Declaration du;
          du.opcode = dxbc::Opcode::DCL_UAV_STRUCTURED;
          du.num_operands = 1;
          du.operands[0].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
          du.operands[0].index_dims = 1;
          du.operands[0].indices[0].imm = 0;
          du.stride = 16;
          cph.decls.push_back(du);
          dxbc::Declaration dtid;
          dtid.opcode = dxbc::Opcode::DCL_INPUT_SGV;
          dtid.num_operands = 1;
          dtid.operands[0].type = dxbc::OperandType::INPUT_THREAD_ID;
          cph.decls.push_back(dtid);
          dxbc::Instruction st;
          st.opcode = dxbc::Opcode::STORE_STRUCTURED;
          st.num_operands = 4;
          st.operands[0].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
          st.operands[0].index_dims = 1;
          st.operands[0].indices[0].imm = 0;
          st.operands[0].write_mask = 3;
          st.operands[1].type = dxbc::OperandType::INPUT_THREAD_ID;
          st.operands[1].num_components = 1;
          st.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
          st.operands[1].swizzle[0] = 0;
          st.operands[2] = make_cb(0, 0, 0, 0, 0, 0);
          st.operands[3] = make_cb(0, 0, 1, 2, 1, 2);
          cph.insts.push_back(st);
          dxbc::Instruction ret;
          ret.opcode = dxbc::Opcode::RET;
          cph.insts.push_back(ret);
          cs.phases.push_back(cph);
          dxbc::ReflectionInfo crdef;
          const auto clayout = analysis::BuildShaderLayout(cs, crdef);
          const auto csigs = analysis::BuildSignatureLayout(cs, {}, {}, {}, Mode::READABLE, &clayout);
          const auto ctypes = analysis::AnalyzeTypes(cs, clayout, csigs, Mode::READABLE);
          dxbc::IfceInfo cifce;
          dxbc::DebugInfo cdbg;
          Options copts;
          copts.mode = Mode::READABLE;
          std::string chlsl, cerr;
          CHECK(emit::EmitHlsl(cs, clayout, csigs, ctypes, cifce, cdbg, copts, chlsl, cerr));
          CHECK(chlsl.find(".d[_so] =") != std::string::npos);
          CHECK(chlsl.find("_so + 0u") == std::string::npos);
          CHECK(chlsl.find(".d[_so + 1u] =") != std::string::npos);
        }

        // 10i. All 6 D3D11 compute memory barriers emit exact 1:1 HLSL intrinsics.
        {
          auto test_sync = [&](uint32_t flags, const char* expected) {
            dxbc::DecodedShader cs;
            cs.stage = dxbc::ShaderStage::COMPUTE;
            cs.major = 5;
            cs.minor = 0;
            cs.thread_group_size[0] = 1;
            cs.thread_group_size[1] = 1;
            cs.thread_group_size[2] = 1;
            dxbc::Phase cph;
            dxbc::Instruction s;
            s.opcode = dxbc::Opcode::SYNC;
            s.sync_flags = flags;
            cph.insts.push_back(s);
            dxbc::Instruction ret;
            ret.opcode = dxbc::Opcode::RET;
            cph.insts.push_back(ret);
            cs.phases.push_back(cph);
            dxbc::ReflectionInfo crdef;
            const auto clayout = analysis::BuildShaderLayout(cs, crdef);
            const auto csigs = analysis::BuildSignatureLayout(cs, {}, {}, {}, Mode::READABLE, &clayout);
            const auto ctypes = analysis::AnalyzeTypes(cs, clayout, csigs, Mode::READABLE);
            dxbc::IfceInfo cifce;
            dxbc::DebugInfo cdbg;
            Options copts;
            copts.mode = Mode::READABLE;
            std::string chlsl, cerr;
            CHECK(emit::EmitHlsl(cs, clayout, csigs, ctypes, cifce, cdbg, copts, chlsl, cerr));
            CHECK(chlsl.find(expected) != std::string::npos);
          };
          using namespace dxbc::sync_flags;
          test_sync(TGSM_MEMORY, "GroupMemoryBarrier();");
          test_sync(THREADS_IN_GROUP | TGSM_MEMORY, "GroupMemoryBarrierWithGroupSync();");
          test_sync(UAV_MEMORY_GLOBAL, "DeviceMemoryBarrier();");
          test_sync(THREADS_IN_GROUP | UAV_MEMORY_GLOBAL, "DeviceMemoryBarrierWithGroupSync();");
          test_sync(UAV_MEMORY_GLOBAL | TGSM_MEMORY, "AllMemoryBarrier();");
          test_sync(THREADS_IN_GROUP | UAV_MEMORY_GLOBAL | TGSM_MEMORY, "AllMemoryBarrierWithGroupSync();");
        }

        // 10j. BUF_INFO non-structured .xy never references _bi1; RES_INFO rcpFloat on Buffer emits 1.0 / _ri0.
        {
          dxbc::DecodedShader cs;
          cs.stage = dxbc::ShaderStage::COMPUTE;
          cs.major = 5;
          cs.minor = 0;
          cs.temp_count = 2;
          cs.thread_group_size[0] = 1;
          cs.thread_group_size[1] = 1;
          cs.thread_group_size[2] = 1;
          dxbc::Phase cph;
          cph.temp_count = 2;
          dxbc::Declaration dt;
          dt.opcode = dxbc::Opcode::DCL_RESOURCE;
          dt.resource_dim = dxbc::ResourceDim::BUFFER;
          dt.return_type[0] = dxbc::ReturnType::FLOAT;
          dt.num_operands = 1;
          dt.operands[0].type = dxbc::OperandType::RESOURCE;
          dt.operands[0].index_dims = 1;
          dt.operands[0].indices[0].imm = 0;
          cph.decls.push_back(dt);
          dxbc::Declaration du;
          du.opcode = dxbc::Opcode::DCL_UAV_RAW;
          du.num_operands = 1;
          du.operands[0].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
          du.operands[0].index_dims = 1;
          du.operands[0].indices[0].imm = 0;
          cph.decls.push_back(du);

          dxbc::Instruction bi;
          bi.opcode = dxbc::Opcode::BUF_INFO;
          bi.num_operands = 2;
          bi.operands[0] = make_temp(0, 3);
          bi.operands[1].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
          bi.operands[1].num_components = 4;
          bi.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
          bi.operands[1].swizzle[0] = 0;
          bi.operands[1].swizzle[1] = 1;
          bi.operands[1].index_dims = 1;
          bi.operands[1].indices[0].imm = 0;
          cph.insts.push_back(bi);

          dxbc::Instruction ri;
          ri.opcode = dxbc::Opcode::RES_INFO;
          ri.res_info_return = dxbc::ResInfoReturnType::RCP_FLOAT;
          ri.num_operands = 3;
          ri.operands[0] = make_temp(1, 1);
          ri.operands[1] = make_imm(0u);
          ri.operands[2].type = dxbc::OperandType::RESOURCE;
          ri.operands[2].num_components = 4;
          ri.operands[2].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
          ri.operands[2].index_dims = 1;
          ri.operands[2].indices[0].imm = 0;
          cph.insts.push_back(ri);

          dxbc::Instruction ret;
          ret.opcode = dxbc::Opcode::RET;
          cph.insts.push_back(ret);
          cs.phases.push_back(cph);
          dxbc::ReflectionInfo crdef;
          const auto clayout = analysis::BuildShaderLayout(cs, crdef);
          const auto csigs = analysis::BuildSignatureLayout(cs, {}, {}, {}, Mode::READABLE, &clayout);
          const auto ctypes = analysis::AnalyzeTypes(cs, clayout, csigs, Mode::READABLE);
          dxbc::IfceInfo cifce;
          dxbc::DebugInfo cdbg;
          Options copts;
          copts.mode = Mode::READABLE;
          std::string chlsl, cerr;
          CHECK(emit::EmitHlsl(cs, clayout, csigs, ctypes, cifce, cdbg, copts, chlsl, cerr));
          CHECK(chlsl.find("_bi1") == std::string::npos);
          CHECK(chlsl.find("1.0 / _ri0") != std::string::npos);
        }

        // 10k. Integer identity/bitcast cleanups: U_MAD/I_MAD 0/1/addend-0, unsigned I_ADD, shift-by-0, this[0].y + 0u.
        {
          // I_ADD cb0[0].x + (-1) -> uint dst emits `asuint(cb0[0].x) - 1u` (no `asint`)
          dxbc::Instruction sub1;
          sub1.opcode = dxbc::Opcode::I_ADD;
          sub1.num_operands = 3;
          sub1.operands[0] = make_temp(0, 1);
          sub1.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          sub1.operands[2] = make_imm(0xFFFFFFFFu);
          const auto h_sub1 = run_ps({sub1, uout});
          CHECK(h_sub1.find("asuint(cb0[0].x) - 1u") != std::string::npos);
          CHECK(h_sub1.find("asint(") == std::string::npos);

          // U_MAD 0u * cb0[0].x + cb0[0].y -> asuint(cb0[0].y) (no `0u *`)
          dxbc::Instruction umad0;
          umad0.opcode = dxbc::Opcode::U_MAD;
          umad0.num_operands = 4;
          umad0.operands[0] = make_temp(0, 1);
          umad0.operands[1] = make_imm(0u);
          umad0.operands[2] = make_cb(0, 0, 0, 0, 0, 0);
          umad0.operands[3] = make_cb(0, 0, 1, 1, 1, 1);
          const auto h_umad0 = run_ps({umad0, uout});
          CHECK(h_umad0.find("0u *") == std::string::npos);

          // U_MAD 1u * cb0[0].x + cb0[0].y -> asuint(cb0[0].x) + asuint(cb0[0].y) (no `1u *`)
          dxbc::Instruction umad1;
          umad1.opcode = dxbc::Opcode::U_MAD;
          umad1.num_operands = 4;
          umad1.operands[0] = make_temp(0, 1);
          umad1.operands[1] = make_imm(1u);
          umad1.operands[2] = make_cb(0, 0, 0, 0, 0, 0);
          umad1.operands[3] = make_cb(0, 0, 1, 1, 1, 1);
          const auto h_umad1 = run_ps({umad1, uout});
          CHECK(h_umad1.find("1u *") == std::string::npos);
          CHECK(h_umad1.find("asuint(cb0[0].x) + asuint(cb0[0].y)") != std::string::npos);

          // I_MAD cb0[0].x * cb0[0].y + 0 -> no `+ 0`
          dxbc::Instruction imadc0;
          imadc0.opcode = dxbc::Opcode::I_MAD;
          imadc0.num_operands = 4;
          imadc0.operands[0] = make_temp(0, 1);
          imadc0.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          imadc0.operands[2] = make_cb(0, 0, 1, 1, 1, 1);
          imadc0.operands[3] = make_imm(0u);
          const auto h_imadc0 = run_ps({imadc0, uout});
          CHECK(h_imadc0.find("+ 0") == std::string::npos);

          // I_SHL by 0 / 32 elided
          dxbc::Instruction shl0;
          shl0.opcode = dxbc::Opcode::I_SHL;
          shl0.num_operands = 3;
          shl0.operands[0] = make_temp(0, 1);
          shl0.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          shl0.operands[2] = make_imm(32u);
          const auto h_shl0 = run_ps({shl0, uout});
          CHECK(h_shl0.find("<<") == std::string::npos);

          // I_ADD with THIS_POINTER elides `+ 0u`
          dxbc::Instruction add_this;
          add_this.opcode = dxbc::Opcode::I_ADD;
          add_this.num_operands = 3;
          add_this.operands[0] = make_temp(0, 1);
          add_this.operands[1] = make_cb(0, 0, 0, 0, 0, 0);
          add_this.operands[2].type = dxbc::OperandType::THIS_POINTER;
          add_this.operands[2].num_components = 4;
          add_this.operands[2].sel_mode = dxbc::OperandSelectionMode::SELECT1;
          add_this.operands[2].swizzle[0] = 1;
          const auto h_this = run_ps({add_this, uout});
          CHECK(h_this.find("+ 0u") == std::string::npos);
        }
      }
    }
  }
}
