// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "test_common.h"

void TestLiveRangeSplittingAndNoOpCoerce() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::COMPUTE;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 2;

  dxbc::Phase phase;
  phase.temp_count = 2;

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
  auto make_imm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // Live range 1: r0.x = 1.5f; r1.x = r0.x + 2.0f;  (pure Float32)
  dxbc::Instruction i0;
  i0.opcode = dxbc::Opcode::MOV;
  i0.num_operands = 2;
  i0.operands[0] = make_temp(0, 1);
  i0.operands[1] = make_imm(0x3FC00000u);  // 1.5f
  phase.insts.push_back(i0);

  dxbc::Instruction i1;
  i1.opcode = dxbc::Opcode::ADD;
  i1.num_operands = 3;
  i1.operands[0] = make_temp(1, 1);
  i1.operands[1] = make_temp(0, 0, true, 0);
  i1.operands[2] = make_imm(0x40000000u);  // 2.0f
  phase.insts.push_back(i1);

  // Live range 2: r0.x = 1u (subnormal bit pattern); r1.y = r0.x ^ 3u;  (pure Uint32!)
  dxbc::Instruction i2;
  i2.opcode = dxbc::Opcode::MOV;
  i2.num_operands = 2;
  i2.operands[0] = make_temp(0, 1);
  i2.operands[1] = make_imm(1u);
  phase.insts.push_back(i2);

  dxbc::Instruction i3;
  i3.opcode = dxbc::Opcode::XOR;
  i3.num_operands = 3;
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
  CHECK(pt.GetDefBank(0, 0, 0) == analysis::StorageBank::FLOAT32);
  CHECK(pt.GetUseBank(1, 1, 0) == analysis::StorageBank::FLOAT32);
  CHECK(pt.GetDefBank(2, 0, 0) == analysis::StorageBank::UINT32);
  CHECK(pt.GetUseBank(3, 1, 0) == analysis::StorageBank::UINT32);

  // Verify Coerce is a strict no-op when expr.type == target
  emit::EmitContext ctx{shader, layout, sigs, types};
  emit::TypedExpr fe;
  fe.code = "r0.x";
  fe.type = analysis::ValueType::FLOAT32;
  fe.lanes = 1;
  fe.is_atomic = true;
  const auto fe2 = emit::Coerce(fe, analysis::ValueType::FLOAT32, ctx);
  CHECK(fe2.code == "r0.x");
  CHECK(!ctx.need_as_float_bits);
}

void TestDoubleStructSizing() {
  using namespace dxbc2hlsl::dxbc;
  ReflectionVarType s;
  s.var_class = ShaderVarClass::STRUCT;
  ReflectionVarType a;
  a.name = "a";
  a.offset = 0;
  a.var_class = ShaderVarClass::SCALAR;
  a.var_type = ShaderVarType::FLOAT;
  ReflectionVarType d;
  d.name = "d";
  d.offset = 8;  // padded offset!
  d.var_class = ShaderVarClass::SCALAR;
  d.var_type = ShaderVarType::DOUBLE;
  s.members = {a, d};
  CHECK(ComputeVarTypeByteSize(s) == 16);  // max(0+4, 8+8) = 16, NOT 4+8=12
}

void TestAtomicUavAndTgsmLayout() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::COMPUTE;
  shader.major = 5;
  shader.minor = 0;

  dxbc::Phase phase;
  // dcl_uav_typed u0, 2d, uint
  dxbc::Declaration du;
  du.opcode = dxbc::Opcode::DCL_UAV_TYPED;
  du.resource_dim = dxbc::ResourceDim::TEXTURE2_D;
  du.return_type[0] = dxbc::ReturnType::UINT;
  du.num_operands = 1;
  du.operands[0].type = dxbc::OperandType::UNORDERED_ACCESS_VIEW;
  du.operands[0].index_dims = 1;
  du.operands[0].indices[0].imm = 0;
  phase.decls.push_back(du);

  // dcl_tgsm_raw g0, 8 (2 dwords)
  dxbc::Declaration dg;
  dg.opcode = dxbc::Opcode::DCL_TGSM_RAW;
  dg.stride = 4;
  dg.elem_count = 2;
  dg.num_operands = 1;
  dg.operands[0].type = dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY;
  dg.operands[0].index_dims = 1;
  dg.operands[0].indices[0].imm = 0;
  phase.decls.push_back(dg);

  // atomic_iadd u0, addr, val -> marks u0 scalar!
  dxbc::Instruction ia;
  ia.opcode = dxbc::Opcode::ATOMIC_I_ADD;
  ia.num_operands = 3;
  ia.operands[0] = du.operands[0];
  phase.insts.push_back(ia);

  // atomic_imin g0, l(0), val -> marks slot 0 signed
  dxbc::Instruction ig0;
  ig0.opcode = dxbc::Opcode::ATOMIC_I_MIN;
  ig0.num_operands = 3;
  ig0.operands[0] = dg.operands[0];
  ig0.operands[1].type = dxbc::OperandType::IMMEDIATE32;
  ig0.operands[1].num_components = 1;
  ig0.operands[1].imm32[0] = 0;
  phase.insts.push_back(ig0);

  // atomic_umax g0, l(4), val -> marks mixed struct!
  dxbc::Instruction ig1;
  ig1.opcode = dxbc::Opcode::ATOMIC_U_MAX;
  ig1.num_operands = 3;
  ig1.operands[0] = dg.operands[0];
  ig1.operands[1].type = dxbc::OperandType::IMMEDIATE32;
  ig1.operands[1].num_components = 1;
  ig1.operands[1].imm32[0] = 4;
  phase.insts.push_back(ig1);

  shader.phases.push_back(phase);
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto* u0 = layout.FindUav(0);
  CHECK(u0 != nullptr && u0->is_scalar);
  const auto* g0 = layout.FindTgsm(0);
  CHECK(g0 != nullptr && g0->mode == analysis::TgsmMode::RAW_MIXED_STRUCT);
  CHECK(g0 != nullptr && g0->signed_dword_slots.size() == 2 && g0->signed_dword_slots[0] && !g0->signed_dword_slots[1]);
}

void TestSm51ResourceAccessAndMin16() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::PIXEL;
  shader.major = 5;
  shader.minor = 1;
  shader.temp_count = 1;

  dxbc::Phase phase;
  phase.temp_count = 1;
  // min16float add: r0.x = r0.x + r0.x
  dxbc::Instruction add;
  add.opcode = dxbc::Opcode::ADD;
  add.num_operands = 3;
  add.operands[0].type = dxbc::OperandType::TEMP;
  add.operands[0].num_components = 4;
  add.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
  add.operands[0].write_mask = 1;
  add.operands[0].index_dims = 1;
  add.operands[0].indices[0].imm = 0;
  add.operands[0].min_precision = dxbc::MinPrecision::FLOAT16;
  add.operands[1] = add.operands[0];
  add.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
  add.operands[2] = add.operands[1];
  phase.insts.push_back(add);
  shader.phases.push_back(phase);

  analysis::ShaderLayout layout;
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  CHECK(types.phases[0].GetDefBank(0, 0, 0) == analysis::StorageBank::MIN16_FLOAT);

  emit::EmitContext ctx{shader, layout, sigs, types};
  dxbc::Operand res_op;
  res_op.type = dxbc::OperandType::RESOURCE;
  res_op.index_dims = 2;
  res_op.indices[0].imm = 0;
  res_op.indices[1].rep = dxbc::IndexRep::IMM32;
  res_op.indices[1].imm = 7;  // lowerBound = 5 -> array index 2u
  res_op.non_uniform = true;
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
  e0.semantic_name = "SV_TessFactor";
  e0.semantic_index = 0;
  e0.system_value = dxbc::SystemValue::FINAL_TRI_EDGE_TESS_FACTOR;
  e0.component_type = dxbc::RegisterComponentType::FLOAT32;
  e0.reg = 0;
  e0.mask = 1;
  pcsg.push_back(e0);

  dxbc::SignatureElement u0;
  u0.semantic_name = "EXTRA";
  u0.semantic_index = 0;
  u0.system_value = dxbc::SystemValue::UNDEFINED;
  u0.component_type = dxbc::RegisterComponentType::FLOAT32;
  u0.reg = 4;
  u0.mask = 1;
  pcsg.push_back(u0);

  const auto sigs = analysis::BuildSignatureLayout(shader, {}, {}, pcsg);
  CHECK(sigs.patch_constants.size() == 2);
  CHECK(sigs.patch_constants[1].is_array1);  // separated so it won't pack into reg 0!

  // Verify empty IFCE parses cleanly
  dxbc::IfceInfo ifce;
  std::string err;
  CHECK(dxbc::ParseIfce({}, ifce, err));
}

void TestCaseInsensitiveSemantics() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::PIXEL;
  shader.major = 5;
  shader.minor = 1;

  std::vector<dxbc::SignatureElement> isgn;
  dxbc::SignatureElement pos;
  pos.semantic_name = "SV_POSITION";
  pos.semantic_index = 0;
  pos.system_value = dxbc::SystemValue::POSITION;
  pos.component_type = dxbc::RegisterComponentType::FLOAT32;
  pos.reg = 0;
  pos.mask = 0xF;
  isgn.push_back(pos);

  dxbc::SignatureElement ff;
  ff.semantic_name = "SV_ISFRONTFACE";
  ff.semantic_index = 0;
  ff.system_value = dxbc::SystemValue::IS_FRONT_FACE;
  ff.component_type = dxbc::RegisterComponentType::UINT32;
  ff.reg = 1;
  ff.mask = 1;
  isgn.push_back(ff);

  std::vector<dxbc::SignatureElement> osgn;
  dxbc::SignatureElement rt0;
  rt0.semantic_name = "SV_TARGET";
  rt0.semantic_index = 0;
  rt0.system_value = dxbc::SystemValue::TARGET;
  rt0.component_type = dxbc::RegisterComponentType::FLOAT32;
  rt0.reg = 0;
  rt0.mask = 0xF;
  osgn.push_back(rt0);

  dxbc::SignatureElement rt1 = rt0;
  rt1.semantic_index = 1;
  rt1.reg = 1;
  osgn.push_back(rt1);

  dxbc::SignatureElement dep;
  dep.semantic_name = "SV_DEPTH";
  dep.semantic_index = 0;
  dep.system_value = dxbc::SystemValue::DEPTH;
  dep.component_type = dxbc::RegisterComponentType::FLOAT32;
  dep.reg = 0xFFFFFFFFu;
  dep.mask = 1;
  osgn.push_back(dep);

  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, osgn, {});
  CHECK(sigs.inputs.size() == 2);
  CHECK(sigs.inputs[0].semantic == "SV_POSITION");
  CHECK(sigs.inputs[1].is_scalar_sys_val && sigs.inputs[1].is_post_interp_sys_val);
  CHECK(sigs.outputs.size() == 3);
  CHECK(sigs.outputs[0].semantic == "SV_TARGET0");
  CHECK(sigs.outputs[1].semantic == "SV_TARGET1");
  CHECK(sigs.has_output_depth && sigs.outputs[2].field_name == "oDepth");

  // Readable mode drops the leading 'o' prefix on special PS outputs.
  {
    std::vector<dxbc::SignatureElement> special_osgn = {rt0};
    auto make_sv_out = [](const char* sem, dxbc::SystemValue sv,
                          dxbc::RegisterComponentType ct) {
      dxbc::SignatureElement e;
      e.semantic_name = sem;
      e.semantic_index = 0;
      e.system_value = sv;
      e.component_type = ct;
      e.reg = 0xFFFFFFFFu;
      e.mask = 1;
      return e;
    };
    special_osgn.push_back(make_sv_out("SV_Depth", dxbc::SystemValue::DEPTH,
                                       dxbc::RegisterComponentType::FLOAT32));
    special_osgn.push_back(make_sv_out("SV_DepthGreaterEqual",
                                       dxbc::SystemValue::DEPTH_GREATER_EQUAL,
                                       dxbc::RegisterComponentType::FLOAT32));
    special_osgn.push_back(make_sv_out("SV_DepthLessEqual",
                                       dxbc::SystemValue::DEPTH_LESS_EQUAL,
                                       dxbc::RegisterComponentType::FLOAT32));
    special_osgn.push_back(make_sv_out("SV_Coverage",
                                       dxbc::SystemValue::COVERAGE,
                                       dxbc::RegisterComponentType::UINT32));
    special_osgn.push_back(make_sv_out("SV_StencilRef",
                                       dxbc::SystemValue::STENCIL_REF,
                                       dxbc::RegisterComponentType::UINT32));
    const auto r_sigs = analysis::BuildSignatureLayout(
        shader, isgn, special_osgn, {}, Mode::READABLE);
    CHECK(r_sigs.outputs.size() == 6);
    CHECK(r_sigs.outputs[1].field_name == "depth");
    CHECK(r_sigs.outputs[2].field_name == "depthGE");
    CHECK(r_sigs.outputs[3].field_name == "depthLE");
    CHECK(r_sigs.outputs[4].field_name == "coverage");
    CHECK(r_sigs.outputs[5].field_name == "stencilRef");

    const auto e_sigs = analysis::BuildSignatureLayout(
        shader, isgn, special_osgn, {}, Mode::EXACT);
    CHECK(e_sigs.outputs[1].field_name == "oDepth");
    CHECK(e_sigs.outputs[2].field_name == "oDepthGE");
    CHECK(e_sigs.outputs[3].field_name == "oDepthLE");
    CHECK(e_sigs.outputs[4].field_name == "oMask");
    CHECK(e_sigs.outputs[5].field_name == "oStencilRef");

    // Single-output depth-only PS deduplicates against existing resource names.
    analysis::ShaderLayout res;
    analysis::CBufferLayout cb;
    analysis::NamedCBufferVar nv;
    nv.name = "depth";
    cb.named_vars.push_back(nv);
    res.cbuffers.push_back(cb);
    const auto d_sigs = analysis::BuildSignatureLayout(
        shader, isgn, {dep}, {}, Mode::READABLE, &res);
    CHECK(d_sigs.outputs.size() == 1);
    CHECK(d_sigs.outputs[0].field_name == "depth_1");
  }
}

void TestBitsetReachingDefsLoop() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::COMPUTE;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 2;

  dxbc::Phase phase;
  phase.temp_count = 2;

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
  auto make_imm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // r0.x = 1.0f (def 0, float)
  dxbc::Instruction i0;
  i0.opcode = dxbc::Opcode::MOV;
  i0.num_operands = 2;
  i0.operands[0] = make_temp(0, 1);
  i0.operands[1] = make_imm(0x3F800000u);
  phase.insts.push_back(i0);
  // loop
  dxbc::Instruction lp;
  lp.opcode = dxbc::Opcode::LOOP;
  phase.insts.push_back(lp);
  // r1.x = r0.x + 1.0f (upward-exposed use of r0.x: reaches def 0 and def 1 -> Float32!)
  dxbc::Instruction i2;
  i2.opcode = dxbc::Opcode::ADD;
  i2.num_operands = 3;
  i2.operands[0] = make_temp(1, 1);
  i2.operands[1] = make_temp(0, 0, true, 0);
  i2.operands[2] = make_imm(0x3F800000u);
  phase.insts.push_back(i2);
  // r0.x = r1.x * 2.0f (def 1, float)
  dxbc::Instruction i3;
  i3.opcode = dxbc::Opcode::MUL;
  i3.num_operands = 3;
  i3.operands[0] = make_temp(0, 1);
  i3.operands[1] = make_temp(1, 0, true, 0);
  i3.operands[2] = make_imm(0x40000000u);
  phase.insts.push_back(i3);
  // break
  dxbc::Instruction br;
  br.opcode = dxbc::Opcode::BREAK;
  phase.insts.push_back(br);
  // endloop
  dxbc::Instruction el;
  el.opcode = dxbc::Opcode::END_LOOP;
  phase.insts.push_back(el);
  // Separate live range after loop: r0.x = 5u; r1.y = r0.x & 3u (Uint32!)
  dxbc::Instruction i6;
  i6.opcode = dxbc::Opcode::MOV;
  i6.num_operands = 2;
  i6.operands[0] = make_temp(0, 1);
  i6.operands[1] = make_imm(5u);
  phase.insts.push_back(i6);
  dxbc::Instruction i7;
  i7.opcode = dxbc::Opcode::AND;
  i7.num_operands = 3;
  i7.operands[0] = make_temp(1, 2);
  i7.operands[1] = make_temp(0, 0, true, 0);
  i7.operands[2] = make_imm(3u);
  phase.insts.push_back(i7);

  shader.phases.push_back(phase);
  analysis::ShaderLayout layout;
  analysis::SignatureLayout sigs;
  const auto types = analysis::AnalyzeTypes(shader, layout, sigs);
  const auto& pt = types.phases[0];
  CHECK(pt.GetDefBank(0, 0, 0) == analysis::StorageBank::FLOAT32);
  CHECK(pt.GetDefBank(3, 0, 0) == analysis::StorageBank::FLOAT32);
  CHECK(pt.GetUseBank(2, 1, 0) == analysis::StorageBank::FLOAT32);
  CHECK(pt.GetDefBank(6, 0, 0) == analysis::StorageBank::UINT32);
  CHECK(pt.GetUseBank(7, 1, 0) == analysis::StorageBank::UINT32);
}

void TestCfgLoopBreakBeforeElse() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::COMPUTE;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 2;

  dxbc::Phase phase;
  phase.temp_count = 2;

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
  auto make_imm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // if (r1.x) { mov r0.x, 0; loop { mov r0.x, 1.0f; break; } } else { mov r0.x, 2u; }
  // and r1.y, r0.x, 3u
  dxbc::Instruction i_if;
  i_if.opcode = dxbc::Opcode::IF;
  i_if.test_non_zero = true;
  i_if.num_operands = 1;
  i_if.operands[0] = make_temp(1, 0, true, 0);
  phase.insts.push_back(i_if);
  dxbc::Instruction i_m0;
  i_m0.opcode = dxbc::Opcode::MOV;
  i_m0.num_operands = 2;
  i_m0.operands[0] = make_temp(0, 1);
  i_m0.operands[1] = make_imm(0u);
  phase.insts.push_back(i_m0);
  dxbc::Instruction i_lp;
  i_lp.opcode = dxbc::Opcode::LOOP;
  phase.insts.push_back(i_lp);
  dxbc::Instruction i_m1;
  i_m1.opcode = dxbc::Opcode::MOV;
  i_m1.num_operands = 2;
  i_m1.operands[0] = make_temp(0, 1);
  i_m1.operands[1] = make_imm(0x3F800000u);  // def 1 (Float)
  phase.insts.push_back(i_m1);
  dxbc::Instruction i_br;
  i_br.opcode = dxbc::Opcode::BREAK;
  phase.insts.push_back(i_br);
  dxbc::Instruction i_el;
  i_el.opcode = dxbc::Opcode::END_LOOP;
  phase.insts.push_back(i_el);
  dxbc::Instruction i_es;
  i_es.opcode = dxbc::Opcode::ELSE;
  phase.insts.push_back(i_es);
  dxbc::Instruction i_m2;
  i_m2.opcode = dxbc::Opcode::MOV;
  i_m2.num_operands = 2;
  i_m2.operands[0] = make_temp(0, 1);
  i_m2.operands[1] = make_imm(2u);  // def 2 (Uint)
  phase.insts.push_back(i_m2);
  dxbc::Instruction i_ei;
  i_ei.opcode = dxbc::Opcode::END_IF;
  phase.insts.push_back(i_ei);
  dxbc::Instruction i_and;
  i_and.opcode = dxbc::Opcode::AND;
  i_and.num_operands = 3;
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
  CHECK(pt.GetDefBank(3, 0, 0) == analysis::StorageBank::UINT32);
  CHECK(pt.GetDefBank(7, 0, 0) == analysis::StorageBank::UINT32);
  CHECK(pt.GetUseBank(9, 1, 0) == analysis::StorageBank::UINT32);
}

void TestLdStructuredSwizzle() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::COMPUTE;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 4;

  dxbc::Phase phase;
  phase.temp_count = 4;

  dxbc::Declaration dg;
  dg.opcode = dxbc::Opcode::DCL_TGSM_STRUCTURED;
  dg.stride = 16;
  dg.elem_count = 4;
  dg.num_operands = 1;
  dg.operands[0].type = dxbc::OperandType::THREAD_GROUP_SHARED_MEMORY;
  dg.operands[0].index_dims = 1;
  dg.operands[0].indices[0].imm = 0;
  phase.decls.push_back(dg);

  // ld_structured r3.xw, r0.y, r0.z, g0.yxxx
  dxbc::Instruction ld;
  ld.opcode = dxbc::Opcode::LD_STRUCTURED;
  ld.num_operands = 4;
  ld.operands[0].type = dxbc::OperandType::TEMP;
  ld.operands[0].num_components = 4;
  ld.operands[0].sel_mode = dxbc::OperandSelectionMode::MASK;
  ld.operands[0].write_mask = 0x9u;  // .xw
  ld.operands[0].index_dims = 1;
  ld.operands[0].indices[0].imm = 3;
  ld.operands[1].type = dxbc::OperandType::TEMP;
  ld.operands[1].num_components = 4;
  ld.operands[1].sel_mode = dxbc::OperandSelectionMode::SELECT1;
  ld.operands[1].swizzle[0] = 1;
  ld.operands[1].index_dims = 1;
  ld.operands[1].indices[0].imm = 0;
  ld.operands[2] = ld.operands[1];
  ld.operands[2].swizzle[0] = 2;
  ld.operands[3] = dg.operands[0];
  ld.operands[3].num_components = 4;
  ld.operands[3].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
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
  shader.stage = dxbc::ShaderStage::COMPUTE;
  shader.major = 5;
  shader.minor = 0;
  shader.temp_count = 2;

  dxbc::Phase phase;
  phase.temp_count = 2;

  auto make_temp_lane = [](uint32_t reg, uint8_t lane) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
    op.swizzle[0] = lane;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_temp_mask = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::TEMP;
    op.num_components = 4;
    op.sel_mode = dxbc::OperandSelectionMode::MASK;
    op.write_mask = mask;
    op.index_dims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto make_imm_u = [](uint32_t v) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::IMMEDIATE32;
    op.num_components = 1;
    op.sel_mode = dxbc::OperandSelectionMode::SELECT1;
    op.imm32[0] = v;
    return op;
  };

  // 0: mov r0.y, l(0)
  {
    dxbc::Instruction mov0;
    mov0.opcode = dxbc::Opcode::MOV;
    mov0.num_operands = 2;
    mov0.operands[0] = make_temp_mask(0, 0x2u);  // .y
    mov0.operands[1] = make_imm_u(0u);
    phase.insts.push_back(mov0);
  }
  // 1: iadd r0.y, r0.y, l(1) -> Uint32/Sint32 integer lane
  {
    dxbc::Instruction iadd;
    iadd.opcode = dxbc::Opcode::I_ADD;
    iadd.num_operands = 3;
    iadd.operands[0] = make_temp_mask(0, 0x2u);  // .y
    iadd.operands[1] = make_temp_lane(0, 1);     // r0.y
    iadd.operands[2] = make_imm_u(1u);
    phase.insts.push_back(iadd);
  }
  // 2: add r0.w, r1.w, l(2.0f) -> pure Float32 def on r0.w
  {
    dxbc::Instruction add_w;
    add_w.opcode = dxbc::Opcode::ADD;
    add_w.num_operands = 3;
    add_w.operands[0] = make_temp_mask(0, 0x8u);  // .w
    add_w.operands[1] = make_temp_lane(1, 3);     // r1.w
    add_w.operands[2] = make_imm_u(0x40000000u);  // 2.0f
    phase.insts.push_back(add_w);
  }
  // 3: mov r0.yz, r0.yywy -> mixed Uint32 (.y) + Float32 (.z) write
  {
    dxbc::Instruction mov;
    mov.opcode = dxbc::Opcode::MOV;
    mov.num_operands = 2;
    mov.operands[0] = make_temp_mask(0, 0x6u);  // .yz
    mov.operands[1].type = dxbc::OperandType::TEMP;
    mov.operands[1].num_components = 4;
    mov.operands[1].sel_mode = dxbc::OperandSelectionMode::SWIZZLE;
    mov.operands[1].swizzle[0] = 1;
    mov.operands[1].swizzle[1] = 1;
    mov.operands[1].swizzle[2] = 3;
    mov.operands[1].swizzle[3] = 1;
    mov.operands[1].index_dims = 1;
    mov.operands[1].indices[0].imm = 0;
    phase.insts.push_back(mov);
  }
  // 4: uge r1.x, r0.y, l(6) -> keeps r0.y in Uint32
  {
    dxbc::Instruction uge;
    uge.opcode = dxbc::Opcode::U_GE;
    uge.num_operands = 3;
    uge.operands[0] = make_temp_mask(1, 0x1u);  // .x
    uge.operands[1] = make_temp_lane(0, 1);     // r0.y
    uge.operands[2] = make_imm_u(6u);
    phase.insts.push_back(uge);
  }
  // 5: add r1.y, r0.z, l(1.0f) -> keeps r0.z in Float32
  {
    dxbc::Instruction add_z;
    add_z.opcode = dxbc::Opcode::ADD;
    add_z.num_operands = 3;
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

  for (Mode mode : {Mode::READABLE, Mode::EXACT}) {
    auto types = analysis::AnalyzeTypes(shader, layout, sigs, mode);
    auto& pt = types.phases[0];
    // Explicitly force mixed destination banks on `mov r0.yz, r0.yywy`:
    // lane 1 (.y) = Uint32, lane 2 (.z) = Float32.
    const size_t def_y = (size_t(3) << 3) | 1u;
    const size_t def_z = (size_t(3) << 3) | 2u;
    pt.def_bank[def_y] = analysis::StorageBank::UINT32;
    pt.def_bank[def_z] = analysis::StorageBank::FLOAT32;
    pt.use_bank[(size_t(5) << 5) | (size_t(1) << 2) | 2u] =
        analysis::StorageBank::FLOAT32;
    pt.temp_bank_used[0] |=
        static_cast<uint8_t>((1u << static_cast<uint8_t>(analysis::StorageBank::FLOAT32)) | (1u << static_cast<uint8_t>(analysis::StorageBank::UINT32)));
    Options opts;
    opts.mode = mode;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("float2 _w") == std::string::npos);
    CHECK(hlsl.find("uint2 _w") != std::string::npos);
    CHECK(hlsl.find("asfloatbits(_w.y)") != std::string::npos);
  }

  // Loop-only def read after END_LOOP keeps `= 0` for FXC X4000 safety;
  // pre-loop def remains uninitialized.
  {
    dxbc::DecodedShader ls;
    ls.stage = dxbc::ShaderStage::COMPUTE;
    ls.major = 5;
    ls.minor = 0;
    ls.temp_count = 2;
    dxbc::Phase lp;
    lp.temp_count = 2;
    // 0: mov r1.x, l(1u)
    dxbc::Instruction pre;
    pre.opcode = dxbc::Opcode::MOV;
    pre.num_operands = 2;
    pre.operands[0] = make_temp_mask(1, 1);
    pre.operands[1] = make_imm_u(1u);
    lp.insts.push_back(pre);
    // 1: loop
    dxbc::Instruction loop_i;
    loop_i.opcode = dxbc::Opcode::LOOP;
    lp.insts.push_back(loop_i);
    // 2: mov r0.x, l(2u)
    dxbc::Instruction in_def;
    in_def.opcode = dxbc::Opcode::MOV;
    in_def.num_operands = 2;
    in_def.operands[0] = make_temp_mask(0, 1);
    in_def.operands[1] = make_imm_u(2u);
    lp.insts.push_back(in_def);
    // 3: break
    dxbc::Instruction brk;
    brk.opcode = dxbc::Opcode::BREAK;
    lp.insts.push_back(brk);
    // 4: endloop
    dxbc::Instruction end_lp;
    end_lp.opcode = dxbc::Opcode::END_LOOP;
    lp.insts.push_back(end_lp);
    // 5: ult r0.y, r0.x, r1.x (forces UINT32 bank for r0.x and r1.x)
    dxbc::Instruction post;
    post.opcode = dxbc::Opcode::U_LT;
    post.num_operands = 3;
    post.operands[0] = make_temp_mask(0, 2);
    post.operands[1] = make_temp_lane(0, 0);
    post.operands[2] = make_temp_lane(1, 0);
    lp.insts.push_back(post);
    ls.phases.push_back(lp);

    dxbc::ReflectionInfo l_rdef;
    const auto l_layout = analysis::BuildShaderLayout(ls, l_rdef);
    analysis::SignatureLayout l_sigs;
    const auto types = analysis::AnalyzeTypes(ls, l_layout, l_sigs, Mode::READABLE);
    const auto& pt = types.phases[0];
    CHECK(pt.IsTempBankNeedsInit(0, analysis::StorageBank::UINT32));
    CHECK(!pt.IsTempBankNeedsInit(1, analysis::StorageBank::UINT32));
  }
}
