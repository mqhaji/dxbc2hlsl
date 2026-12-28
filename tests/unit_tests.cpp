#include "dxbc2hlsl/dxbc2hlsl.h"
#include "dxbc2hlsl/dxbc2hlsl_c.h"

#include "analysis/resources.h"
#include "analysis/signatures.h"
#include "analysis/types.h"
#include "dxbc/container.h"
#include "dxbc/decoder.h"
#include "dxbc/ifce.h"
#include "dxbc/rdef.h"
#include "dxbc/spdb.h"
#include "emit/emitter.h"
#include "emit/writer.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

namespace {

int gFailures = 0;

void Check(bool cond, const char* expr, int line) {
  if (!cond) {
    std::fprintf(stderr, "CHECK failed at line %d: %s\n", line, expr);
    ++gFailures;
  }
}

#define CHECK(expr) Check((expr), #expr, __LINE__)

std::vector<uint8_t> ReadFile(const char* path) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) return {};
  const auto end = in.tellg();
  if (end <= 0) return {};
  std::vector<uint8_t> data(static_cast<size_t>(end));
  in.seekg(0, std::ios::beg);
  if (!in.read(reinterpret_cast<char*>(data.data()), end)) return {};
  return data;
}

void TestInvalidInputs() {
  const auto empty = dxbc2hlsl::Decompile({});
  CHECK(!empty.ok);
  CHECK(!empty.error.empty());

  const std::array<uint8_t, 8> junk = {'N', 'O', 'P', 'E', 0, 1, 2, 3};
  const auto bad = dxbc2hlsl::Decompile(junk);
  CHECK(!bad.ok);
  CHECK(!bad.error.empty());

  // Valid DXBC header magic but truncated totalSize
  std::array<uint8_t, 32> trunc = {};
  trunc[0] = 'D';
  trunc[1] = 'X';
  trunc[2] = 'B';
  trunc[3] = 'C';
  trunc[24] = 0xFF;  // totalSize = 255 > 32
  std::string err;
  dxbc2hlsl::dxbc::Container c;
  CHECK(!dxbc2hlsl::dxbc::ParseContainer(trunc, c, err));
}

void TestDecodeAsmEdgeOps(const char* path, bool expectRdef) {
  const auto bytes = ReadFile(path);
  CHECK(!bytes.empty());
  if (bytes.empty()) return;

  std::string err;
  dxbc2hlsl::dxbc::Container c;
  CHECK(dxbc2hlsl::dxbc::ParseContainer(bytes, c, err));
  CHECK(!c.shdr.empty());
  CHECK(expectRdef ? !c.rdef.empty() : c.rdef.empty());

  dxbc2hlsl::dxbc::DecodedShader shader;
  CHECK(dxbc2hlsl::dxbc::DecodeShader(c.shdr, shader, err));
  CHECK(shader.stage == dxbc2hlsl::dxbc::ShaderStage::Compute);
  CHECK(shader.major == 5 && shader.minor == 0);
  CHECK(shader.tempCount == 9);
  CHECK(shader.threadGroupSize[0] == 1);
  CHECK(shader.threadGroupSize[1] == 1);
  CHECK(shader.threadGroupSize[2] == 1);
  CHECK(!shader.phases.empty());

  bool sawUAddC = false, sawUSubB = false, sawUMul = false, sawDAdd = false;
  bool sawCallC = false, sawRetC = false, sawLabel = false;
  for (const auto& inst : shader.phases[0].insts) {
    using Op = dxbc2hlsl::dxbc::Opcode;
    if (inst.opcode == Op::UAddC) sawUAddC = true;
    if (inst.opcode == Op::USubB) sawUSubB = true;
    if (inst.opcode == Op::UMul) sawUMul = true;
    if (inst.opcode == Op::DAdd) sawDAdd = true;
    if (inst.opcode == Op::CallC) sawCallC = true;
    if (inst.opcode == Op::RetC) sawRetC = true;
    if (inst.opcode == Op::Label) sawLabel = true;
  }
  CHECK(sawUAddC);
  CHECK(sawUSubB);
  CHECK(sawUMul);
  CHECK(sawDAdd);
  CHECK(sawCallC);
  CHECK(sawRetC);
  CHECK(sawLabel);
}

void TestLiveRangeSplittingAndNoOpCoerce() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto makeImm = [](uint32_t bits) {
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
  i0.operands[0] = makeTemp(0, 1);
  i0.operands[1] = makeImm(0x3FC00000u);  // 1.5f
  phase.insts.push_back(i0);

  dxbc::Instruction i1;
  i1.opcode = dxbc::Opcode::Add;
  i1.numOperands = 3;
  i1.operands[0] = makeTemp(1, 1);
  i1.operands[1] = makeTemp(0, 0, true, 0);
  i1.operands[2] = makeImm(0x40000000u);  // 2.0f
  phase.insts.push_back(i1);

  // Live range 2: r0.x = 1u (subnormal bit pattern); r1.y = r0.x ^ 3u;  (pure Uint32!)
  dxbc::Instruction i2;
  i2.opcode = dxbc::Opcode::Mov;
  i2.numOperands = 2;
  i2.operands[0] = makeTemp(0, 1);
  i2.operands[1] = makeImm(1u);
  phase.insts.push_back(i2);

  dxbc::Instruction i3;
  i3.opcode = dxbc::Opcode::Xor;
  i3.numOperands = 3;
  i3.operands[0] = makeTemp(1, 2);
  i3.operands[1] = makeTemp(0, 0, true, 0);
  i3.operands[2] = makeImm(3u);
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
  CHECK(g0 != nullptr && g0->signedDwordSlots.size() == 2 &&
        g0->signedDwordSlots[0] && !g0->signedDwordSlots[1]);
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
  dxbc::Operand resOp;
  resOp.type = dxbc::OperandType::Resource;
  resOp.indexDims = 2;
  resOp.indices[0].imm = 0;
  resOp.indices[1].rep = dxbc::IndexRep::Imm32;
  resOp.indices[1].imm = 7;  // lowerBound = 5 -> array index 2u
  resOp.nonUniform = true;
  const std::string acc =
      emit::FormatResourceAccess("texArr", resOp, 5, 12, 0, 0, ctx);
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

void TestSdbgParser() {
  using namespace dxbc2hlsl::dxbc;
  // Synthetic minimal valid SDBG chunk (84-byte header + ascii data section)
  const std::string src = "shaders/test_post.hlsl\n#line 1 \"foo.hlsl\"\n";
  const std::string comp = "Microsoft (R) HLSL Shader Compiler 9.29.952.3111";
  const std::string entry = "ps_main";
  const std::string prof = "ps_5_0";
  const uint32_t compRel = static_cast<uint32_t>(src.size());
  const uint32_t entryRel = compRel + static_cast<uint32_t>(comp.size()) + 1u;
  const uint32_t profRel = entryRel + static_cast<uint32_t>(entry.size()) + 1u;
  const std::string payload =
      src + comp + std::string(1, '\0') + entry + std::string(1, '\0') + prof +
      std::string(1, '\0');
  std::vector<uint8_t> buf(84 + payload.size(), 0);
  auto writeU32 = [&](size_t off, uint32_t v) {
    buf[off] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };
  writeU32(0, 84);
  writeU32(1 * 4, compRel);
  writeU32(2 * 4, entryRel);
  writeU32(3 * 4, profRel);
  writeU32(20 * 4, 0);  // asciiBase = headerSize + 0
  for (size_t i = 0; i < payload.size(); ++i) {
    buf[84 + i] = static_cast<uint8_t>(payload[i]);
  }
  DebugInfo info;
  CHECK(ParseDebugInfo(buf, kFourCC_SDBG, info));
  CHECK(info.valid);
  CHECK(info.sourceFile == "shaders/test_post.hlsl");
  CHECK(info.compilerInfo == comp);
  CHECK(info.entryPoint == entry);
  CHECK(info.profile == prof);

  // Truncated / malformed SDBG fails safely without crashing.
  std::vector<uint8_t> small(12, 0);
  CHECK(!ParseDebugInfo(small, kFourCC_SDBG, info));
  CHECK(!info.valid);
}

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

  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto makeCb = [](uint32_t row, uint8_t lane) {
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
  mul.operands[0] = makeTemp(0, 1);
  mul.operands[1] = makeCb(0, 0);
  mul.operands[2] = makeCb(1, 0);
  phase.insts.push_back(mul);

  // r1.x = r0.x + g_color.y
  dxbc::Instruction add;
  add.opcode = dxbc::Opcode::Add;
  add.numOperands = 3;
  add.operands[0] = makeTemp(1, 1);
  add.operands[1] = makeTemp(0, 0, true, 0);
  add.operands[2] = makeCb(0, 1);
  phase.insts.push_back(add);

  // Float comparison + negated if (testNonZero=false) MUST keep !(...) for NaN safety!
  dxbc::Instruction lt;
  lt.opcode = dxbc::Opcode::Lt;
  lt.numOperands = 3;
  lt.operands[0] = makeTemp(0, 2);
  lt.operands[1] = makeTemp(1, 0, true, 0);
  lt.operands[2] = makeCb(1, 0);
  phase.insts.push_back(lt);

  dxbc::Instruction ifn;
  ifn.opcode = dxbc::Opcode::If;
  ifn.testNonZero = false;
  ifn.numOperands = 1;
  ifn.operands[0] = makeTemp(0, 0, true, 1);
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

void TestBitsetReachingDefsLoop() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Compute;
  shader.major = 5;
  shader.minor = 0;
  shader.tempCount = 2;

  dxbc::Phase phase;
  phase.tempCount = 2;

  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto makeImm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // r0.x = 1.0f (def 0, float)
  dxbc::Instruction i0;
  i0.opcode = dxbc::Opcode::Mov; i0.numOperands = 2;
  i0.operands[0] = makeTemp(0, 1); i0.operands[1] = makeImm(0x3F800000u);
  phase.insts.push_back(i0);
  // loop
  dxbc::Instruction lp; lp.opcode = dxbc::Opcode::Loop; phase.insts.push_back(lp);
  // r1.x = r0.x + 1.0f (upward-exposed use of r0.x: reaches def 0 and def 1 -> Float32!)
  dxbc::Instruction i2;
  i2.opcode = dxbc::Opcode::Add; i2.numOperands = 3;
  i2.operands[0] = makeTemp(1, 1);
  i2.operands[1] = makeTemp(0, 0, true, 0);
  i2.operands[2] = makeImm(0x3F800000u);
  phase.insts.push_back(i2);
  // r0.x = r1.x * 2.0f (def 1, float)
  dxbc::Instruction i3;
  i3.opcode = dxbc::Opcode::Mul; i3.numOperands = 3;
  i3.operands[0] = makeTemp(0, 1);
  i3.operands[1] = makeTemp(1, 0, true, 0);
  i3.operands[2] = makeImm(0x40000000u);
  phase.insts.push_back(i3);
  // break
  dxbc::Instruction br; br.opcode = dxbc::Opcode::Break; phase.insts.push_back(br);
  // endloop
  dxbc::Instruction el; el.opcode = dxbc::Opcode::EndLoop; phase.insts.push_back(el);
  // Separate live range after loop: r0.x = 5u; r1.y = r0.x & 3u (Uint32!)
  dxbc::Instruction i6;
  i6.opcode = dxbc::Opcode::Mov; i6.numOperands = 2;
  i6.operands[0] = makeTemp(0, 1); i6.operands[1] = makeImm(5u);
  phase.insts.push_back(i6);
  dxbc::Instruction i7;
  i7.opcode = dxbc::Opcode::And; i7.numOperands = 3;
  i7.operands[0] = makeTemp(1, 2);
  i7.operands[1] = makeTemp(0, 0, true, 0);
  i7.operands[2] = makeImm(3u);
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

  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto makeImm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };

  // if (r1.x) { mov r0.x, 0; loop { mov r0.x, 1.0f; break; } } else { mov r0.x, 2u; }
  // and r1.y, r0.x, 3u
  dxbc::Instruction iIf;
  iIf.opcode = dxbc::Opcode::If; iIf.testNonZero = true; iIf.numOperands = 1;
  iIf.operands[0] = makeTemp(1, 0, true, 0);
  phase.insts.push_back(iIf);
  dxbc::Instruction iM0;
  iM0.opcode = dxbc::Opcode::Mov; iM0.numOperands = 2;
  iM0.operands[0] = makeTemp(0, 1); iM0.operands[1] = makeImm(0u);
  phase.insts.push_back(iM0);
  dxbc::Instruction iLp; iLp.opcode = dxbc::Opcode::Loop; phase.insts.push_back(iLp);
  dxbc::Instruction iM1;
  iM1.opcode = dxbc::Opcode::Mov; iM1.numOperands = 2;
  iM1.operands[0] = makeTemp(0, 1); iM1.operands[1] = makeImm(0x3F800000u);  // def 1 (Float)
  phase.insts.push_back(iM1);
  dxbc::Instruction iBr; iBr.opcode = dxbc::Opcode::Break; phase.insts.push_back(iBr);
  dxbc::Instruction iEl; iEl.opcode = dxbc::Opcode::EndLoop; phase.insts.push_back(iEl);
  dxbc::Instruction iEs; iEs.opcode = dxbc::Opcode::Else; phase.insts.push_back(iEs);
  dxbc::Instruction iM2;
  iM2.opcode = dxbc::Opcode::Mov; iM2.numOperands = 2;
  iM2.operands[0] = makeTemp(0, 1); iM2.operands[1] = makeImm(2u);  // def 2 (Uint)
  phase.insts.push_back(iM2);
  dxbc::Instruction iEi; iEi.opcode = dxbc::Opcode::EndIf; phase.insts.push_back(iEi);
  dxbc::Instruction iAnd;
  iAnd.opcode = dxbc::Opcode::And; iAnd.numOperands = 3;
  iAnd.operands[0] = makeTemp(1, 2);
  iAnd.operands[1] = makeTemp(0, 0, true, 0);
  iAnd.operands[2] = makeImm(3u);
  phase.insts.push_back(iAnd);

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
  const size_t p0 = hlsl.find("+ 0u]");
  CHECK(p1 != std::string::npos && p0 != std::string::npos && p1 < p0);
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
  dxbc::ReflectionVar vRoot;
  vRoot.name = "globals";
  vRoot.startOffset = 0;
  vRoot.size = 80;
  vRoot.type.varClass = dxbc::ShaderVarClass::Struct;
  dxbc::ReflectionVarType mMat;
  mMat.name = "mView";
  mMat.offset = 0;
  mMat.varClass = dxbc::ShaderVarClass::MatrixRows;
  mMat.varType = dxbc::ShaderVarType::Float;
  mMat.rows = 4;
  mMat.cols = 4;
  dxbc::ReflectionVarType mGain;
  mGain.name = "mGain";
  mGain.offset = 64;
  mGain.varClass = dxbc::ShaderVarClass::Scalar;
  mGain.varType = dxbc::ShaderVarType::Float;
  mGain.rows = 1;
  mGain.cols = 1;
  vRoot.type.members = {mMat, mGain};
  cb.vars = {vRoot};
  rdef.cbuffers.push_back(cb);
  dxbc::ReflectionResource rr;
  rr.name = "Frame";
  rr.type = dxbc::ShaderInputType::CBuffer;
  rr.bindPoint = 0;
  rr.cbufferIndex = 0;
  rdef.resources.push_back(rr);

  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto makeCb = [](uint32_t row, uint8_t lane) {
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
  auto makeImmF = [](uint32_t bits) {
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
  add1.opcode = dxbc::Opcode::Add; add1.numOperands = 3;
  add1.operands[0] = makeTemp(0, 1);
  add1.operands[1] = makeCb(1, 0);
  add1.operands[2] = makeCb(4, 0);
  phase.insts.push_back(add1);

  dxbc::Operand outOp;
  outOp.type = dxbc::OperandType::Output;
  outOp.numComponents = 4;
  outOp.selMode = dxbc::OperandSelectionMode::Mask;
  outOp.writeMask = 1;
  outOp.indexDims = 1;
  outOp.indices[0].imm = 0;

  dxbc::Instruction oUse1;
  oUse1.opcode = dxbc::Opcode::Mov; oUse1.numOperands = 2;
  oUse1.operands[0] = outOp;
  oUse1.operands[1] = makeTemp(0, 0, true, 0);
  phase.insts.push_back(oUse1);

  dxbc::Instruction selfMov;
  selfMov.opcode = dxbc::Opcode::Mov; selfMov.numOperands = 2;
  selfMov.operands[0] = makeTemp(0, 1);
  selfMov.operands[1] = makeTemp(0, 0, true, 0);
  phase.insts.push_back(selfMov);

  dxbc::Instruction subAssign;
  subAssign.opcode = dxbc::Opcode::Add; subAssign.numOperands = 3;
  subAssign.operands[0] = makeTemp(0, 1);
  subAssign.operands[1] = makeTemp(0, 0, true, 0);
  subAssign.operands[2] = makeCb(4, 0);
  subAssign.operands[2].modifier = dxbc::OperandModifier::Neg;
  phase.insts.push_back(subAssign);

  dxbc::Instruction oUse2;
  oUse2.opcode = dxbc::Opcode::Mov; oUse2.numOperands = 2;
  oUse2.operands[0] = outOp; oUse2.operands[0].writeMask = 2;
  oUse2.operands[1] = makeTemp(0, 0, true, 0);
  phase.insts.push_back(oUse2);

  dxbc::Instruction mx;
  mx.opcode = dxbc::Opcode::Max; mx.numOperands = 3;
  mx.operands[0] = makeTemp(1, 1);
  mx.operands[1] = makeTemp(0, 0, true, 0);
  mx.operands[2] = makeImmF(0u);
  phase.insts.push_back(mx);

  dxbc::Instruction mn;
  mn.opcode = dxbc::Opcode::Min; mn.numOperands = 3;
  mn.operands[0] = makeTemp(0, 1);
  mn.operands[1] = makeTemp(1, 0, true, 0);
  mn.operands[2] = makeImmF(0x3F800000u);
  phase.insts.push_back(mn);

  dxbc::Instruction if1;
  if1.opcode = dxbc::Opcode::If; if1.testNonZero = true; if1.numOperands = 1;
  if1.operands[0] = makeTemp(0, 0, true, 0);
  phase.insts.push_back(if1);
  dxbc::Instruction mA;
  mA.opcode = dxbc::Opcode::Mov; mA.numOperands = 2;
  mA.operands[0] = makeTemp(0, 2); mA.operands[1] = makeImmF(0x3F800000u);
  phase.insts.push_back(mA);
  dxbc::Instruction es; es.opcode = dxbc::Opcode::Else; phase.insts.push_back(es);
  dxbc::Instruction if2;
  if2.opcode = dxbc::Opcode::If; if2.testNonZero = true; if2.numOperands = 1;
  if2.operands[0] = makeTemp(0, 0, true, 2);
  phase.insts.push_back(if2);
  dxbc::Instruction mB;
  mB.opcode = dxbc::Opcode::Mov; mB.numOperands = 2;
  mB.operands[0] = makeTemp(0, 2); mB.operands[1] = makeImmF(0x40000000u);
  phase.insts.push_back(mB);
  dxbc::Instruction ei1; ei1.opcode = dxbc::Opcode::EndIf; phase.insts.push_back(ei1);
  dxbc::Instruction ei2; ei2.opcode = dxbc::Opcode::EndIf; phase.insts.push_back(ei2);

  shader.phases.push_back(phase);

  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semanticName = "SV_Position"; sp.systemValue = dxbc::SystemValue::Position;
  sp.componentType = dxbc::RegisterComponentType::Float32; sp.reg = 0; sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement st;
  st.semanticName = "SV_Target"; st.semanticIndex = 0; st.systemValue = dxbc::SystemValue::Target;
  st.componentType = dxbc::RegisterComponentType::Float32; st.reg = 0; st.mask = 0xF;
  osgn.push_back(st);

  const auto layout = analysis::BuildShaderLayout(shader, rdef);
  const auto* cb0 = layout.FindCBuffer(0);
  CHECK(cb0 != nullptr && cb0->canUseNamedMembers && cb0->namedVars.size() == 2);
  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, osgn, {}, Mode::Readable, &layout);
  CHECK(sigs.inputs[0].fieldName == "v_pos");
  CHECK(sigs.outputs[0].fieldName == "o_target0");

  const auto types = analysis::AnalyzeTypes(shader, layout, sigs, Mode::Readable);
  dxbc::IfceInfo ifce;
  dxbc::DebugInfo dbg;
  Options opts;
  opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, layout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("float4 mView[4] : packoffset(c0);") != std::string::npos);
  CHECK(hlsl.find("mView[1].x + mGain") != std::string::npos);
  CHECK(hlsl.find("r0.x = r0.x;") == std::string::npos);
  CHECK(hlsl.find("r0.x -= mGain;") != std::string::npos);
  CHECK(hlsl.find("saturate(r0.x)") != std::string::npos);
  CHECK(hlsl.find("} else if (") != std::string::npos);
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

  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false, uint8_t lane = 0) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Select1;
      op.swizzle[0] = op.swizzle[1] = op.swizzle[2] = op.swizzle[3] = lane;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto makeImmF = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };
  auto makeOut = [](uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Output;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Mask;
    op.writeMask = mask;
    op.indexDims = 1;
    op.indices[0].imm = 0;
    return op;
  };
  auto makeIn = [](uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Input;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.swizzle[0] = 0; op.swizzle[1] = 1; op.swizzle[2] = 2; op.swizzle[3] = 3;
    op.indexDims = 1;
    op.indices[0].imm = 0;
    (void)mask;
    return op;
  };

  // inst 0: add r0.xy, v0.xy, (-0.5, -0.5) -> broadcast negative literal fold!
  dxbc::Instruction addNeg;
  addNeg.opcode = dxbc::Opcode::Add; addNeg.numOperands = 3;
  addNeg.operands[0] = makeTemp(0, 0x3);
  addNeg.operands[1] = makeIn(0x3);
  addNeg.operands[2] = makeImmF(0xBF000000u);  // -0.5f
  phase.insts.push_back(addNeg);

  // inst 1: mad r1.x, r0.x, r0.y, r0.x (c from Add -> NO precise needed)
  dxbc::Instruction madClean;
  madClean.opcode = dxbc::Opcode::Mad; madClean.numOperands = 4;
  madClean.operands[0] = makeTemp(1, 1);
  madClean.operands[1] = makeTemp(0, 0, true, 0);
  madClean.operands[2] = makeTemp(0, 0, true, 1);
  madClean.operands[3] = makeTemp(0, 0, true, 0);
  phase.insts.push_back(madClean);

  // inst 2: mul r2.x, r0.x, r0.y
  dxbc::Instruction mulInst;
  mulInst.opcode = dxbc::Opcode::Mul; mulInst.numOperands = 3;
  mulInst.operands[0] = makeTemp(2, 1);
  mulInst.operands[1] = makeTemp(0, 0, true, 0);
  mulInst.operands[2] = makeTemp(0, 0, true, 1);
  phase.insts.push_back(mulInst);

  // inst 3: mad r1.y, r0.x, r0.y, r2.x (c from Mul -> precise NEEDED)
  dxbc::Instruction madPrecise;
  madPrecise.opcode = dxbc::Opcode::Mad; madPrecise.numOperands = 4;
  madPrecise.operands[0] = makeTemp(1, 2);
  madPrecise.operands[1] = makeTemp(0, 0, true, 0);
  madPrecise.operands[2] = makeTemp(0, 0, true, 1);
  madPrecise.operands[3] = makeTemp(2, 0, true, 0);
  phase.insts.push_back(madPrecise);

  // inst 4: mov r3.x, 0 (int counter)
  dxbc::Instruction mov0;
  mov0.opcode = dxbc::Opcode::Mov; mov0.numOperands = 2;
  mov0.operands[0] = makeTemp(3, 1);
  mov0.operands[1] = makeImmF(0u);
  phase.insts.push_back(mov0);

  // inst 5..10: loop { ige r3.y, r3.x, 10; breakc_nz r3.y; iadd r3.x, r3.x, 1; }
  dxbc::Instruction lp; lp.opcode = dxbc::Opcode::Loop;
  phase.insts.push_back(lp);
  dxbc::Instruction ige;
  ige.opcode = dxbc::Opcode::IGe; ige.numOperands = 3;
  ige.operands[0] = makeTemp(3, 2);
  ige.operands[1] = makeTemp(3, 0, true, 0);
  ige.operands[2] = makeImmF(10u);
  phase.insts.push_back(ige);
  dxbc::Instruction bc;
  bc.opcode = dxbc::Opcode::BreakC; bc.testNonZero = true; bc.numOperands = 1;
  bc.operands[0] = makeTemp(3, 0, true, 1);
  phase.insts.push_back(bc);
  dxbc::Instruction inc;
  inc.opcode = dxbc::Opcode::IAdd; inc.numOperands = 3;
  inc.operands[0] = makeTemp(3, 1);
  inc.operands[1] = makeTemp(3, 0, true, 0);
  inc.operands[2] = makeImmF(1u);
  phase.insts.push_back(inc);
  dxbc::Instruction elp; elp.opcode = dxbc::Opcode::EndLoop;
  phase.insts.push_back(elp);

  // Float NaN-safe loop: loop { lt r0.z, r1.x, 1.0; breakc_nz r0.z; ... }
  dxbc::Instruction lp2; lp2.opcode = dxbc::Opcode::Loop;
  phase.insts.push_back(lp2);
  dxbc::Instruction flt;
  flt.opcode = dxbc::Opcode::Lt; flt.numOperands = 3;
  flt.operands[0] = makeTemp(0, 4);
  flt.operands[1] = makeTemp(1, 0, true, 0);
  flt.operands[2] = makeImmF(0x3F800000u);
  phase.insts.push_back(flt);
  dxbc::Instruction bc2;
  bc2.opcode = dxbc::Opcode::BreakC; bc2.testNonZero = true; bc2.numOperands = 1;
  bc2.operands[0] = makeTemp(0, 0, true, 2);
  phase.insts.push_back(bc2);
  dxbc::Instruction add1;
  add1.opcode = dxbc::Opcode::Add; add1.numOperands = 3;
  add1.operands[0] = makeTemp(1, 1);
  add1.operands[1] = makeTemp(1, 0, true, 0);
  add1.operands[2] = makeImmF(0x3F800000u);
  phase.insts.push_back(add1);
  dxbc::Instruction elp2; elp2.opcode = dxbc::Opcode::EndLoop;
  phase.insts.push_back(elp2);

  // Write r1.xy and r3.x to output so nothing is dead.
  dxbc::Instruction o1;
  o1.opcode = dxbc::Opcode::Mov; o1.numOperands = 2;
  o1.operands[0] = makeOut(0x3);
  o1.operands[1] = makeTemp(1, 0, true, 0);
  o1.operands[1].selMode = dxbc::OperandSelectionMode::Swizzle;
  o1.operands[1].swizzle[0] = 0; o1.operands[1].swizzle[1] = 1;
  o1.operands[1].swizzle[2] = 0; o1.operands[1].swizzle[3] = 0;
  phase.insts.push_back(o1);

  dxbc::Instruction o2;
  o2.opcode = dxbc::Opcode::ItoF; o2.numOperands = 2;
  o2.operands[0] = makeOut(0x4);
  o2.operands[1] = makeTemp(3, 0, true, 0);
  phase.insts.push_back(o2);

  shader.phases.push_back(phase);
  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semanticName = "SV_Position"; sp.systemValue = dxbc::SystemValue::Position;
  sp.componentType = dxbc::RegisterComponentType::Float32; sp.reg = 0; sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement st;
  st.semanticName = "SV_Target"; st.semanticIndex = 0; st.systemValue = dxbc::SystemValue::Target;
  st.componentType = dxbc::RegisterComponentType::Float32; st.reg = 0; st.mask = 0xF;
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
  CHECK(hlsl.find("[loop] while (r3_i.x < 10)") != std::string::npos);
  CHECK(hlsl.find("[loop] while (!(r1.x < 1.0))") != std::string::npos);
  CHECK(hlsl.find("while (true)") == std::string::npos);
}

void TestWave3SdbgExtractInspectAndCAbi() {
  using namespace dxbc2hlsl;
  // 1. Build a minimal synthetic SDBG chunk with 1 file entry.
  const std::string fname = "test_shader.hlsl";
  const std::string fsrc = "float4 main() : SV_Target { return 1.0; }\n";
  std::vector<uint8_t> chunk(84u + 16u + fname.size() + fsrc.size(), 0);
  auto putU32 = [&](size_t off, uint32_t v) {
    chunk[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    chunk[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    chunk[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    chunk[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };
  putU32(0, 84u);                  // headerSize
  putU32(5u * 4u, 1u);             // numFiles
  putU32(6u * 4u, 0u);             // filesRel (at headerSize + 0)
  putU32(20u * 4u, 16u);           // asciiRel (at headerSize + 16)
  // file[0]: {nameOff, nameLen, srcOff, srcLen}
  putU32(84u + 0u, 0u);
  putU32(84u + 4u, static_cast<uint32_t>(fname.size()));
  putU32(84u + 8u, static_cast<uint32_t>(fname.size()));
  putU32(84u + 12u, static_cast<uint32_t>(fsrc.size()));
  std::copy(fname.begin(), fname.end(), chunk.begin() + 100);
  std::copy(fsrc.begin(), fsrc.end(), chunk.begin() + 100 + fname.size());

  std::vector<dxbc::DebugSourceChunkFile> extracted;
  CHECK(dxbc::ExtractSdbgSources(chunk, dxbc::kFourCC_SDBG, extracted));
  CHECK(extracted.size() == 1);
  CHECK(extracted[0].filename == fname);
  CHECK(extracted[0].content == fsrc);

  // Out-of-bounds srcLen must be rejected cleanly.
  putU32(84u + 12u, 999999u);
  CHECK(!dxbc::ExtractSdbgSources(chunk, dxbc::kFourCC_SDBG, extracted));
  CHECK(extracted.empty());

  // 2. Inspect() and C ABI on asm_edge_ops fixture.
  std::ifstream in("tests/fixtures/asm_edge_ops-cs_5_0-full.cso",
                   std::ios::binary | std::ios::ate);
  CHECK(static_cast<bool>(in));
  const auto sz = in.tellg();
  std::vector<uint8_t> bytes(static_cast<size_t>(sz));
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char*>(bytes.data()), sz);

  const auto info = Inspect(bytes);
  CHECK(info.ok);
  CHECK(info.stage == "cs");
  CHECK(info.targetProfile == "cs_5_0");
  CHECK(info.instructionCount > 0);
  CHECK(info.hasRdef);

  dxbc2hlsl_options_t copts = dxbc2hlsl_default_options();
  CHECK(copts.mode == DXBC2HLSL_MODE_READABLE);
  dxbc2hlsl_result_t cres{};
  CHECK(dxbc2hlsl_decompile(bytes.data(), bytes.size(), &copts, &cres) == 1);
  CHECK(cres.ok == 1);
  CHECK(cres.hlsl != nullptr && cres.hlsl_len > 0);
  CHECK(cres.target_profile != nullptr &&
        std::string(cres.target_profile) == "cs_5_0");
  dxbc2hlsl_free_result(&cres);
  CHECK(cres.hlsl == nullptr);

  size_t slen = 99;
  char* sfn = nullptr;
  char* ssrc = dxbc2hlsl_extract_source(bytes.data(), bytes.size(), &slen, &sfn);
  CHECK(ssrc == nullptr && slen == 0 && sfn == nullptr);
  dxbc2hlsl_free_string(ssrc);
  dxbc2hlsl_free_string(sfn);
}

void TestWave4PerfLookupsAndPolish() {
  using namespace dxbc2hlsl;
  // 1. O(1) resource lookup (both < 64 and >= 64 fallback).
  analysis::ShaderLayout layout;
  analysis::CBufferLayout c0, c70;
  c0.rangeId = 3; c0.name = "cbA";
  c70.rangeId = 70; c70.name = "cbB";
  c0.namedVars = {
      {"first", 0, analysis::ValueType::Float32, 4, 0},
      {"arr", 16, analysis::ValueType::Float32, 4, 3},  // 16..63
      {"last", 80, analysis::ValueType::Uint32, 1, 0},   // 80..83 (gap at 64..79)
  };
  layout.cbuffers = {c0, c70};
  layout.cbufferIdx[3] = 0;

  CHECK(layout.FindCBuffer(3) != nullptr && layout.FindCBuffer(3)->name == "cbA");
  CHECK(layout.FindCBuffer(4) == nullptr);
  CHECK(layout.FindCBuffer(70) != nullptr && layout.FindCBuffer(70)->name == "cbB");
  CHECK(layout.FindCBuffer(71) == nullptr);

  // 2. FindNamedVarAt binary search edge cases.
  const auto* cbA = layout.FindCBuffer(3);
  uint32_t elem = 99;
  uint8_t lane = 99;
  const auto* nv = cbA->FindNamedVarAt(0, elem, lane);
  CHECK(nv && nv->name == "first" && elem == 0 && lane == 0);
  nv = cbA->FindNamedVarAt(12, elem, lane);
  CHECK(nv && nv->name == "first" && elem == 0 && lane == 3);
  nv = cbA->FindNamedVarAt(36, elem, lane);  // arr[1].y
  CHECK(nv && nv->name == "arr" && elem == 1 && lane == 1);
  nv = cbA->FindNamedVarAt(64, elem, lane);  // gap
  CHECK(nv == nullptr);
  nv = cbA->FindNamedVarAt(80, elem, lane);
  CHECK(nv && nv->name == "last" && elem == 0 && lane == 0);
  nv = cbA->FindNamedVarAt(84, elem, lane);  // past end
  CHECK(nv == nullptr);

  // 3. Top-level unary negation paren cleanup: r0.w = -v_pos.y;
  dxbc::DecodedShader shader;
  shader.stage = dxbc::ShaderStage::Pixel;
  shader.major = 5; shader.minor = 0; shader.tempCount = 1;
  dxbc::Phase phase;
  phase.tempCount = 1;
  dxbc::Instruction movNeg;
  movNeg.opcode = dxbc::Opcode::Mov; movNeg.numOperands = 2;
  movNeg.operands[0].type = dxbc::OperandType::Temp;
  movNeg.operands[0].numComponents = 4;
  movNeg.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  movNeg.operands[0].writeMask = 8;
  movNeg.operands[0].indexDims = 1; movNeg.operands[0].indices[0].imm = 0;
  movNeg.operands[1].type = dxbc::OperandType::Input;
  movNeg.operands[1].numComponents = 4;
  movNeg.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  movNeg.operands[1].swizzle[0] = 1;
  movNeg.operands[1].modifier = dxbc::OperandModifier::Neg;
  movNeg.operands[1].indexDims = 1; movNeg.operands[1].indices[0].imm = 0;
  phase.insts.push_back(movNeg);
  shader.phases.push_back(phase);
  std::vector<dxbc::SignatureElement> isgn;
  dxbc::SignatureElement sp;
  sp.semanticName = "SV_Position"; sp.systemValue = dxbc::SystemValue::Position;
  sp.componentType = dxbc::RegisterComponentType::Float32; sp.reg = 0; sp.mask = 0xF;
  isgn.push_back(sp);
  analysis::ShaderLayout emptyLayout;
  const auto sigs = analysis::BuildSignatureLayout(shader, isgn, {}, {}, Mode::Readable, &emptyLayout);
  const auto types = analysis::AnalyzeTypes(shader, emptyLayout, sigs, Mode::Readable);
  dxbc::IfceInfo ifce; dxbc::DebugInfo dbg; Options opts; opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(shader, emptyLayout, sigs, types, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("r0.w = -v_pos.y;") != std::string::npos);
}

void TestWave5BroadcastCoordParenAndRdef() {
  using namespace dxbc2hlsl;
  // 1. StoreUavTyped on RWTexture2D with broadcast 0u must emit uint2(0u, 0u)
  dxbc::DecodedShader cs;
  cs.stage = dxbc::ShaderStage::Compute;
  cs.major = 5; cs.minor = 0; cs.tempCount = 1;
  cs.threadGroupSize[0] = cs.threadGroupSize[1] = cs.threadGroupSize[2] = 1;
  dxbc::Phase cph; cph.tempCount = 1;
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
  dxbc::ReflectionInfo emptyRdef;
  const auto cLayout = analysis::BuildShaderLayout(cs, emptyRdef);
  analysis::SignatureLayout emptySigs;
  const auto cTypes = analysis::AnalyzeTypes(cs, cLayout, emptySigs, Mode::Readable);
  dxbc::IfceInfo ifce; dxbc::DebugInfo dbg; Options opts; opts.mode = Mode::Readable;
  std::string hlsl, err;
  CHECK(emit::EmitHlsl(cs, cLayout, emptySigs, cTypes, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("u0[uint2(0u, 0u)]") != std::string::npos);

  // 2. mad((-r0.x), ...) -> mad(-r0.x, ...)
  dxbc::DecodedShader ps;
  ps.stage = dxbc::ShaderStage::Pixel;
  ps.major = 5; ps.minor = 0; ps.tempCount = 1;
  dxbc::Phase pph; pph.tempCount = 1;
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
  mad.opcode = dxbc::Opcode::Mad; mad.numOperands = 4;
  mad.operands[0].type = dxbc::OperandType::Output;
  mad.operands[0].numComponents = 4;
  mad.operands[0].selMode = dxbc::OperandSelectionMode::Mask;
  mad.operands[0].writeMask = 1;
  mad.operands[0].indexDims = 1; mad.operands[0].indices[0].imm = 0;
  mad.operands[1].type = dxbc::OperandType::Input;
  mad.operands[1].numComponents = 4;
  mad.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  mad.operands[1].swizzle[0] = 0;
  mad.operands[1].modifier = dxbc::OperandModifier::Neg;
  mad.operands[1].indexDims = 1; mad.operands[1].indices[0].imm = 0;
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
  dxbc::ReflectionInfo rdef; rdef.valid = true;
  dxbc::ReflectionCBuffer cb; cb.name = "Partial"; cb.sizeInBytes = 32;
  dxbc::ReflectionVar vf; vf.name = "mScale"; vf.startOffset = 0; vf.size = 4;
  vf.type.varClass = dxbc::ShaderVarClass::Scalar;
  vf.type.varType = dxbc::ShaderVarType::Float;
  vf.type.rows = 1; vf.type.cols = 1;
  dxbc::ReflectionVar vf2; vf2.name = "mBias"; vf2.startOffset = 4; vf2.size = 4;
  vf2.type.varClass = dxbc::ShaderVarClass::Scalar;
  vf2.type.varType = dxbc::ShaderVarType::Float;
  vf2.type.rows = 1; vf2.type.cols = 1;
  dxbc::ReflectionVar vd; vd.name = "mUnusedDbl"; vd.startOffset = 16; vd.size = 8;
  vd.type.varClass = dxbc::ShaderVarClass::Scalar;
  vd.type.varType = dxbc::ShaderVarType::Double;
  vd.type.rows = 1; vd.type.cols = 1;
  cb.vars = {vf, vf2, vd};
  rdef.cbuffers.push_back(cb);
  dxbc::ReflectionResource rr; rr.name = "Partial";
  rr.type = dxbc::ShaderInputType::CBuffer; rr.bindPoint = 0; rr.cbufferIndex = 0;
  rdef.resources.push_back(rr);

  std::vector<dxbc::SignatureElement> isgn, osgn;
  dxbc::SignatureElement sp;
  sp.semanticName = "SV_Position"; sp.systemValue = dxbc::SystemValue::Position;
  sp.componentType = dxbc::RegisterComponentType::Float32; sp.reg = 0; sp.mask = 0xF;
  isgn.push_back(sp);
  dxbc::SignatureElement so;
  so.semanticName = "SV_Target"; so.systemValue = dxbc::SystemValue::Target;
  so.componentType = dxbc::RegisterComponentType::Float32; so.reg = 0; so.mask = 0xF;
  osgn.push_back(so);

  const auto pLayout = analysis::BuildShaderLayout(ps, rdef);
  CHECK(pLayout.FindCBuffer(0) != nullptr && pLayout.FindCBuffer(0)->canUseNamedMembers);
  const auto pSigs = analysis::BuildSignatureLayout(ps, isgn, osgn, {}, Mode::Readable, &pLayout);
  const auto pTypes = analysis::AnalyzeTypes(ps, pLayout, pSigs, Mode::Readable);
  CHECK(emit::EmitHlsl(ps, pLayout, pSigs, pTypes, ifce, dbg, opts, hlsl, err));
  CHECK(hlsl.find("mad(-v_pos.x, mScale, mBias)") != std::string::npos);
}

void TestWave6InstructionCollapses() {
  using namespace dxbc2hlsl;
  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false, uint8_t s0 = 0, uint8_t s1 = 1, uint8_t s2 = 2, uint8_t s3 = 3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp;
    op.numComponents = 4;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Swizzle;
      op.swizzle[0] = s0; op.swizzle[1] = s1; op.swizzle[2] = s2; op.swizzle[3] = s3;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask;
      op.writeMask = mask;
    }
    return op;
  };
  auto makeTempS1 = [&](uint32_t reg, uint8_t lane) {
    auto op = makeTemp(reg, 0, true, lane, lane, lane, lane);
    op.selMode = dxbc::OperandSelectionMode::Select1;
    return op;
  };
  auto makeCb = [](uint32_t row, uint8_t s0 = 0, uint8_t s1 = 1, uint8_t s2 = 2, uint8_t s3 = 3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::ConstantBuffer;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.swizzle[0] = s0; op.swizzle[1] = s1; op.swizzle[2] = s2; op.swizzle[3] = s3;
    op.indexDims = 2;
    op.indices[0].imm = 0;
    op.indices[1].imm = row;
    return op;
  };
  auto makeImm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };
  auto makeOut = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Output;
    op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Mask;
    op.writeMask = mask;
    op.indexDims = 1;
    op.indices[0].imm = reg;
    return op;
  };
  auto emitFrom = [&](const std::vector<dxbc::Instruction>& insts, Mode mode,
                      uint32_t numOuts = 1, uint32_t numTemps = 8) {
    dxbc::DecodedShader sh;
    sh.stage = dxbc::ShaderStage::Pixel;
    sh.major = 5; sh.minor = 0; sh.tempCount = numTemps;
    dxbc::Phase ph; ph.tempCount = numTemps;
    dxbc::Declaration dcb;
    dcb.opcode = dxbc::Opcode::DclConstantBuffer; dcb.cbVec4Size = 8; dcb.numOperands = 1;
    dcb.operands[0].type = dxbc::OperandType::ConstantBuffer;
    dcb.operands[0].indexDims = 2; dcb.operands[0].indices[0].imm = 0; dcb.operands[0].indices[1].imm = 8;
    ph.decls.push_back(dcb);
    ph.insts = insts;
    sh.phases.push_back(ph);
    std::vector<dxbc::SignatureElement> osgn;
    for (uint32_t i = 0; i < numOuts; ++i) {
      dxbc::SignatureElement so;
      so.semanticName = "SV_Target"; so.semanticIndex = i;
      so.systemValue = dxbc::SystemValue::Target;
      so.componentType = dxbc::RegisterComponentType::Float32;
      so.reg = i; so.mask = 0xF;
      osgn.push_back(so);
    }
    dxbc::ReflectionInfo rdef;
    const auto layout = analysis::BuildShaderLayout(sh, rdef);
    const auto sigs = analysis::BuildSignatureLayout(sh, {}, osgn, {}, mode, &layout);
    const auto types = analysis::AnalyzeTypes(sh, layout, sigs, mode);
    dxbc::IfceInfo ifce; dxbc::DebugInfo dbg; Options opts; opts.mode = mode;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(sh, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    return hlsl;
  };

  // 1. Saturate (in-place max -> min)
  {
    dxbc::Instruction mx; mx.opcode = dxbc::Opcode::Max; mx.numOperands = 3;
    mx.operands[0] = makeTemp(0, 1); mx.operands[1] = makeCb(0, 0, 0, 0, 0); mx.operands[2] = makeImm(0u);
    dxbc::Instruction mn; mn.opcode = dxbc::Opcode::Min; mn.numOperands = 3;
    mn.operands[0] = makeOut(0, 1); mn.operands[1] = makeTempS1(0, 0); mn.operands[2] = makeImm(0x3F800000u);
    const auto h = emitFrom({mx, mn}, Mode::Readable);
    CHECK(h.find("saturate(cb0[0].x)") != std::string::npos);
    // Negative test: Mode::Exact must NOT collapse
    const auto hex = emitFrom({mx, mn}, Mode::Exact);
    CHECK(hex.find("saturate(") == std::string::npos);
  }
  // 2. Negative test: max(min(x, 1.0), 0.0) must NOT collapse to saturate!
  {
    dxbc::Instruction mn; mn.opcode = dxbc::Opcode::Min; mn.numOperands = 3;
    mn.operands[0] = makeTemp(0, 1); mn.operands[1] = makeCb(0, 0, 0, 0, 0); mn.operands[2] = makeImm(0x3F800000u);
    dxbc::Instruction mx; mx.opcode = dxbc::Opcode::Max; mx.numOperands = 3;
    mx.operands[0] = makeOut(0, 1); mx.operands[1] = makeTempS1(0, 0); mx.operands[2] = makeImm(0u);
    const auto h = emitFrom({mn, mx}, Mode::Readable);
    CHECK(h.find("saturate(") == std::string::npos && h.find("clamp(") == std::string::npos);
  }
  // 3. Clamp
  {
    dxbc::Instruction mx; mx.opcode = dxbc::Opcode::Max; mx.numOperands = 3;
    mx.operands[0] = makeTemp(0, 15); mx.operands[1] = makeCb(0); mx.operands[2] = makeCb(1);
    dxbc::Instruction mn; mn.opcode = dxbc::Opcode::Min; mn.numOperands = 3;
    mn.operands[0] = makeOut(0, 15); mn.operands[1] = makeTemp(0, 0, true); mn.operands[2] = makeCb(2);
    const auto h = emitFrom({mx, mn}, Mode::Readable);
    CHECK(h.find("clamp(cb0[0].xyzw, cb0[1].xyzw, cb0[2].xyzw)") != std::string::npos);
  }
  // 4. Pow
  {
    dxbc::Instruction lg; lg.opcode = dxbc::Opcode::Log; lg.numOperands = 2;
    lg.operands[0] = makeTemp(0, 7); lg.operands[1] = makeCb(0);
    dxbc::Instruction ml; ml.opcode = dxbc::Opcode::Mul; ml.numOperands = 3;
    ml.operands[0] = makeTemp(0, 7); ml.operands[1] = makeTemp(0, 0, true); ml.operands[2] = makeCb(1);
    dxbc::Instruction ex; ex.opcode = dxbc::Opcode::Exp; ex.numOperands = 2;
    ex.operands[0] = makeOut(0, 7); ex.operands[1] = makeTemp(0, 0, true);
    const auto h = emitFrom({lg, ml, ex}, Mode::Readable);
    CHECK(h.find("pow(cb0[0].xyz, cb0[1].xyz)") != std::string::npos);
  }
  // 5. Lerp
  {
    dxbc::Instruction ad; ad.opcode = dxbc::Opcode::Add; ad.numOperands = 3;
    ad.operands[0] = makeTemp(0, 15);
    ad.operands[1] = makeCb(0); ad.operands[1].modifier = dxbc::OperandModifier::Neg;
    ad.operands[2] = makeCb(1);
    dxbc::Instruction md; md.opcode = dxbc::Opcode::Mad; md.numOperands = 4;
    md.operands[0] = makeOut(0, 15);
    md.operands[1] = makeCb(2, 0, 0, 0, 0);
    md.operands[2] = makeTemp(0, 0, true);
    md.operands[3] = makeCb(0);
    const auto h = emitFrom({ad, md}, Mode::Readable);
    CHECK(h.find("lerp(cb0[0].xyzw, cb0[1].xyzw, cb0[2].xxxx)") != std::string::npos);
  }
  // 6. Negative test: lerp where c comes from Mul (MadNeedsPrecise) must NOT collapse
  {
    dxbc::Instruction mulA; mulA.opcode = dxbc::Opcode::Mul; mulA.numOperands = 3;
    mulA.operands[0] = makeTemp(1, 1); mulA.operands[1] = makeCb(0, 0, 0, 0, 0); mulA.operands[2] = makeCb(1, 0, 0, 0, 0);
    dxbc::Instruction ad; ad.opcode = dxbc::Opcode::Add; ad.numOperands = 3;
    ad.operands[0] = makeTemp(0, 1);
    ad.operands[1] = makeTempS1(1, 0); ad.operands[1].modifier = dxbc::OperandModifier::Neg;
    ad.operands[2] = makeCb(2, 0, 0, 0, 0);
    dxbc::Instruction md; md.opcode = dxbc::Opcode::Mad; md.numOperands = 4;
    md.operands[0] = makeOut(0, 1);
    md.operands[1] = makeCb(3, 0, 0, 0, 0);
    md.operands[2] = makeTempS1(0, 0);
    md.operands[3] = makeTempS1(1, 0);
    const auto h = emitFrom({mulA, ad, md}, Mode::Readable);
    CHECK(h.find("lerp(") == std::string::npos);
  }
  // 7. Length & Distance
  {
    dxbc::Instruction dp; dp.opcode = dxbc::Opcode::Dp3; dp.numOperands = 3;
    dp.operands[0] = makeTemp(0, 1); dp.operands[1] = makeCb(0); dp.operands[2] = makeCb(0);
    dxbc::Instruction sq; sq.opcode = dxbc::Opcode::Sqrt; sq.numOperands = 2;
    sq.operands[0] = makeOut(0, 1); sq.operands[1] = makeTempS1(0, 0);
    const auto h = emitFrom({dp, sq}, Mode::Readable);
    CHECK(h.find("length(cb0[0].xyz)") != std::string::npos);

    dxbc::Instruction ad; ad.opcode = dxbc::Opcode::Add; ad.numOperands = 3;
    ad.operands[0] = makeTemp(1, 7); ad.operands[1] = makeCb(0);
    ad.operands[2] = makeCb(1); ad.operands[2].modifier = dxbc::OperandModifier::Neg;
    dp.operands[1] = makeTemp(1, 0, true); dp.operands[2] = makeTemp(1, 0, true);
    const auto hd = emitFrom({ad, dp, sq}, Mode::Readable);
    CHECK(hd.find("distance(cb0[0].xyz, cb0[1].xyz)") != std::string::npos);
  }
  // 8. Normalize
  {
    dxbc::Instruction dp; dp.opcode = dxbc::Opcode::Dp3; dp.numOperands = 3;
    dp.operands[0] = makeTemp(0, 1); dp.operands[1] = makeCb(0); dp.operands[2] = makeCb(0);
    dxbc::Instruction rq; rq.opcode = dxbc::Opcode::Rsq; rq.numOperands = 2;
    rq.operands[0] = makeTemp(0, 1); rq.operands[1] = makeTempS1(0, 0);
    dxbc::Instruction ml; ml.opcode = dxbc::Opcode::Mul; ml.numOperands = 3;
    ml.operands[0] = makeOut(0, 7); ml.operands[1] = makeTempS1(0, 0); ml.operands[2] = makeCb(0);
    const auto h = emitFrom({dp, rq, ml}, Mode::Readable);
    CHECK(h.find("normalize(cb0[0].xyz)") != std::string::npos);
  }
  // 9. Step
  {
    dxbc::Instruction ge; ge.opcode = dxbc::Opcode::Ge; ge.numOperands = 3;
    ge.operands[0] = makeTemp(0, 15); ge.operands[1] = makeCb(1); ge.operands[2] = makeCb(0);
    dxbc::Instruction an; an.opcode = dxbc::Opcode::And; an.numOperands = 3;
    an.operands[0] = makeOut(0, 15); an.operands[1] = makeTemp(0, 0, true); an.operands[2] = makeImm(0x3F800000u);
    const auto h = emitFrom({ge, an}, Mode::Readable);
    CHECK(h.find("step(cb0[0].xyzw, cb0[1].xyzw)") != std::string::npos);
  }
  // 10. Smoothstep (7-op FXC pattern)
  {
    dxbc::Instruction i0; i0.opcode = dxbc::Opcode::Add; i0.numOperands = 3;
    i0.operands[0] = makeTemp(0, 15); i0.operands[1] = makeCb(0); i0.operands[1].modifier = dxbc::OperandModifier::Neg; i0.operands[2] = makeCb(1);
    dxbc::Instruction i1; i1.opcode = dxbc::Opcode::Div; i1.numOperands = 3;
    i1.operands[0] = makeTemp(0, 15); i1.operands[1] = makeImm(0x3F800000u); i1.operands[2] = makeTemp(0, 0, true);
    dxbc::Instruction i2; i2.opcode = dxbc::Opcode::Add; i2.numOperands = 3;
    i2.operands[0] = makeTemp(1, 15); i2.operands[1] = makeCb(0); i2.operands[1].modifier = dxbc::OperandModifier::Neg; i2.operands[2] = makeCb(2);
    dxbc::Instruction i3; i3.opcode = dxbc::Opcode::Mul; i3.saturate = true; i3.numOperands = 3;
    i3.operands[0] = makeTemp(0, 15); i3.operands[1] = makeTemp(0, 0, true); i3.operands[2] = makeTemp(1, 0, true);
    dxbc::Instruction i4; i4.opcode = dxbc::Opcode::Mad; i4.numOperands = 4;
    i4.operands[0] = makeTemp(1, 15); i4.operands[1] = makeTemp(0, 0, true); i4.operands[2] = makeImm(0xC0000000u); i4.operands[3] = makeImm(0x40400000u);
    dxbc::Instruction i5; i5.opcode = dxbc::Opcode::Mul; i5.numOperands = 3;
    i5.operands[0] = makeTemp(0, 15); i5.operands[1] = makeTemp(0, 0, true); i5.operands[2] = makeTemp(0, 0, true);
    dxbc::Instruction i6; i6.opcode = dxbc::Opcode::Mul; i6.numOperands = 3;
    i6.operands[0] = makeOut(0, 15); i6.operands[1] = makeTemp(0, 0, true); i6.operands[2] = makeTemp(1, 0, true);
    const auto h = emitFrom({i0, i1, i2, i3, i4, i5, i6}, Mode::Readable);
    CHECK(h.find("smoothstep(cb0[0].xyzw, cb0[1].xyzw, cb0[2].xyzw)") != std::string::npos);
  }
  // 11. Negative test: intermediate with extra live use must NOT collapse
  {
    dxbc::Instruction mx; mx.opcode = dxbc::Opcode::Max; mx.numOperands = 3;
    mx.operands[0] = makeTemp(0, 1); mx.operands[1] = makeCb(0, 0, 0, 0, 0); mx.operands[2] = makeImm(0u);
    dxbc::Instruction live; live.opcode = dxbc::Opcode::Mov; live.numOperands = 2;
    live.operands[0] = makeOut(1, 1); live.operands[1] = makeTempS1(0, 0);
    dxbc::Instruction mn; mn.opcode = dxbc::Opcode::Min; mn.numOperands = 3;
    mn.operands[0] = makeOut(0, 1); mn.operands[1] = makeTempS1(0, 0); mn.operands[2] = makeImm(0x3F800000u);
    const auto h = emitFrom({mx, live, mn}, Mode::Readable, 2);
    CHECK(h.find("saturate(") == std::string::npos);
  }
}

void TestWave7MovAbsOnUintTemp() {
  using namespace dxbc2hlsl;
  dxbc::DecodedShader cs;
  cs.stage = dxbc::ShaderStage::Compute;
  cs.major = 5; cs.minor = 0; cs.tempCount = 2;
  cs.threadGroupSize[0] = cs.threadGroupSize[1] = cs.threadGroupSize[2] = 1;
  dxbc::Phase ph; ph.tempCount = 2;
  dxbc::Declaration du;
  du.opcode = dxbc::Opcode::DclUavRaw;
  du.resourceDim = dxbc::ResourceDim::RawBuffer;
  du.numOperands = 1;
  du.operands[0].type = dxbc::OperandType::UnorderedAccessView;
  du.operands[0].indexDims = 1;
  du.operands[0].indices[0].imm = 0;
  ph.decls.push_back(du);

  // ld_raw r0.x, 0, u0
  dxbc::Instruction ld; ld.opcode = dxbc::Opcode::LdRaw; ld.numOperands = 3;
  ld.operands[0].type = dxbc::OperandType::Temp; ld.operands[0].numComponents = 4;
  ld.operands[0].selMode = dxbc::OperandSelectionMode::Mask; ld.operands[0].writeMask = 1;
  ld.operands[0].indexDims = 1; ld.operands[0].indices[0].imm = 0;
  ld.operands[1].type = dxbc::OperandType::Immediate32; ld.operands[1].numComponents = 4;
  ld.operands[1].selMode = dxbc::OperandSelectionMode::Swizzle;
  ld.operands[2] = du.operands[0];
  ld.operands[2].numComponents = 4; ld.operands[2].selMode = dxbc::OperandSelectionMode::Swizzle;
  ph.insts.push_back(ld);

  // mov r1.x, |r0.x|  (Abs modifier on raw uint temp MUST emit abs(asfloat(...)))
  dxbc::Instruction mv; mv.opcode = dxbc::Opcode::Mov; mv.numOperands = 2;
  mv.operands[0] = ld.operands[0]; mv.operands[0].indices[0].imm = 1;
  mv.operands[1] = ld.operands[0]; mv.operands[1].selMode = dxbc::OperandSelectionMode::Select1;
  mv.operands[1].modifier = dxbc::OperandModifier::Abs;
  ph.insts.push_back(mv);

  // store_raw u0.x, 4, r1.x
  dxbc::Instruction st; st.opcode = dxbc::Opcode::StoreRaw; st.numOperands = 3;
  st.operands[0] = du.operands[0]; st.operands[0].selMode = dxbc::OperandSelectionMode::Mask; st.operands[0].writeMask = 1;
  st.operands[1] = ld.operands[1]; st.operands[1].imm32[0] = 4;
  st.operands[2] = mv.operands[0]; st.operands[2].selMode = dxbc::OperandSelectionMode::Select1;
  ph.insts.push_back(st);

  cs.phases.push_back(ph);
  dxbc::ReflectionInfo rdef;
  const auto layout = analysis::BuildShaderLayout(cs, rdef);
  analysis::SignatureLayout sigs;
  dxbc::IfceInfo ifce; dxbc::DebugInfo dbg; std::string hlsl, err;
  for (Mode m : {Mode::Readable, Mode::Exact}) {
    const auto types = analysis::AnalyzeTypes(cs, layout, sigs, m);
    Options opts; opts.mode = m;
    CHECK(emit::EmitHlsl(cs, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    CHECK(hlsl.find("abs(asfloat(") != std::string::npos);
  }
}

void TestWave8ExtraCollapsesIfAndRdefComments() {
  using namespace dxbc2hlsl;
  auto makeTemp = [](uint32_t reg, uint8_t mask, bool isSrc = false,
                     uint8_t s0 = 0, uint8_t s1 = 1, uint8_t s2 = 2, uint8_t s3 = 3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Temp; op.numComponents = 4;
    op.indexDims = 1; op.indices[0].imm = reg;
    if (isSrc) {
      op.selMode = dxbc::OperandSelectionMode::Swizzle;
      op.swizzle[0] = s0; op.swizzle[1] = s1; op.swizzle[2] = s2; op.swizzle[3] = s3;
    } else {
      op.selMode = dxbc::OperandSelectionMode::Mask; op.writeMask = mask;
    }
    return op;
  };
  auto makeTempS1 = [&](uint32_t reg, uint8_t lane) {
    auto op = makeTemp(reg, 0, true, lane, lane, lane, lane);
    op.selMode = dxbc::OperandSelectionMode::Select1;
    return op;
  };
  auto makeCb = [](uint32_t row, uint8_t s0 = 0, uint8_t s1 = 1, uint8_t s2 = 2, uint8_t s3 = 3) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::ConstantBuffer; op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.swizzle[0] = s0; op.swizzle[1] = s1; op.swizzle[2] = s2; op.swizzle[3] = s3;
    op.indexDims = 2; op.indices[0].imm = 0; op.indices[1].imm = row;
    return op;
  };
  auto makeImm = [](uint32_t bits) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Immediate32; op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Swizzle;
    op.imm32[0] = op.imm32[1] = op.imm32[2] = op.imm32[3] = bits;
    return op;
  };
  auto makeOut = [](uint32_t reg, uint8_t mask) {
    dxbc::Operand op;
    op.type = dxbc::OperandType::Output; op.numComponents = 4;
    op.selMode = dxbc::OperandSelectionMode::Mask; op.writeMask = mask;
    op.indexDims = 1; op.indices[0].imm = reg;
    return op;
  };
  auto emitFrom = [&](const std::vector<dxbc::Instruction>& insts,
                      const dxbc::ReflectionInfo* rdefPtr = nullptr) {
    dxbc::DecodedShader sh;
    sh.stage = dxbc::ShaderStage::Pixel;
    sh.major = 5; sh.minor = 0; sh.tempCount = 6;
    dxbc::Phase ph; ph.tempCount = 6;
    dxbc::Declaration dcb;
    dcb.opcode = dxbc::Opcode::DclConstantBuffer; dcb.cbVec4Size = 8; dcb.numOperands = 1;
    dcb.operands[0].type = dxbc::OperandType::ConstantBuffer;
    dcb.operands[0].indexDims = 2; dcb.operands[0].indices[0].imm = 0; dcb.operands[0].indices[1].imm = 8;
    ph.decls.push_back(dcb);
    ph.insts = insts;
    sh.phases.push_back(ph);
    std::vector<dxbc::SignatureElement> osgn;
    dxbc::SignatureElement so;
    so.semanticName = "SV_Target"; so.systemValue = dxbc::SystemValue::Target;
    so.componentType = dxbc::RegisterComponentType::Float32; so.reg = 0; so.mask = 0xF;
    osgn.push_back(so);
    dxbc::ReflectionInfo emptyRdef;
    const auto layout = analysis::BuildShaderLayout(sh, rdefPtr ? *rdefPtr : emptyRdef);
    const auto sigs = analysis::BuildSignatureLayout(sh, {}, osgn, {}, Mode::Readable, &layout);
    const auto types = analysis::AnalyzeTypes(sh, layout, sigs, Mode::Readable);
    dxbc::IfceInfo ifce; dxbc::DebugInfo dbg; Options opts; opts.mode = Mode::Readable;
    std::string hlsl, err;
    CHECK(emit::EmitHlsl(sh, layout, sigs, types, ifce, dbg, opts, hlsl, err));
    return hlsl;
  };

  // 1. In-place pow: mov r0.w, cb0[0].w; log r0.w, r0.w; mul r0.w, r0.w, cb0[1].x; exp o0.w, r0.w
  {
    dxbc::Instruction mv; mv.opcode = dxbc::Opcode::Mov; mv.numOperands = 2;
    mv.operands[0] = makeTemp(0, 8); mv.operands[1] = makeCb(0, 3, 3, 3, 3);
    dxbc::Instruction lg; lg.opcode = dxbc::Opcode::Log; lg.numOperands = 2;
    lg.operands[0] = makeTemp(0, 8); lg.operands[1] = makeTempS1(0, 3);
    dxbc::Instruction ml; ml.opcode = dxbc::Opcode::Mul; ml.numOperands = 3;
    ml.operands[0] = makeTemp(0, 8); ml.operands[1] = makeTempS1(0, 3); ml.operands[2] = makeCb(1, 0, 0, 0, 0);
    dxbc::Instruction ex; ex.opcode = dxbc::Opcode::Exp; ex.numOperands = 2;
    ex.operands[0] = makeOut(0, 8); ex.operands[1] = makeTempS1(0, 3);
    CHECK(emitFrom({mv, lg, ml, ex}).find("pow(r0.w, cb0[1].x)") != std::string::npos);
  }
  // 2. Cross is intentionally NOT collapsed (preserves exact mul->mad [precise] rounding)
  {
    dxbc::Instruction ml; ml.opcode = dxbc::Opcode::Mul; ml.numOperands = 3;
    ml.operands[0] = makeTemp(0, 7);
    ml.operands[1] = makeCb(0, 2, 0, 1, 0);
    ml.operands[2] = makeCb(1, 1, 2, 0, 0);
    dxbc::Instruction md; md.opcode = dxbc::Opcode::Mad; md.numOperands = 4;
    md.operands[0] = makeOut(0, 7);
    md.operands[1] = makeCb(0, 1, 2, 0, 0);
    md.operands[2] = makeCb(1, 2, 0, 1, 0);
    md.operands[3] = makeTemp(0, 0, true); md.operands[3].modifier = dxbc::OperandModifier::Neg;
    CHECK(emitFrom({ml, md}).find("cross(") == std::string::npos);
  }
  // 3. Reflect: dp3 r0.x, i, n; add r0.x, r0.x, r0.x; mad o0.xyz, n, -r0.x, i
  {
    dxbc::Instruction dp; dp.opcode = dxbc::Opcode::Dp3; dp.numOperands = 3;
    dp.operands[0] = makeTemp(0, 1); dp.operands[1] = makeCb(0); dp.operands[2] = makeCb(1);
    dxbc::Instruction ad; ad.opcode = dxbc::Opcode::Add; ad.numOperands = 3;
    ad.operands[0] = makeTemp(0, 1); ad.operands[1] = makeTempS1(0, 0); ad.operands[2] = makeTempS1(0, 0);
    dxbc::Instruction md; md.opcode = dxbc::Opcode::Mad; md.numOperands = 4;
    md.operands[0] = makeOut(0, 7); md.operands[1] = makeCb(1);
    md.operands[2] = makeTempS1(0, 0); md.operands[2].modifier = dxbc::OperandModifier::Neg;
    md.operands[3] = makeCb(0);
    CHECK(emitFrom({dp, ad, md}).find("reflect(cb0[0].xyz, cb0[1].xyz)") != std::string::npos);
  }
  // 4. Sign: lt r0, 0, x; lt r1, x, 0; iadd r0, -r0, r1; itof o0, r0
  {
    dxbc::Instruction l0; l0.opcode = dxbc::Opcode::Lt; l0.numOperands = 3;
    l0.operands[0] = makeTemp(0, 15); l0.operands[1] = makeImm(0u); l0.operands[2] = makeCb(0);
    dxbc::Instruction l1; l1.opcode = dxbc::Opcode::Lt; l1.numOperands = 3;
    l1.operands[0] = makeTemp(1, 15); l1.operands[1] = makeCb(0); l1.operands[2] = makeImm(0u);
    dxbc::Instruction ia; ia.opcode = dxbc::Opcode::IAdd; ia.numOperands = 3;
    ia.operands[0] = makeTemp(0, 15);
    ia.operands[1] = makeTemp(0, 0, true); ia.operands[1].modifier = dxbc::OperandModifier::Neg;
    ia.operands[2] = makeTemp(1, 0, true);
    dxbc::Instruction it; it.opcode = dxbc::Opcode::ItoF; it.numOperands = 2;
    it.operands[0] = makeOut(0, 15); it.operands[1] = makeTemp(0, 0, true);
    CHECK(emitFrom({l0, l1, ia, it}).find("sign(cb0[0].xyzw)") != std::string::npos);
  }
  // 5. Exp & Log
  {
    dxbc::Instruction ml; ml.opcode = dxbc::Opcode::Mul; ml.numOperands = 3;
    ml.operands[0] = makeTemp(0, 15); ml.operands[1] = makeCb(0); ml.operands[2] = makeImm(0x3FB8AA3Bu);
    dxbc::Instruction ex; ex.opcode = dxbc::Opcode::Exp; ex.numOperands = 2;
    ex.operands[0] = makeOut(0, 15); ex.operands[1] = makeTemp(0, 0, true);
    CHECK(emitFrom({ml, ex}).find("exp(cb0[0].xyzw)") != std::string::npos);

    dxbc::Instruction lg; lg.opcode = dxbc::Opcode::Log; lg.numOperands = 2;
    lg.operands[0] = makeTemp(0, 15); lg.operands[1] = makeCb(0);
    dxbc::Instruction m2; m2.opcode = dxbc::Opcode::Mul; m2.numOperands = 3;
    m2.operands[0] = makeOut(0, 15); m2.operands[1] = makeTemp(0, 0, true); m2.operands[2] = makeImm(0x3F317218u);
    CHECK(emitFrom({lg, m2}).find("log(cb0[0].xyzw)") != std::string::npos);
  }
  // 6. Faceforward
  {
    dxbc::Instruction dp; dp.opcode = dxbc::Opcode::Dp3; dp.numOperands = 3;
    dp.operands[0] = makeTemp(0, 1); dp.operands[1] = makeCb(1); dp.operands[2] = makeCb(2);
    dxbc::Instruction ge; ge.opcode = dxbc::Opcode::Ge; ge.numOperands = 3;
    ge.operands[0] = makeTemp(0, 1); ge.operands[1] = makeTempS1(0, 0); ge.operands[2] = makeImm(0u);
    dxbc::Instruction mc; mc.opcode = dxbc::Opcode::MovC; mc.numOperands = 4;
    mc.operands[0] = makeOut(0, 7); mc.operands[1] = makeTempS1(0, 0);
    mc.operands[2] = makeCb(0); mc.operands[2].modifier = dxbc::OperandModifier::Neg;
    mc.operands[3] = makeCb(0);
    CHECK(emitFrom({dp, ge, mc}).find("faceforward(cb0[0].xyz, cb0[1].xyz, cb0[2].xyz)") != std::string::npos);
  }
  // 7. Nested if (a) { if (b) { ... } } -> if (a && b) { ... }
  {
    dxbc::Instruction i0; i0.opcode = dxbc::Opcode::If; i0.testNonZero = true; i0.numOperands = 1; i0.operands[0] = makeCb(0, 0, 0, 0, 0);
    dxbc::Instruction i1; i1.opcode = dxbc::Opcode::If; i1.testNonZero = true; i1.numOperands = 1; i1.operands[0] = makeCb(1, 0, 0, 0, 0);
    dxbc::Instruction mv; mv.opcode = dxbc::Opcode::Mov; mv.numOperands = 2; mv.operands[0] = makeOut(0, 1); mv.operands[1] = makeImm(0x3F800000u);
    dxbc::Instruction e1; e1.opcode = dxbc::Opcode::EndIf;
    dxbc::Instruction e0; e0.opcode = dxbc::Opcode::EndIf;
    CHECK(emitFrom({i0, i1, mv, e1, e0}).find("&&") != std::string::npos);

    // Negative: inner else prevents merge
    dxbc::Instruction es; es.opcode = dxbc::Opcode::Else;
    dxbc::Instruction mv2 = mv; mv2.operands[1] = makeImm(0u);
    CHECK(emitFrom({i0, i1, mv, es, mv2, e1, e0}).find("&&") == std::string::npos);
  }
  // 8. Raw dynamically-indexed cbuffer emits // RDEF layout comment
  {
    dxbc::ReflectionInfo rdef; rdef.valid = true;
    dxbc::ReflectionCBuffer cb; cb.name = "DynCB"; cb.sizeInBytes = 32;
    dxbc::ReflectionVar v; v.name = "mTable"; v.startOffset = 0; v.size = 32;
    v.type.varClass = dxbc::ShaderVarClass::Vector; v.type.varType = dxbc::ShaderVarType::Float;
    v.type.rows = 1; v.type.cols = 4; v.type.elements = 2;
    cb.vars.push_back(v);
    rdef.cbuffers.push_back(cb);
    dxbc::ReflectionResource rr; rr.name = "DynCB";
    rr.type = dxbc::ShaderInputType::CBuffer; rr.bindPoint = 0; rr.cbufferIndex = 0;
    rdef.resources.push_back(rr);
    // Force raw fallback via unreadable offset (no matching var at c3)
    dxbc::Instruction mv; mv.opcode = dxbc::Opcode::Mov; mv.numOperands = 2;
    mv.operands[0] = makeOut(0, 15); mv.operands[1] = makeCb(3);
    CHECK(emitFrom({mv}, &rdef).find("// RDEF layout (DynCB):") != std::string::npos);
  }
  // 9. Mixed-bank immediate mov must NOT emit subnormal asfloatbits(0x1u)
  {
    dxbc::Instruction mv; mv.opcode = dxbc::Opcode::Mov; mv.numOperands = 2;
    mv.operands[0] = makeTemp(0, 7);
    mv.operands[1].type = dxbc::OperandType::Immediate32;
    mv.operands[1].numComponents = 4;
    mv.operands[1].selMode = dxbc::OperandSelectionMode::Swizzle;
    mv.operands[1].imm32[0] = 0u;
    mv.operands[1].imm32[1] = 0u;
    mv.operands[1].imm32[2] = 1u;
    dxbc::Instruction addF; addF.opcode = dxbc::Opcode::Add; addF.numOperands = 3;
    addF.operands[0] = makeOut(0, 3);
    addF.operands[1] = makeTemp(0, 0, true, 0, 1, 0, 0);
    addF.operands[2] = makeCb(0, 0, 1, 0, 0);
    dxbc::Instruction iAdd; iAdd.opcode = dxbc::Opcode::IAdd; iAdd.numOperands = 3;
    iAdd.operands[0] = makeTemp(1, 1);
    iAdd.operands[1] = makeTempS1(0, 2);
    iAdd.operands[2] = makeImm(1u);
    const std::string h = emitFrom({mv, addF, iAdd});
    CHECK(h.find("asfloatbits") == std::string::npos);
    CHECK(h.find("r0_u.z = 1u;") != std::string::npos);
  }
  // 10. Non-associative FP add-in-add must NOT fuse (FXC reassociates -> 2 ULP drift)
  {
    dxbc::Instruction a1; a1.opcode = dxbc::Opcode::Add; a1.numOperands = 3;
    a1.operands[0] = makeTemp(0, 1);
    a1.operands[1] = makeCb(0, 0, 1, 0, 0);
    a1.operands[2] = makeCb(0, 1, 1, 1, 1);
    dxbc::Instruction a2; a2.opcode = dxbc::Opcode::Add; a2.numOperands = 3;
    a2.operands[0] = makeTemp(0, 1);
    a2.operands[1] = makeCb(0, 2, 2, 2, 2);
    a2.operands[2] = makeTempS1(0, 0);
    dxbc::Instruction dv; dv.opcode = dxbc::Opcode::Div; dv.numOperands = 3;
    dv.operands[0] = makeOut(0, 1);
    dv.operands[1] = makeImm(0x3F800000u);
    dv.operands[2] = makeTempS1(0, 0);
    const std::string h = emitFrom({a1, a2, dv});
    CHECK(h.find("1.0 / (") != std::string::npos);
    CHECK(h.find("r0.x = cb0[0].x + cb0[0].y;") != std::string::npos);
  }
}

}  // namespace

int main() {
  TestInvalidInputs();
  TestDecodeAsmEdgeOps("tests/fixtures/asm_edge_ops-cs_5_0-full.cso", true);
  TestDecodeAsmEdgeOps("tests/fixtures/asm_edge_ops-cs_5_0-stripped.cso", false);
  TestLiveRangeSplittingAndNoOpCoerce();
  TestDoubleStructSizing();
  TestAtomicUavAndTgsmLayout();
  TestSm51ResourceAccessAndMin16();
  TestSeparatePatchConstantsAndDoubleCmp();
  TestCaseInsensitiveSemantics();
  TestSdbgParser();
  TestReadableModeNamedCBufferAndFolding();
  TestBitsetReachingDefsLoop();
  TestCfgLoopBreakBeforeElse();
  TestLdStructuredSwizzle();
  TestWave1StructMatrixCBufferAndPolish();
  TestWave2MadPreciseAndWhileLoop();
  TestWave3SdbgExtractInspectAndCAbi();
  TestWave4PerfLookupsAndPolish();
  TestWave5BroadcastCoordParenAndRdef();
  TestWave6InstructionCollapses();
  TestWave7MovAbsOnUintTemp();
  TestWave8ExtraCollapsesIfAndRdefComments();
  if (gFailures > 0) {
    std::fprintf(stderr, "unit_tests: %d failure(s)\n", gFailures);
    return 1;
  }
  std::printf("unit_tests: all passed\n");
  return 0;
}
