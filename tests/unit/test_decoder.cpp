// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "test_common.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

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

void TestDecodeAsmEdgeOps(const char* path, bool expect_rdef) {
  const auto bytes = ReadFile(path);
  CHECK(!bytes.empty());
  if (bytes.empty()) return;

  std::string err;
  dxbc2hlsl::dxbc::Container c;
  CHECK(dxbc2hlsl::dxbc::ParseContainer(bytes, c, err));
  CHECK(!c.shdr.empty());
  CHECK(expect_rdef ? !c.rdef.empty() : c.rdef.empty());

  dxbc2hlsl::dxbc::DecodedShader shader;
  CHECK(dxbc2hlsl::dxbc::DecodeShader(c.shdr, shader, err));
  CHECK(shader.stage == dxbc2hlsl::dxbc::ShaderStage::COMPUTE);
  CHECK(shader.major == 5 && shader.minor == 0);
  CHECK(shader.temp_count == 9);
  CHECK(shader.thread_group_size[0] == 1);
  CHECK(shader.thread_group_size[1] == 1);
  CHECK(shader.thread_group_size[2] == 1);
  CHECK(!shader.phases.empty());

  bool saw_u_add_c = false, saw_u_sub_b = false, saw_u_mul = false, saw_d_add = false;
  bool saw_call_c = false, saw_ret_c = false, saw_label = false;
  for (const auto& inst : shader.phases[0].insts) {
    using Op = dxbc2hlsl::dxbc::Opcode;
    if (inst.opcode == Op::U_ADD_C) saw_u_add_c = true;
    if (inst.opcode == Op::U_SUB_B) saw_u_sub_b = true;
    if (inst.opcode == Op::U_MUL) saw_u_mul = true;
    if (inst.opcode == Op::D_ADD) saw_d_add = true;
    if (inst.opcode == Op::CALL_C) saw_call_c = true;
    if (inst.opcode == Op::RET_C) saw_ret_c = true;
    if (inst.opcode == Op::LABEL) saw_label = true;
  }
  CHECK(saw_u_add_c);
  CHECK(saw_u_sub_b);
  CHECK(saw_u_mul);
  CHECK(saw_d_add);
  CHECK(saw_call_c);
  CHECK(saw_ret_c);
  CHECK(saw_label);
}

void TestSdbgParser() {
  using namespace dxbc2hlsl::dxbc;
  // Synthetic minimal valid SDBG chunk (84-byte header + ascii data section)
  const std::string src = "shaders/test_post.hlsl\n#line 1 \"foo.hlsl\"\n";
  const std::string comp = "Microsoft (R) HLSL Shader Compiler 9.29.952.3111";
  const std::string entry = "ps_main";
  const std::string prof = "ps_5_0";
  const uint32_t comp_rel = static_cast<uint32_t>(src.size());
  const uint32_t entry_rel = comp_rel + static_cast<uint32_t>(comp.size()) + 1u;
  const uint32_t prof_rel = entry_rel + static_cast<uint32_t>(entry.size()) + 1u;
  const std::string payload =
      src + comp + std::string(1, '\0') + entry + std::string(1, '\0') + prof + std::string(1, '\0');
  std::vector<uint8_t> buf(84 + payload.size(), 0);
  auto write_u32 = [&](size_t off, uint32_t v) {
    buf[off] = static_cast<uint8_t>(v & 0xFFu);
    buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };
  write_u32(0, 84);
  write_u32(1 * 4, comp_rel);
  write_u32(2 * 4, entry_rel);
  write_u32(3 * 4, prof_rel);
  write_u32(20 * 4, 0);  // asciiBase = headerSize + 0
  for (size_t i = 0; i < payload.size(); ++i) {
    buf[84 + i] = static_cast<uint8_t>(payload[i]);
  }
  DebugInfo info;
  CHECK(ParseDebugInfo(buf, FOURCC_SDBG, info));
  CHECK(info.valid);
  CHECK(info.source_file == "shaders/test_post.hlsl");
  CHECK(info.compiler_info == comp);
  CHECK(info.entry_point == entry);
  CHECK(info.profile == prof);

  // Truncated / malformed SDBG fails safely without crashing.
  std::vector<uint8_t> small(12, 0);
  CHECK(!ParseDebugInfo(small, FOURCC_SDBG, info));
  CHECK(!info.valid);
}

void TestWave3SdbgExtractInspectAndCAbi() {
  using namespace dxbc2hlsl;
  // 1. Build a minimal synthetic SDBG chunk with 1 file entry.
  const std::string fname = "test_shader.hlsl";
  const std::string fsrc = "float4 main() : SV_Target { return 1.0; }\n";
  std::vector<uint8_t> chunk(84u + 16u + fname.size() + fsrc.size(), 0);
  auto put_u32 = [&](size_t off, uint32_t v) {
    chunk[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    chunk[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    chunk[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    chunk[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };
  put_u32(0, 84u);         // headerSize
  put_u32(5u * 4u, 1u);    // numFiles
  put_u32(6u * 4u, 0u);    // filesRel (at headerSize + 0)
  put_u32(20u * 4u, 16u);  // asciiRel (at headerSize + 16)
  // file[0]: {nameOff, nameLen, srcOff, srcLen}
  put_u32(84u + 0u, 0u);
  put_u32(84u + 4u, static_cast<uint32_t>(fname.size()));
  put_u32(84u + 8u, static_cast<uint32_t>(fname.size()));
  put_u32(84u + 12u, static_cast<uint32_t>(fsrc.size()));
  std::copy(fname.begin(), fname.end(), chunk.begin() + 100);
  std::copy(fsrc.begin(), fsrc.end(), chunk.begin() + 100 + fname.size());

  std::vector<dxbc::DebugSourceChunkFile> extracted;
  CHECK(dxbc::ExtractSdbgSources(chunk, dxbc::FOURCC_SDBG, extracted));
  CHECK(extracted.size() == 1);
  CHECK(extracted[0].filename == fname);
  CHECK(extracted[0].content == fsrc);

  // Out-of-bounds srcLen must be rejected cleanly.
  put_u32(84u + 12u, 999999u);
  CHECK(!dxbc::ExtractSdbgSources(chunk, dxbc::FOURCC_SDBG, extracted));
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
  CHECK(info.target_profile == "cs_5_0");
  CHECK(info.instruction_count > 0);
  CHECK(info.has_rdef);

  dxbc2hlsl_options_t copts = dxbc2hlsl_default_options();
  CHECK(copts.mode == DXBC2HLSL_MODE_READABLE);
  dxbc2hlsl_result_t cres{};
  CHECK(dxbc2hlsl_decompile(bytes.data(), bytes.size(), &copts, &cres) == 1);
  CHECK(cres.ok == 1);
  CHECK(cres.hlsl != nullptr && cres.hlsl_len > 0);
  CHECK(cres.target_profile != nullptr && std::string(cres.target_profile) == "cs_5_0");
  dxbc2hlsl_free_result(&cres);
  CHECK(cres.hlsl == nullptr);

  size_t slen = 99;
  char* sfn = nullptr;
  char* ssrc = dxbc2hlsl_extract_source(bytes.data(), bytes.size(), &slen, &sfn);
  CHECK(ssrc == nullptr && slen == 0 && sfn == nullptr);
  dxbc2hlsl_free_string(ssrc);
  dxbc2hlsl_free_string(sfn);
}

void TestSharedLibraryDllExports() {
#if defined(_WIN32)
  char exe_path[MAX_PATH] = {};
  const DWORD len = GetModuleFileNameA(nullptr, exe_path, MAX_PATH);
  CHECK(len > 0 && len < MAX_PATH);
  std::string dll_path(exe_path, len);
  const size_t slash = dll_path.find_last_of("\\/");
  dll_path = (slash == std::string::npos) ? "dxbc2hlsl.dll"
                                          : (dll_path.substr(0, slash + 1) + "dxbc2hlsl.dll");

  HMODULE dll = LoadLibraryA(dll_path.c_str());
  CHECK(dll != nullptr);
  if (!dll) return;

  using FnDefaultOpts = dxbc2hlsl_options_t (*)();
  using FnDecompile = int (*)(const uint8_t*, size_t, const dxbc2hlsl_options_t*, dxbc2hlsl_result_t*);
  using FnFreeResult = void (*)(dxbc2hlsl_result_t*);
  using FnExtract = char* (*)(const uint8_t*, size_t, size_t*, char**);
  using FnFreeStr = void (*)(char*);

  auto fn_default = reinterpret_cast<FnDefaultOpts>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_default_options")));
  auto fn_decomp = reinterpret_cast<FnDecompile>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_decompile")));
  auto fn_free_res = reinterpret_cast<FnFreeResult>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_free_result")));
  auto fn_extract = reinterpret_cast<FnExtract>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_extract_source")));
  auto fn_free_str = reinterpret_cast<FnFreeStr>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_free_string")));

  CHECK(fn_default != nullptr);
  CHECK(fn_decomp != nullptr);
  CHECK(fn_free_res != nullptr);
  CHECK(fn_extract != nullptr);
  CHECK(fn_free_str != nullptr);

  if (fn_default && fn_decomp && fn_free_res) {
    const auto bytes = ReadFile("tests/fixtures/asm_edge_ops-cs_5_0-full.cso");
    CHECK(!bytes.empty());
    dxbc2hlsl_options_t opts = fn_default();
    dxbc2hlsl_result_t res{};
    CHECK(fn_decomp(bytes.data(), bytes.size(), &opts, &res) == 1);
    CHECK(res.ok == 1 && res.hlsl != nullptr && res.hlsl_len > 0);
    fn_free_res(&res);
  }
  FreeLibrary(dll);
#endif
}
