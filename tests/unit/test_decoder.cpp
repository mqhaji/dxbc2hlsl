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

  // Minimal valid DXBC container containing only a DXIL chunk (SM 6.0+)
  std::array<uint8_t, 44> dxil = {};
  dxil[0] = 'D';
  dxil[1] = 'X';
  dxil[2] = 'B';
  dxil[3] = 'C';
  dxil[24] = 44;  // total_size
  dxil[28] = 1;   // chunk_count
  dxil[32] = 36;  // chunk_offset
  dxil[36] = 'D';
  dxil[37] = 'X';
  dxil[38] = 'I';
  dxil[39] = 'L';
  dxil[40] = 0;  // payload size
  const auto dxil_res = dxbc2hlsl::Decompile(dxil);
  CHECK(!dxil_res.ok);
  CHECK(dxil_res.error.find("Unsupported DXIL (Shader Model 6.0+)") != std::string::npos);

  // Minimal DX9 ps_3_0 (0xFFFF0300) and vs_2_0 (0xFFFE0200) bytecode + end token
  const std::array<uint8_t, 8> dx9_ps3 = {0x00, 0x03, 0xFF, 0xFF, 0xFF, 0xFF, 0x00, 0x00};
  const auto dx9_ps_res = dxbc2hlsl::Decompile(dx9_ps3);
  CHECK(!dx9_ps_res.ok);
  CHECK(dx9_ps_res.error.find("Unsupported DX9 (Shader Model 1.x-3.0)") != std::string::npos);

  const std::array<uint8_t, 8> dx9_vs2 = {0x00, 0x02, 0xFE, 0xFF, 0xFF, 0xFF, 0x00, 0x00};
  const auto dx9_vs_res = dxbc2hlsl::Decompile(dx9_vs2);
  CHECK(!dx9_vs_res.ok);
  CHECK(dx9_vs_res.error.find("Unsupported DX9 (Shader Model 1.x-3.0)") != std::string::npos);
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

  // Synthetic SDBG with 3 scopes (Globals=0, ps_main=4, GammaDecode=4) and 3 instructions.
  auto make_scoped_sdbg = [](uint32_t n_insts,
                             const std::string& fn0,
                             const std::string& fn1,
                             uint32_t split_idx) -> std::vector<uint8_t> {
    const std::string globals = "Globals";
    const std::string src_line = "shaders/test_scope.hlsl\n";
    const std::string ascii = src_line + globals + fn0 + fn1;
    const uint32_t globals_off = static_cast<uint32_t>(src_line.size());
    const uint32_t fn0_off = globals_off + static_cast<uint32_t>(globals.size());
    const uint32_t fn1_off = fn0_off + static_cast<uint32_t>(fn0.size());
    const uint32_t hdr_sz = 84u;
    const uint32_t insts_rel = 0u;
    const uint32_t insts_sz = n_insts * 396u;
    const uint32_t scopes_rel = insts_rel + insts_sz;
    const uint32_t n_scopes = 3u;
    const uint32_t scopes_sz = n_scopes * 20u;
    const uint32_t ints_rel = scopes_rel + scopes_sz;
    const uint32_t ints_bytes = 16u;  // [0, 1, 0, 2]
    const uint32_t ascii_rel = ints_rel + ints_bytes;
    std::vector<uint8_t> b(hdr_sz + ascii_rel + ascii.size(), 0);
    auto put = [&](size_t off, uint32_t v) {
      b[off + 0] = static_cast<uint8_t>(v & 0xFFu);
      b[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
      b[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
      b[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    put(0, hdr_sz);
    put(7u * 4u, n_insts);
    put(8u * 4u, insts_rel);
    put(15u * 4u, n_scopes);
    put(16u * 4u, scopes_rel);
    put(19u * 4u, ints_rel);
    put(20u * 4u, ascii_rel);
    // scopes[0] = Globals (type 0), scopes[1] = fn0 (type 4), scopes[2] = fn1 (type 4)
    put(hdr_sz + scopes_rel + 0u, 0u);
    put(hdr_sz + scopes_rel + 4u, globals_off);
    put(hdr_sz + scopes_rel + 8u, static_cast<uint32_t>(globals.size()));
    put(hdr_sz + scopes_rel + 20u + 0u, 4u);
    put(hdr_sz + scopes_rel + 20u + 4u, fn0_off);
    put(hdr_sz + scopes_rel + 20u + 8u, static_cast<uint32_t>(fn0.size()));
    put(hdr_sz + scopes_rel + 40u + 0u, 4u);
    put(hdr_sz + scopes_rel + 40u + 4u, fn1_off);
    put(hdr_sz + scopes_rel + 40u + 8u, static_cast<uint32_t>(fn1.size()));
    // int32 table: [0, 1, 0, 2]
    put(hdr_sz + ints_rel + 0u, 0u);
    put(hdr_sz + ints_rel + 4u, 1u);
    put(hdr_sz + ints_rel + 8u, 0u);
    put(hdr_sz + ints_rel + 12u, 2u);
    for (uint32_t k = 0; k < n_insts; ++k) {
      const size_t io = hdr_sz + insts_rel + static_cast<size_t>(k) * 396u;
      put(io + 0u, k);
      put(io + 95u * 4u, 2u);
      put(io + 96u * 4u, (k == split_idx) ? 8u : 0u);
    }
    std::copy(ascii.begin(), ascii.end(), b.begin() + hdr_sz + ascii_rel);
    return b;
  };

  auto scoped = make_scoped_sdbg(3u, "ps_main", "GammaDecode", 1u);
  CHECK(ParseDebugInfo(scoped, FOURCC_SDBG, info, false));
  CHECK(info.inst_function_ids.empty());
  CHECK(ParseDebugInfo(scoped, FOURCC_SDBG, info, true));
  CHECK(info.function_names.size() == 2u);
  CHECK(info.function_names[0] == "ps_main");
  CHECK(info.function_names[1] == "GammaDecode");
  CHECK(info.inst_function_ids.size() == 3u);
  CHECK(info.inst_function_ids[0] == 0u);
  CHECK(info.inst_function_ids[1] == 1u);
  CHECK(info.inst_function_ids[2] == 0u);

  // Out-of-bounds scope list offset must not crash and leaves id unset.
  auto bad_scoped = scoped;
  const size_t io1 = 84u + 396u;
  bad_scoped[io1 + 96u * 4u + 0] = 0xFFu;
  bad_scoped[io1 + 96u * 4u + 1] = 0xFFu;
  bad_scoped[io1 + 96u * 4u + 2] = 0xFFu;
  bad_scoped[io1 + 96u * 4u + 3] = 0xFFu;
  CHECK(ParseDebugInfo(bad_scoped, FOURCC_SDBG, info, true));
  CHECK(info.inst_function_ids[1] == 0xFFFFFFFFu);

  // End-to-end emission: attach synthetic SDBG chunk to asm_edge_ops fixture.
  std::ifstream in("tests/fixtures/asm_edge_ops-cs_5_0-full.cso",
                   std::ios::binary | std::ios::ate);
  CHECK(static_cast<bool>(in));
  if (in) {
    const auto sz = in.tellg();
    std::vector<uint8_t> orig(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    in.read(reinterpret_cast<char*>(orig.data()), sz);
    const auto inspected = dxbc2hlsl::Inspect(orig);
    CHECK(inspected.ok && inspected.instruction_count >= 2u);
    auto sdbg = make_scoped_sdbg(inspected.instruction_count, "EntryFn",
                                 "HelperFn", inspected.instruction_count / 2u);
    const uint32_t old_count = ReadU32(orig, 28u);
    std::vector<uint8_t> patched;
    patched.resize(32u + (old_count + 1u) * 4u, 0);
    auto put32 = [&](std::vector<uint8_t>& v, size_t off, uint32_t val) {
      v[off + 0] = static_cast<uint8_t>(val & 0xFFu);
      v[off + 1] = static_cast<uint8_t>((val >> 8) & 0xFFu);
      v[off + 2] = static_cast<uint8_t>((val >> 16) & 0xFFu);
      v[off + 3] = static_cast<uint8_t>((val >> 24) & 0xFFu);
    };
    std::copy(orig.begin(), orig.begin() + 28, patched.begin());
    put32(patched, 28u, old_count + 1u);
    for (uint32_t i = 0; i < old_count; ++i) {
      const uint32_t old_off = ReadU32(orig, 32u + i * 4u);
      const uint32_t c_sz = ReadU32(orig, old_off + 4u);
      const uint32_t new_off = static_cast<uint32_t>(patched.size());
      put32(patched, 32u + i * 4u, new_off);
      patched.insert(patched.end(), orig.begin() + old_off,
                     orig.begin() + old_off + 8u + c_sz);
    }
    const uint32_t sdbg_off = static_cast<uint32_t>(patched.size());
    put32(patched, 32u + old_count * 4u, sdbg_off);
    patched.resize(patched.size() + 8u, 0);
    put32(patched, sdbg_off, FOURCC_SDBG);
    put32(patched, sdbg_off + 4u, static_cast<uint32_t>(sdbg.size()));
    patched.insert(patched.end(), sdbg.begin(), sdbg.end());
    put32(patched, 24u, static_cast<uint32_t>(patched.size()));

    dxbc2hlsl::Options on_opts;
    on_opts.mode = dxbc2hlsl::Mode::READABLE;
    on_opts.emit_debug_names = true;
    const auto r_on = dxbc2hlsl::Decompile(patched, on_opts);
    CHECK(r_on.ok);
    CHECK(r_on.hlsl.find("// EntryFn\n") != std::string::npos);
    CHECK(r_on.hlsl.find("// HelperFn\n") != std::string::npos);

    dxbc2hlsl::Options off_opts = on_opts;
    off_opts.emit_debug_names = false;
    const auto r_off = dxbc2hlsl::Decompile(patched, off_opts);
    CHECK(r_off.ok);
    CHECK(r_off.hlsl.find("// EntryFn\n") == std::string::npos);
    CHECK(r_off.hlsl.find("// HelperFn\n") == std::string::npos);
  }
}

void TestSdbgExtractInspectAndCAbi() {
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

  dxbc2hlsl_inspect_info_t cinfo{};
  CHECK(dxbc2hlsl_inspect(bytes.data(), bytes.size(), &cinfo) == 1);
  CHECK(cinfo.ok == 1);
  CHECK(cinfo.stage != nullptr && std::string(cinfo.stage) == "cs");
  CHECK(cinfo.target_profile != nullptr && std::string(cinfo.target_profile) == "cs_5_0");
  CHECK(cinfo.has_rdef == 1);
  CHECK(cinfo.instruction_count == info.instruction_count);
  CHECK(cinfo.resource_count == info.resources.size());
  if (cinfo.resource_count > 0) {
    CHECK(cinfo.resources != nullptr);
    CHECK(cinfo.resources[0].name != nullptr && cinfo.resources[0].kind != nullptr);
  }
  dxbc2hlsl_free_inspect_info(&cinfo);
  CHECK(cinfo.ok == 0 && cinfo.target_profile == nullptr && cinfo.resources == nullptr && cinfo.resource_count == 0);

  CHECK(dxbc2hlsl_inspect(nullptr, 0, &cinfo) == 0);
  CHECK(cinfo.ok == 0 && cinfo.error != nullptr);
  dxbc2hlsl_free_inspect_info(&cinfo);
  dxbc2hlsl_free_inspect_info(nullptr);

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
  using FnInspect = int (*)(const uint8_t*, size_t, dxbc2hlsl_inspect_info_t*);
  using FnFreeInspect = void (*)(dxbc2hlsl_inspect_info_t*);
  using FnExtract = char* (*)(const uint8_t*, size_t, size_t*, char**);
  using FnFreeStr = void (*)(char*);

  auto fn_default = reinterpret_cast<FnDefaultOpts>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_default_options")));
  auto fn_decomp = reinterpret_cast<FnDecompile>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_decompile")));
  auto fn_free_res = reinterpret_cast<FnFreeResult>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_free_result")));
  auto fn_inspect = reinterpret_cast<FnInspect>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_inspect")));
  auto fn_free_inspect = reinterpret_cast<FnFreeInspect>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_free_inspect_info")));
  auto fn_extract = reinterpret_cast<FnExtract>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_extract_source")));
  auto fn_free_str = reinterpret_cast<FnFreeStr>(reinterpret_cast<void*>(GetProcAddress(dll, "dxbc2hlsl_free_string")));

  CHECK(fn_default != nullptr);
  CHECK(fn_decomp != nullptr);
  CHECK(fn_free_res != nullptr);
  CHECK(fn_inspect != nullptr);
  CHECK(fn_free_inspect != nullptr);
  CHECK(fn_extract != nullptr);
  CHECK(fn_free_str != nullptr);

  if (fn_default && fn_decomp && fn_free_res && fn_inspect && fn_free_inspect) {
    const auto bytes = ReadFile("tests/fixtures/asm_edge_ops-cs_5_0-full.cso");
    CHECK(!bytes.empty());
    dxbc2hlsl_options_t opts = fn_default();
    dxbc2hlsl_result_t res{};
    CHECK(fn_decomp(bytes.data(), bytes.size(), &opts, &res) == 1);
    CHECK(res.ok == 1 && res.hlsl != nullptr && res.hlsl_len > 0);
    fn_free_res(&res);

    dxbc2hlsl_inspect_info_t info{};
    CHECK(fn_inspect(bytes.data(), bytes.size(), &info) == 1);
    CHECK(info.ok == 1 && info.target_profile != nullptr && std::string(info.target_profile) == "cs_5_0");
    fn_free_inspect(&info);
  }
  FreeLibrary(dll);
#endif
}

void TestSpdbLargeChunkSourceScan() {
  // Verify ParseDebugInfo finds a source path located past 64 KB inside SPDB.
  const std::string path = R"(C:\shaders\deep_spdb_sample.hlsl)";
  std::vector<uint8_t> chunk(82000u, 0x20u);
  const size_t pos = 80000u;
  std::copy(path.begin(), path.end(), chunk.begin() + static_cast<std::ptrdiff_t>(pos));
  chunk[pos + path.size()] = 0;

  dxbc2hlsl::dxbc::DebugInfo info;
  CHECK(dxbc2hlsl::dxbc::ParseDebugInfo(chunk, dxbc2hlsl::dxbc::FOURCC_SPDB, info, false));
  CHECK(info.valid);
  CHECK(info.source_file == path);
}
