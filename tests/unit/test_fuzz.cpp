// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "test_common.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace dxbc2hlsl;

uint64_t SplitMix64(uint64_t& state) {
  uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

void WriteU32(std::vector<uint8_t>& buf, size_t off, uint32_t v) {
  if (off + 4 > buf.size()) return;
  buf[off + 0] = static_cast<uint8_t>(v & 0xFFu);
  buf[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
  buf[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
  buf[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

void ExerciseAllApis(const std::vector<uint8_t>& buf) {
  Options opts_r;
  opts_r.mode = Mode::READABLE;
  (void)dxbc2hlsl::Decompile(buf, opts_r);

  Options opts_e;
  opts_e.mode = Mode::EXACT;
  (void)dxbc2hlsl::Decompile(buf, opts_e);

  (void)dxbc2hlsl::Inspect(buf);
  (void)dxbc2hlsl::ExtractDebugSources(buf);

  dxbc2hlsl_options_t copts = dxbc2hlsl_default_options();
  dxbc2hlsl_result_t cres{};
  (void)dxbc2hlsl_decompile(buf.data(), buf.size(), &copts, &cres);
  dxbc2hlsl_free_result(&cres);

  dxbc2hlsl_inspect_info_t cinfo{};
  (void)dxbc2hlsl_inspect(buf.data(), buf.size(), &cinfo);
  dxbc2hlsl_free_inspect_info(&cinfo);

  size_t src_len = 0;
  char* src_name = nullptr;
  char* src_text = dxbc2hlsl_extract_source(buf.data(), buf.size(), &src_len, &src_name);
  dxbc2hlsl_free_string(src_text);
  dxbc2hlsl_free_string(src_name);
}

constexpr uint32_t Fcc(char a, char b, char c, char d) {
  return static_cast<uint32_t>(static_cast<uint8_t>(a)) | (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) | (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) | (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

std::vector<uint8_t> MakeMinimalDxbc(uint32_t fourcc,
                                     const std::vector<uint8_t>& payload) {
  const uint32_t header_size = 32u + 8u;  // 32B DXBC header + 2 chunk offsets (payload + minimal SHEX)
  const uint32_t shex_size = 8u + 8u;
  const uint32_t chunk_size = 8u + static_cast<uint32_t>(payload.size());
  std::vector<uint8_t> out(header_size + chunk_size + shex_size, 0);
  out[0] = 'D';
  out[1] = 'X';
  out[2] = 'B';
  out[3] = 'C';
  WriteU32(out, 20, 1u);  // version
  WriteU32(out, 24, static_cast<uint32_t>(out.size()));
  WriteU32(out, 28, 2u);  // chunkCount
  WriteU32(out, 32, header_size);
  WriteU32(out, 36, header_size + chunk_size);
  WriteU32(out, header_size, fourcc);
  WriteU32(out, header_size + 4u, static_cast<uint32_t>(payload.size()));
  if (!payload.empty()) {
    std::memcpy(out.data() + header_size + 8u, payload.data(), payload.size());
  }
  const size_t shex_off = header_size + chunk_size;
  WriteU32(out, shex_off, Fcc('S', 'H', 'E', 'X'));
  WriteU32(out, shex_off + 4u, 8u);
  WriteU32(out, shex_off + 8u, 0x00050050u);  // cs_5_0
  WriteU32(out, shex_off + 12u, 2u);          // 2 dwords
  return out;
}

}  // namespace

void TestFuzzDecoderAndCAbi() {
  const auto full = ReadFile("tests/fixtures/asm_edge_ops-cs_5_0-full.cso");
  const auto stripped = ReadFile("tests/fixtures/asm_edge_ops-cs_5_0-stripped.cso");
  CHECK(!full.empty());
  CHECK(!stripped.empty());

  // 1. Prefix truncations across critical boundaries (0..64) and stride 16.
  for (size_t len = 0; len < std::min<size_t>(64, full.size()); ++len) {
    std::vector<uint8_t> trunc(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(len));
    ExerciseAllApis(trunc);
  }
  for (size_t len = 64; len < full.size(); len += 16) {
    std::vector<uint8_t> trunc(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(len));
    ExerciseAllApis(trunc);
  }

  // 2. Crafted pathological containers.
  {
    std::vector<uint8_t> bad(64, 0);
    bad[0] = 'D';
    bad[1] = 'X';
    bad[2] = 'B';
    bad[3] = 'C';
    WriteU32(bad, 24, 0xFFFFFFFFu);  // huge totalSize
    WriteU32(bad, 28, 0xFFFFFFFFu);  // huge chunkCount
    ExerciseAllApis(bad);

    WriteU32(bad, 28, 1u);
    WriteU32(bad, 32, 0xFFFFFFF0u);  // OOB chunk offset
    ExerciseAllApis(bad);
  }

  // Huge RDEF counts / cyclic member offsets.
  {
    std::vector<uint8_t> rdef(64, 0);
    WriteU32(rdef, 0, 0x7FFFFFFFu);  // cbCount
    WriteU32(rdef, 4, 28u);
    WriteU32(rdef, 8, 0x7FFFFFFFu);  // resCount
    WriteU32(rdef, 12, 28u);
    WriteU32(rdef, 16, 0x0501u);
    ExerciseAllApis(MakeMinimalDxbc(dxbc::FOURCC_RDEF, rdef));

    // Self-referential struct type (depth cap must stop recursion cleanly).
    std::vector<uint8_t> cyc(160, 0);
    WriteU32(cyc, 0, 1u);   // cbCount
    WriteU32(cyc, 4, 28u);  // cbOffset
    WriteU32(cyc, 16, 0x0500u);
    // cb[0] at 28 (24 bytes): varCount=1, varOffset=52
    WriteU32(cyc, 32, 1u);
    WriteU32(cyc, 36, 52u);
    // var[0] at 52 (40 bytes): typeOffset=92
    WriteU32(cyc, 52 + 12, 92u);
    // type at 92 (16 bytes): Struct, memberCount=1, memberOffset=108
    cyc[92] = 3;   // ShaderVarClass::Struct
    cyc[102] = 1;  // memberCount = 1
    WriteU32(cyc, 104, 108u);
    // member[0] at 108 (12 bytes): typeOff=92 (cycle!)
    WriteU32(cyc, 112, 92u);
    ExerciseAllApis(MakeMinimalDxbc(dxbc::FOURCC_RDEF, cyc));
  }

  // Huge SDBG counts & offsets.
  {
    std::vector<uint8_t> sdbg(128, 0);
    WriteU32(sdbg, 0, 84u);
    WriteU32(sdbg, 5u * 4u, 0x7FFFFFFFu);  // numFiles
    WriteU32(sdbg, 6u * 4u, 0u);
    WriteU32(sdbg, 20u * 4u, 16u);
    ExerciseAllApis(MakeMinimalDxbc(dxbc::FOURCC_SDBG, sdbg));
  }

  // Crafted IFCE with huge counts & OOB offsets.
  {
    std::vector<uint8_t> ifce(64, 0);
    WriteU32(ifce, 0, 0x7FFFFFFFu);   // classInstanceCount
    WriteU32(ifce, 4, 0x7FFFFFFFu);   // classTypeCount
    WriteU32(ifce, 8, 28u);           // instanceDataSize
    WriteU32(ifce, 16, 0xFFFFFFF0u);  // typeOffset
    WriteU32(ifce, 20, 0xFFFFFFF0u);  // instanceOffset
    ExerciseAllApis(MakeMinimalDxbc(Fcc('I', 'F', 'C', 'E'), ifce));
  }

  // Crafted ISGN / OSGN with huge elementCount and OOB nameOffset.
  {
    std::vector<uint8_t> sgn(64, 0);
    WriteU32(sgn, 0, 0x7FFFFFFFu);
    WriteU32(sgn, 4, 8u);
    ExerciseAllApis(MakeMinimalDxbc(Fcc('I', 'S', 'G', 'N'), sgn));
    ExerciseAllApis(MakeMinimalDxbc(Fcc('O', 'S', 'G', 'N'), sgn));

    std::vector<uint8_t> sgn2(40, 0);
    WriteU32(sgn2, 0, 1u);
    WriteU32(sgn2, 4, 8u);
    WriteU32(sgn2, 8, 0xFFFFFFF0u);  // OOB nameOffset
    ExerciseAllApis(MakeMinimalDxbc(Fcc('I', 'S', 'G', 'N'), sgn2));
    ExerciseAllApis(MakeMinimalDxbc(Fcc('O', 'S', 'G', 'N'), sgn2));
  }

  // Large 100 KB SPDB chunk with a .hlsl path past 64 KB (exercises ParseSpdb under ASan/UBSan).
  {
    std::vector<uint8_t> spdb(100000u, 0x20u);
    const std::string p = R"(C:\fuzz\large_spdb.hlsl)";
    std::copy(p.begin(), p.end(), spdb.begin() + 90000);
    spdb[90000 + p.size()] = 0;
    ExerciseAllApis(MakeMinimalDxbc(dxbc::FOURCC_SPDB, spdb));
  }

  // Valid synthetic SDBG + SHEX container exercising non-empty dxbc2hlsl_extract_source + free.
  {
    const std::string fname = R"(C:\fuzz\ok.hlsl)";
    const std::string body = "float4 main() : SV_Target { return 1.0; }\n";
    const uint32_t hdr = 84u;
    const uint32_t table = 16u;
    std::vector<uint8_t> sdbg(hdr + table + fname.size() + body.size(), 0);
    WriteU32(sdbg, 0, hdr);
    WriteU32(sdbg, 5u * 4u, 1u);
    WriteU32(sdbg, 6u * 4u, 0u);
    WriteU32(sdbg, 20u * 4u, table);
    WriteU32(sdbg, hdr + 0u, 0u);
    WriteU32(sdbg, hdr + 4u, static_cast<uint32_t>(fname.size()));
    WriteU32(sdbg, hdr + 8u, static_cast<uint32_t>(fname.size()));
    WriteU32(sdbg, hdr + 12u, static_cast<uint32_t>(body.size()));
    std::copy(fname.begin(), fname.end(), sdbg.begin() + hdr + table);
    std::copy(body.begin(), body.end(), sdbg.begin() + hdr + table + static_cast<std::ptrdiff_t>(fname.size()));
    const auto dxbc_sdbg = MakeMinimalDxbc(dxbc::FOURCC_SDBG, sdbg);
    size_t slen = 0;
    char* sname = nullptr;
    char* stext = dxbc2hlsl_extract_source(dxbc_sdbg.data(), dxbc_sdbg.size(), &slen, &sname);
    CHECK(stext != nullptr && slen == body.size());
    CHECK(sname != nullptr && std::string(sname) == fname);
    dxbc2hlsl_free_string(stext);
    dxbc2hlsl_free_string(sname);
  }

  // Malformed SHEX with huge tempCount / indexable temp / invalid opcodes.
  {
    std::vector<uint8_t> shex(48, 0);
    WriteU32(shex, 0, 0x00050050u);         // cs_5_0
    WriteU32(shex, 4, 12u);                 // len in dwords
    WriteU32(shex, 8, (1u << 11) | 0x4Du);  // dcl_temps 0x7FFFFFFF (wait: clamped?)
    WriteU32(shex, 12, 0x00100000u);
    WriteU32(shex, 16, 0xFFFFFFFFu);
    WriteU32(shex, 20, 0xFFFFFFFFu);
    ExerciseAllApis(MakeMinimalDxbc(dxbc::FOURCC_SHEX, shex));
  }

  // Crafted total_size < 32.
  {
    std::vector<uint8_t> tiny(40, 0);
    tiny[0] = 'D';
    tiny[1] = 'X';
    tiny[2] = 'B';
    tiny[3] = 'C';
    WriteU32(tiny, 24, 16u);
    ExerciseAllApis(tiny);
  }

  // Misaligned SHEX chunk at byte offset 33 (verifies zero alignment UB under UBSan).
  {
    std::vector<uint8_t> unaligned(32u + 4u + 1u + 8u + 8u, 0);
    unaligned[0] = 'D';
    unaligned[1] = 'X';
    unaligned[2] = 'B';
    unaligned[3] = 'C';
    WriteU32(unaligned, 20, 1u);
    WriteU32(unaligned, 24, static_cast<uint32_t>(unaligned.size()));
    WriteU32(unaligned, 28, 1u);
    WriteU32(unaligned, 32, 37u);  // non-4-byte aligned chunk offset
    WriteU32(unaligned, 37, Fcc('S', 'H', 'E', 'X'));
    WriteU32(unaligned, 41, 8u);
    WriteU32(unaligned, 45, 0x00050050u);  // cs_5_0
    WriteU32(unaligned, 49, 2u);
    ExerciseAllApis(unaligned);
  }

  // DCL_FUNCTION_TABLE with huge table length (0xFFFFFFFFu) — must not OOM.
  {
    std::vector<uint8_t> shex(24, 0);
    WriteU32(shex, 0, 0x00050050u);         // cs_5_0
    WriteU32(shex, 4, 6u);                  // 6 dwords
    WriteU32(shex, 8, (4u << 24) | 0x67u);  // DCL_FUNCTION_TABLE, len=4 dwords
    WriteU32(shex, 12, 0u);                 // func_table_id
    WriteU32(shex, 16, 0xFFFFFFFFu);        // huge table len
    WriteU32(shex, 20, 0u);
    ExerciseAllApis(MakeMinimalDxbc(dxbc::FOURCC_SHEX, shex));
  }

  // DCL_UAV_STRUCTURED with huge stride and DCL_TGSM_RAW with huge count — must not overflow/OOM.
  {
    std::vector<uint8_t> shex(48, 0);
    WriteU32(shex, 0, 0x00050050u);  // cs_5_0
    WriteU32(shex, 4, 12u);          // 12 dwords
    // dcl_uav_structured u0, 0xFFFFFFFC
    WriteU32(shex, 8, (4u << 24) | 0x9Eu);
    WriteU32(shex, 12, 0x0010001Eu);  // u0 operand
    WriteU32(shex, 16, 0u);
    WriteU32(shex, 20, 0xFFFFFFFCu);  // huge stride
    // dcl_tgsm_raw g0, 0x3FFFFFFF
    WriteU32(shex, 24, (4u << 24) | 0x9Fu);
    WriteU32(shex, 28, 0x0010001Fu);  // g0 operand
    WriteU32(shex, 32, 0u);
    WriteU32(shex, 36, 0x3FFFFFFFu);         // huge count
    WriteU32(shex, 40, (1u << 24) | 0x3Eu);  // ret
    WriteU32(shex, 44, (1u << 24) | 0x3Eu);
    ExerciseAllApis(MakeMinimalDxbc(dxbc::FOURCC_SHEX, shex));
  }

  // Deeply nested RDEF struct array with elements=1000 — must not blow up FindBoolOffsetsRecursive.
  {
    std::vector<uint8_t> rdef(200, 0);
    WriteU32(rdef, 0, 1u);   // cbCount
    WriteU32(rdef, 4, 28u);  // cbOffset
    WriteU32(rdef, 16, 0x0500u);
    WriteU32(rdef, 32, 1u);        // varCount
    WriteU32(rdef, 36, 52u);       // varOffset
    WriteU32(rdef, 52 + 12, 92u);  // typeOffset
    rdef[92] = 3;                  // STRUCT
    rdef[100] = 0xE8;
    rdef[101] = 0x03;           // elements = 1000
    rdef[102] = 1;              // memberCount = 1
    WriteU32(rdef, 104, 108u);  // memberOffset
    WriteU32(rdef, 112, 92u);   // self-referential typeOff (cycle with elements=1000)
    ExerciseAllApis(MakeMinimalDxbc(dxbc::FOURCC_RDEF, rdef));
  }

  // 3. Deterministic random bit-flips & dword corruptions (1,200 cases).
  uint64_t rng = 0xD8BC24151C0FFEE1ULL;
  for (int i = 0; i < 1200; ++i) {
    const auto& src = (i & 1) ? stripped : full;
    if (src.size() < 40) continue;
    std::vector<uint8_t> mut = src;
    const int flips = 1 + static_cast<int>(SplitMix64(rng) % 5u);
    for (int f = 0; f < flips; ++f) {
      const uint64_t r = SplitMix64(rng);
      const size_t pos = static_cast<size_t>(r % mut.size());
      const uint32_t mode = static_cast<uint32_t>((r >> 32) & 3u);
      if (mode == 0) {
        mut[pos] ^= static_cast<uint8_t>(1u << ((r >> 40) & 7u));
      } else if (mode == 1) {
        mut[pos] = static_cast<uint8_t>((r >> 40) & 0xFFu);
      } else if (mode == 2 && pos + 4 <= mut.size()) {
        WriteU32(mut, pos, static_cast<uint32_t>(r >> 32));
      } else if (pos + 4 <= mut.size()) {
        WriteU32(mut, pos, (r & 16u) ? 0xFFFFFFFFu : 0x7FFFFFFFu);
      }
    }
    // Keep DXBC magic intact on most iterations so parser dives deeper.
    if ((i % 10) != 0 && mut.size() >= 4) {
      mut[0] = 'D';
      mut[1] = 'X';
      mut[2] = 'B';
      mut[3] = 'C';
    }
    ExerciseAllApis(mut);
  }

  CHECK(true);  // Reached end with zero crashes, hangs, or unhandled exceptions.
}
