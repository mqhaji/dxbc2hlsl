// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "dxbc2hlsl/dxbc2hlsl_c.h"

#include "dxbc2hlsl/dxbc2hlsl.h"

#include <cstdlib>
#include <cstring>
#include <span>
#include <string>

namespace {

char* DupString(const std::string& s) {
  char* buf = static_cast<char*>(std::malloc(s.size() + 1));
  if (!buf) return nullptr;
  if (!s.empty()) std::memcpy(buf, s.data(), s.size());
  buf[s.size()] = '\0';
  return buf;
}

}  // namespace

extern "C" {

dxbc2hlsl_options_t dxbc2hlsl_default_options(void) {
  dxbc2hlsl_options_t opts;
  opts.mode = DXBC2HLSL_MODE_READABLE;
  opts.emit_debug_names = 1;
  opts.emit_comments = 0;
  return opts;
}

int dxbc2hlsl_decompile(const uint8_t* data, size_t size,
                        const dxbc2hlsl_options_t* options,
                        dxbc2hlsl_result_t* out_result) {
  if (!out_result) return 0;
  std::memset(out_result, 0, sizeof(*out_result));
  if (!data || size == 0) {
    out_result->error = DupString("Null or empty DXBC buffer");
    return 0;
  }

  try {
    dxbc2hlsl::Options cppOpts;
    if (options) {
      cppOpts.mode = (options->mode == DXBC2HLSL_MODE_EXACT)
                         ? dxbc2hlsl::Mode::Exact
                         : dxbc2hlsl::Mode::Readable;
      cppOpts.emitDebugNames = (options->emit_debug_names != 0);
      cppOpts.emitComments = (options->emit_comments != 0);
    }

    const dxbc2hlsl::Result res =
        dxbc2hlsl::Decompile(std::span<const uint8_t>(data, size), cppOpts);
    out_result->ok = res.ok ? 1 : 0;
    out_result->hlsl = DupString(res.hlsl);
    out_result->hlsl_len = res.hlsl.size();
    out_result->entry_point = DupString(res.entryPoint);
    out_result->target_profile = DupString(res.targetProfile);
    if (!res.error.empty()) {
      out_result->error = DupString(res.error);
    }
    return out_result->ok;
  } catch (const std::exception& e) {
    out_result->error = DupString(e.what());
    return 0;
  } catch (...) {
    out_result->error = DupString("Unhandled exception in dxbc2hlsl_decompile");
    return 0;
  }
}

void dxbc2hlsl_free_result(dxbc2hlsl_result_t* result) {
  if (!result) return;
  std::free(result->hlsl);
  std::free(result->entry_point);
  std::free(result->target_profile);
  std::free(result->error);
  std::memset(result, 0, sizeof(*result));
}

char* dxbc2hlsl_extract_source(const uint8_t* data, size_t size,
                               size_t* out_len, char** out_filename) {
  if (out_len) *out_len = 0;
  if (out_filename) *out_filename = nullptr;
  if (!data || size == 0) return nullptr;
  try {
    const auto files =
        dxbc2hlsl::ExtractDebugSources(std::span<const uint8_t>(data, size));
    if (files.empty()) return nullptr;
    char* content = DupString(files[0].content);
    if (!content) return nullptr;
    if (out_len) *out_len = files[0].content.size();
    if (out_filename) *out_filename = DupString(files[0].filename);
    return content;
  } catch (...) {
    return nullptr;
  }
}

void dxbc2hlsl_free_string(char* str) {
  std::free(str);
}

}  // extern "C"
