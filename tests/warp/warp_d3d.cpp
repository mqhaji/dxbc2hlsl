// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "warp_common.h"

namespace warp_verify {

ComPtr<ID3D12Device> CreateD3D12Device(bool debug_layer, bool use_hardware, bool verbose) {
  if (debug_layer) {
    ComPtr<ID3D12Debug> dbg;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
  }
  ComPtr<IDXGIFactory4> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return nullptr;
  if (!use_hardware) {
    ComPtr<IDXGIAdapter1> warp;
    if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) return nullptr;
    ComPtr<ID3D12Device> dev;
    HRESULT hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) return nullptr;
    return dev;
  }
  for (UINT idx = 0;; ++idx) {
    ComPtr<IDXGIAdapter1> adapter;
    if (factory->EnumAdapters1(idx, &adapter) == DXGI_ERROR_NOT_FOUND) break;
    DXGI_ADAPTER_DESC1 desc = {};
    if (FAILED(adapter->GetDesc1(&desc))) continue;
    if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
    ComPtr<ID3D12Device> dev;
    HRESULT hr = D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) hr = D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) hr = D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev));
    if (SUCCEEDED(hr)) {
      if (verbose) {
        std::printf("Adapter: %ls\n", desc.Description);
        std::fflush(stdout);
      }
      return dev;
    }
  }
  return nullptr;
}

DXGI_FORMAT PickResourceFormat(const BindingInfo& bi, bool is_uav) {
  if (bi.shape == SrvUavShape::RAW) return DXGI_FORMAT_R32_TYPELESS;
  if (bi.shape == SrvUavShape::STRUCTURED) return DXGI_FORMAT_UNKNOWN;
  if (is_uav && bi.is_atomic_uav) {
    return bi.return_type == D3D_RETURN_TYPE_SINT ? DXGI_FORMAT_R32_SINT : DXGI_FORMAT_R32_UINT;
  }
  switch (bi.return_type) {
    case D3D_RETURN_TYPE_SINT:  return DXGI_FORMAT_R32G32B32A32_SINT;
    case D3D_RETURN_TYPE_UINT:  return DXGI_FORMAT_R32G32B32A32_UINT;
    case D3D_RETURN_TYPE_UNORM: return is_uav ? DXGI_FORMAT_R32G32B32A32_FLOAT : DXGI_FORMAT_R16G16B16A16_UNORM;
    case D3D_RETURN_TYPE_SNORM: return is_uav ? DXGI_FORMAT_R32G32B32A32_FLOAT : DXGI_FORMAT_R16G16B16A16_SNORM;
    default:                    return DXGI_FORMAT_R32G32B32A32_FLOAT;
  }
}

void FillTexelData(std::vector<uint8_t>& out, DXGI_FORMAT fmt, uint32_t count, uint64_t seed) {
  const uint32_t bpp = FormatBytesPerPixel(fmt);
  out.resize(static_cast<size_t>(count) * bpp);
  uint64_t s = seed;
  for (uint32_t i = 0; i < count; ++i) {
    uint8_t* p = out.data() + static_cast<size_t>(i) * bpp;
    if (fmt == DXGI_FORMAT_R32G32B32A32_FLOAT) {
      float v[4] = {MakeSafeFloat(s, 0), MakeSafeFloat(s, 1), MakeSafeFloat(s, 0), RandFloat(s, 0.1f, 1.0f)};
      std::memcpy(p, v, 16);
    } else if (fmt == DXGI_FORMAT_R32G32B32A32_UINT) {
      uint32_t v[4] = {uint32_t(SplitMix64(s) % 32u), uint32_t(SplitMix64(s) % 64u),
                       uint32_t(SplitMix64(s) % 16u), uint32_t(1u + (SplitMix64(s) % 15u))};
      std::memcpy(p, v, 16);
    } else if (fmt == DXGI_FORMAT_R32G32B32A32_SINT) {
      int32_t v[4] = {int32_t(SplitMix64(s) % 33u) - 16, int32_t(SplitMix64(s) % 33u) - 16,
                      int32_t(SplitMix64(s) % 17u) - 8, int32_t(SplitMix64(s) % 9u) - 4};
      std::memcpy(p, v, 16);
    } else if (fmt == DXGI_FORMAT_R32_UINT) {
      uint32_t v = uint32_t(SplitMix64(s) % 64u);
      std::memcpy(p, &v, 4);
    } else if (fmt == DXGI_FORMAT_R32_SINT) {
      int32_t v = int32_t(SplitMix64(s) % 33u) - 16;
      std::memcpy(p, &v, 4);
    } else if (fmt == DXGI_FORMAT_R16G16B16A16_UNORM) {
      uint16_t v[4] = {FloatToUnorm16(RandFloat(s, 0, 1)), FloatToUnorm16(RandFloat(s, 0, 1)),
                       FloatToUnorm16(RandFloat(s, 0, 1)), FloatToUnorm16(RandFloat(s, 0.1f, 1))};
      std::memcpy(p, v, 8);
    } else if (fmt == DXGI_FORMAT_R16G16B16A16_SNORM) {
      int16_t v[4] = {FloatToSnorm16(RandFloat(s, -1, 1)), FloatToSnorm16(RandFloat(s, -1, 1)),
                      FloatToSnorm16(RandFloat(s, -1, 1)), FloatToSnorm16(RandFloat(s, -1, 1))};
      std::memcpy(p, v, 8);
    } else if (fmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
      uint16_t v[4] = {FloatToHalf(MakeSafeFloat(s, 0)), FloatToHalf(MakeSafeFloat(s, 1)),
                       FloatToHalf(MakeSafeFloat(s, 0)), FloatToHalf(RandFloat(s, 0.1f, 1))};
      std::memcpy(p, v, 8);
    } else {
      uint32_t v = uint32_t(SplitMix64(s) % 16u);
      std::memcpy(p, &v, 4);
    }
  }
}

void MergeCompare(CompareResult& acc, const CompareResult& part) {
  acc.total_elements += part.total_elements;
  acc.mismatches += part.mismatches;
  acc.nan_inf_matches += part.nan_inf_matches;
  if (part.max_ulp > acc.max_ulp) acc.max_ulp = part.max_ulp;
  if (part.max_abs > acc.max_abs) acc.max_abs = part.max_abs;
  if (part.status > acc.status) {
    acc.status = part.status;
    if (acc.detail.empty()) acc.detail = part.detail;
  }
}

void CompareDwords(const uint32_t* a, const uint32_t* b, size_t count, bool is_float,
                   uint32_t max_ulp_allowed, bool allow_min16, const std::string& label, CompareResult& res) {
  for (size_t i = 0; i < count; ++i) {
    ++res.total_elements;
    if (a[i] == b[i]) continue;
    if (is_float) {
      float fa = 0, fb = 0;
      std::memcpy(&fa, &a[i], 4);
      std::memcpy(&fb, &b[i], 4);
      if (std::isnan(fa) && std::isnan(fb)) {
        ++res.nan_inf_matches;
        if (res.status < CompareResult::EXACT_NAN) res.status = CompareResult::EXACT_NAN;
        continue;
      }
      if (std::isinf(fa) && std::isinf(fb) && (std::signbit(fa) == std::signbit(fb))) {
        continue;
      }
      if (std::isfinite(fa) && std::isfinite(fb)) {
        const uint32_t ulp = FloatUlpDiff(fa, fb);
        const double diff = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
        if (ulp > res.max_ulp) res.max_ulp = ulp;
        if (diff > res.max_abs) res.max_abs = diff;
        if (allow_min16 && (std::signbit(fa) == std::signbit(fb))) {
          const int ha = static_cast<int>(FloatToHalf(fa));
          const int hb = static_cast<int>(FloatToHalf(fb));
          if (std::abs(ha - hb) <= 1) {
            if (res.status < CompareResult::EXACT_MIN16) res.status = CompareResult::EXACT_MIN16;
            continue;
          }
        }
        if (ulp <= max_ulp_allowed) {
          if (res.status < CompareResult::ULP_OK) res.status = CompareResult::ULP_OK;
          continue;
        }
        ++res.mismatches;
        if (res.status < CompareResult::FAIL) {
          res.status = CompareResult::FAIL;
          char buf[256];
          std::snprintf(buf, sizeof(buf), "%s[%zu]: orig=%g(0x%08X) new=%g(0x%08X) ulp=%u diff=%.3e",
                        label.c_str(), i, fa, a[i], fb, b[i], ulp, diff);
          res.detail = buf;
        }
        continue;
      }
      ++res.mismatches;
      if (res.status < CompareResult::FAIL) {
        res.status = CompareResult::FAIL;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s[%zu]: orig=%g(0x%08X) new=%g(0x%08X) special mismatch",
                      label.c_str(), i, fa, a[i], fb, b[i]);
        res.detail = buf;
      }
    } else {
      ++res.mismatches;
      if (res.status < CompareResult::FAIL) {
        res.status = CompareResult::FAIL;
        char buf[256];
        std::snprintf(buf, sizeof(buf), "%s[%zu]: orig=0x%08X(%u) new=0x%08X(%u)",
                      label.c_str(), i, a[i], a[i], b[i], b[i]);
        res.detail = buf;
      }
    }
  }
}

void CompareTextureBytes(const uint8_t* a, const uint8_t* b, uint32_t width, uint32_t height,
                         uint32_t depth, uint64_t row_pitch, DXGI_FORMAT fmt,
                         uint32_t max_ulp_allowed, bool allow_min16, const std::string& label, CompareResult& res) {
  const uint32_t bpp = FormatBytesPerPixel(fmt);
  const bool is_float = IsResourceFormatFloat(fmt);
  for (uint32_t z = 0; z < depth; ++z) {
    for (uint32_t y = 0; y < height; ++y) {
      const uint8_t* ra = a + (static_cast<uint64_t>(z) * height + y) * row_pitch;
      const uint8_t* rb = b + (static_cast<uint64_t>(z) * height + y) * row_pitch;
      if (bpp % 4 == 0 && fmt != DXGI_FORMAT_D32_FLOAT_S8X24_UINT) {
        CompareDwords(reinterpret_cast<const uint32_t*>(ra), reinterpret_cast<const uint32_t*>(rb),
                      static_cast<size_t>(width) * (bpp / 4), is_float, max_ulp_allowed, allow_min16, label, res);
      } else if (fmt == DXGI_FORMAT_D32_FLOAT_S8X24_UINT) {
        for (uint32_t x = 0; x < width; ++x) {
          float da = 0, db = 0;
          std::memcpy(&da, ra + x * 8, 4);
          std::memcpy(&db, rb + x * 8, 4);
          CompareDwords(reinterpret_cast<const uint32_t*>(&da), reinterpret_cast<const uint32_t*>(&db),
                        1, true, max_ulp_allowed, allow_min16, label + ".d", res);
          uint32_t sa = ra[x * 8 + 4], sb = rb[x * 8 + 4];
          CompareDwords(&sa, &sb, 1, false, 0, false, label + ".s", res);
        }
      } else {
        for (uint32_t x = 0; x < width * bpp; ++x) {
          ++res.total_elements;
          if (ra[x] != rb[x]) {
            ++res.mismatches;
            if (res.status < CompareResult::FAIL) {
              res.status = CompareResult::FAIL;
              res.detail = label + ": byte mismatch";
            }
          }
        }
      }
    }
  }
}

bool BuildSoEntries(const std::vector<SigParam>& outputs,
                    std::vector<D3D12_SO_DECLARATION_ENTRY>& entries,
                    std::vector<UINT>& strides,
                    std::map<uint32_t, std::vector<bool>>& stream_dword_is_float) {
  entries.clear();
  strides.assign(4, 0);
  stream_dword_is_float.clear();
  for (const auto& p : outputs) {
    if (p.stream >= 4) continue;
    uint8_t mask = p.mask & 0x0Fu;
    if (mask == 0) continue;
    // D3D12 Stream Output StartComponent is relative to the semantic's first component (0-based),
    // whereas signature Mask reflects the packed register lanes.
    int first_bit = 0;
    while (first_bit < 4 && !(mask & (1u << first_bit))) ++first_bit;
    int start = first_bit;
    while (start < 4) {
      if (!(mask & (1u << start))) {
        ++start;
        continue;
      }
      int end = start;
      while (end < 4 && (mask & (1u << end))) ++end;
      D3D12_SO_DECLARATION_ENTRY e = {};
      e.Stream = p.stream;
      e.SemanticName = p.semantic_name.c_str();
      e.SemanticIndex = p.semantic_index;
      e.StartComponent = static_cast<BYTE>(start - first_bit);
      e.ComponentCount = static_cast<BYTE>(end - start);
      e.OutputSlot = static_cast<BYTE>(p.stream);
      entries.push_back(e);
      strides[p.stream] += static_cast<UINT>((end - start) * 4);
      const bool is_float = p.component_type == D3D_REGISTER_COMPONENT_FLOAT32;
      for (int c = start; c < end; ++c) stream_dword_is_float[p.stream].push_back(is_float);
      start = end;
    }
  }
  return !entries.empty();
}

std::string GeneratePassthroughVS(const std::vector<SigParam>& ps_or_gs_inputs, bool for_gs) {
  std::ostringstream ss;
  ss << "struct VSOut {\n";
  bool has_pos = false;
  for (size_t i = 0; i < ps_or_gs_inputs.size(); ++i) {
    const auto& p = ps_or_gs_inputs[i];
    const std::string up = ToUpper(p.semantic_name);
    if (up == "SV_ISFRONTFACE" || up == "SV_COVERAGE" || up == "SV_INNERCOVERAGE" || up == "SV_SAMPLEINDEX" || up == "SV_PRIMITIVEID" || up == "SV_GSINSTANCEID")
      continue;
    const int n = std::max(1, MaskComponentCount(p.mask));
    const bool is_int = p.component_type == D3D_REGISTER_COMPONENT_SINT32;
    const bool is_uint = p.component_type == D3D_REGISTER_COMPONENT_UINT32;
    std::string type = is_uint ? "uint" : is_int ? "int"
                                                 : "float";
    if (n > 1) type += std::to_string(n);
    std::string interp = (!for_gs && (is_int || is_uint)) ? "nointerpolation " : "";
    ss << "  " << interp << type << " v" << i << " : " << p.semantic_name;
    if (p.semantic_index > 0 || !StartsWith(up, "SV_")) ss << p.semantic_index;
    ss << ";\n";
    if (up == "SV_POSITION") has_pos = true;
  }
  if (!has_pos) ss << "  float4 _pos : SV_Position;\n";
  ss << "};\n";
  ss << "VSOut main(uint id : SV_VertexID) {\n";
  ss << "  VSOut o = (VSOut)0;\n";
  ss << "  static const float2 kPos[6] = {\n"
        "    float2(-1.0, -1.0), float2(-1.0, 1.0), float2(1.0, -1.0),\n"
        "    float2(1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)\n"
        "  };\n";
  ss << "  float2 xy = kPos[id % 6u];\n";
  ss << "  float f = (float)(id + 1u) * 0.25;\n";
  for (size_t i = 0; i < ps_or_gs_inputs.size(); ++i) {
    const auto& p = ps_or_gs_inputs[i];
    const std::string up = ToUpper(p.semantic_name);
    if (up == "SV_ISFRONTFACE" || up == "SV_COVERAGE" || up == "SV_INNERCOVERAGE" || up == "SV_SAMPLEINDEX" || up == "SV_PRIMITIVEID" || up == "SV_GSINSTANCEID")
      continue;
    const int n = std::max(1, MaskComponentCount(p.mask));
    const bool is_int = p.component_type == D3D_REGISTER_COMPONENT_SINT32;
    const bool is_uint = p.component_type == D3D_REGISTER_COMPONENT_UINT32;
    if (up == "SV_POSITION") {
      ss << "  o.v" << i << " = float4(xy, 0.25 + 0.1 * (id % 3u), 1.0);\n";
    } else if (is_uint) {
      ss << "  o.v" << i << " = uint" << (n > 1 ? std::to_string(n) : "") << "(";
      for (int c = 0; c < n; ++c) {
        if (c) ss << ", ";
        ss << "(id + " << (i * 3 + c + 1) << "u) % 13u";
      }
      ss << ");\n";
    } else if (is_int) {
      ss << "  o.v" << i << " = int" << (n > 1 ? std::to_string(n) : "") << "(";
      for (int c = 0; c < n; ++c) {
        if (c) ss << ", ";
        ss << "(int)((id + " << (i * 2 + c) << "u) % 11u) - 5";
      }
      ss << ");\n";
    } else {
      ss << "  o.v" << i << " = float" << (n > 1 ? std::to_string(n) : "") << "(";
      for (int c = 0; c < n; ++c) {
        if (c) ss << ", ";
        if (c == 0)
          ss << "xy.x * 0.4 + 0.5 + " << (0.07 * (i + 1));
        else if (c == 1)
          ss << "xy.y * 0.4 + 0.5 + " << (0.05 * (i + 1));
        else if (c == 2)
          ss << "f * 0.3 + " << (0.11 * (i + 1));
        else
          ss << "1.0 + 0.13 * (float)(id % 4u)";
      }
      ss << ");\n";
    }
  }
  if (!has_pos) ss << "  o._pos = float4(xy, 0.25, 1.0);\n";
  ss << "  return o;\n}\n";
  return ss.str();
}

std::string SigTypeName(const SigParam& p) {
  const int n = std::max(1, MaskComponentCount(p.mask));
  std::string type = p.component_type == D3D_REGISTER_COMPONENT_UINT32   ? "uint"
                     : p.component_type == D3D_REGISTER_COMPONENT_SINT32 ? "int"
                                                                         : "float";
  if (n > 1) type += std::to_string(n);
  return type;
}

std::string GeneratePassthroughHS(const ShaderMeta& meta) {
  const uint32_t cp = std::max(1u, meta.in_control_points);
  const std::string topo = meta.tess_domain == "isoline" ? "line" : "triangle_cw";
  std::vector<SigParam> edges, inside, user;
  for (const auto& p : meta.patch_constants) {
    const std::string up = ToUpper(p.semantic_name);
    if (up == "SV_TESSFACTOR")
      edges.push_back(p);
    else if (up == "SV_INSIDETESSFACTOR")
      inside.push_back(p);
    else
      user.push_back(p);
  }
  auto by_sem_idx = [](const SigParam& a, const SigParam& b) { return a.semantic_index < b.semantic_index; };
  std::sort(edges.begin(), edges.end(), by_sem_idx);
  std::sort(inside.begin(), inside.end(), by_sem_idx);
  auto by_reg_mask = [](const SigParam& a, const SigParam& b) {
    return (a.register_index != b.register_index) ? (a.register_index < b.register_index) : (a.mask < b.mask);
  };
  std::sort(user.begin(), user.end(), by_reg_mask);
  std::vector<bool> user_is_arr(user.size(), false);
  for (size_t i = 0; i < user.size(); ++i) {
    bool shares_reg = false;
    for (const auto& p : meta.patch_constants) {
      if (p.register_index == user[i].register_index && (p.semantic_name != user[i].semantic_name || p.semantic_index != user[i].semantic_index || p.mask != user[i].mask)) {
        shares_reg = true;
        break;
      }
    }
    user_is_arr[i] = !shares_reg && (user[i].mask != 15) && ((user[i].mask & 1) != 0);
  }

  std::ostringstream ss;
  ss << "struct HSCP {\n";
  for (size_t i = 0; i < meta.inputs.size(); ++i) {
    const auto& p = meta.inputs[i];
    const std::string up = ToUpper(p.semantic_name);
    if (up == "SV_PRIMITIVEID" || up == "SV_OUTPUTCONTROLPOINTID") continue;
    ss << "  " << SigTypeName(p) << " v" << i << " : " << p.semantic_name;
    if (p.semantic_index > 0 || !StartsWith(up, "SV_")) ss << p.semantic_index;
    ss << ";\n";
  }
  ss << "};\n";

  ss << "struct HSPatch {\n";
  if (!edges.empty()) ss << "  float edges[" << edges.size() << "] : SV_TessFactor;\n";
  if (inside.size() == 1)
    ss << "  float inside : SV_InsideTessFactor;\n";
  else if (inside.size() > 1)
    ss << "  float inside[" << inside.size() << "] : SV_InsideTessFactor;\n";
  for (size_t i = 0; i < user.size(); ++i) {
    ss << "  " << SigTypeName(user[i]) << " u" << i << (user_is_arr[i] ? "[1]" : "") << " : " << user[i].semantic_name << user[i].semantic_index << ";\n";
  }
  ss << "};\n";

  ss << "HSPatch PCF(InputPatch<HSCP, " << cp << "> ip, uint vPrim : SV_PrimitiveID) {\n";
  ss << "  HSPatch o = (HSPatch)0;\n";
  for (size_t i = 0; i < edges.size(); ++i) {
    ss << "  o.edges[" << i << "] = " << (2.0f + 0.5f * float(i)) << ";\n";
  }
  if (inside.size() == 1) {
    ss << "  o.inside = 2.5;\n";
  } else {
    for (size_t i = 0; i < inside.size(); ++i) {
      ss << "  o.inside[" << i << "] = " << (2.5f + 0.5f * float(i)) << ";\n";
    }
  }
  for (size_t i = 0; i < user.size(); ++i) {
    const auto& p = user[i];
    const int n = std::max(1, MaskComponentCount(p.mask));
    const std::string t = SigTypeName(p);
    ss << "  o.u" << i << (user_is_arr[i] ? "[0]" : "") << " = " << t << "(";
    for (int c = 0; c < n; ++c) {
      if (c) ss << ", ";
      if (p.component_type == D3D_REGISTER_COMPONENT_UINT32)
        ss << "(vPrim + " << (i * 3 + c + 1) << "u)";
      else if (p.component_type == D3D_REGISTER_COMPONENT_SINT32)
        ss << "((int)vPrim - " << (int(i) - c + 1) << ")";
      else
        ss << "((float)(vPrim + 1u) * " << (0.25f + 0.125f * float(i + c)) << ")";
    }
    ss << ");\n";
  }
  ss << "  return o;\n}\n";

  ss << "[domain(\"" << meta.tess_domain << "\")]\n"
     << "[partitioning(\"integer\")]\n"
     << "[outputtopology(\"" << topo << "\")]\n"
     << "[outputcontrolpoints(" << cp << ")]\n"
     << "[patchconstantfunc(\"PCF\")]\n"
     << "HSCP main(InputPatch<HSCP, " << cp << "> ip, uint id : SV_OutputControlPointID) {\n"
     << "  return ip[id];\n}\n";
  return ss.str();
}

std::string GenerateCompanionDS(const ShaderMeta& meta) {
  const uint32_t out_cp = std::max(1u, meta.out_control_points);
  std::vector<SigParam> edges, inside, user;
  for (const auto& p : meta.patch_constants) {
    const std::string up = ToUpper(p.semantic_name);
    if (up == "SV_TESSFACTOR")
      edges.push_back(p);
    else if (up == "SV_INSIDETESSFACTOR")
      inside.push_back(p);
    else
      user.push_back(p);
  }
  auto by_sem_idx = [](const SigParam& a, const SigParam& b) { return a.semantic_index < b.semantic_index; };
  std::sort(edges.begin(), edges.end(), by_sem_idx);
  std::sort(inside.begin(), inside.end(), by_sem_idx);
  auto by_reg_mask = [](const SigParam& a, const SigParam& b) {
    return (a.register_index != b.register_index) ? (a.register_index < b.register_index) : (a.mask < b.mask);
  };
  std::sort(user.begin(), user.end(), by_reg_mask);
  std::vector<bool> user_is_arr(user.size(), false);
  for (size_t i = 0; i < user.size(); ++i) {
    bool shares_reg = false;
    for (const auto& p : meta.patch_constants) {
      if (p.register_index == user[i].register_index && (p.semantic_name != user[i].semantic_name || p.semantic_index != user[i].semantic_index || p.mask != user[i].mask)) {
        shares_reg = true;
        break;
      }
    }
    user_is_arr[i] = !shares_reg && (user[i].mask != 15) && ((user[i].mask & 1) != 0);
  }

  const size_t patch_field_count = edges.size() + inside.size() + user.size();
  const bool emit_all_cp = (size_t(out_cp) * meta.outputs.size() + patch_field_count) <= 28;
  const std::string uv_type = (meta.tess_domain == "quad" || meta.tess_domain == "isoline") ? "float2" : "float3";

  std::ostringstream ss;
  ss << "struct DSIn {\n";
  for (size_t i = 0; i < meta.outputs.size(); ++i) {
    const auto& p = meta.outputs[i];
    const std::string up = ToUpper(p.semantic_name);
    ss << "  " << SigTypeName(p) << " c" << i << " : " << p.semantic_name;
    if (p.semantic_index > 0 || !StartsWith(up, "SV_")) ss << p.semantic_index;
    ss << ";\n";
  }
  ss << "};\n";

  ss << "struct DSPatch {\n";
  if (!edges.empty()) ss << "  float edges[" << edges.size() << "] : SV_TessFactor;\n";
  if (inside.size() == 1)
    ss << "  float inside : SV_InsideTessFactor;\n";
  else if (inside.size() > 1)
    ss << "  float inside[" << inside.size() << "] : SV_InsideTessFactor;\n";
  for (size_t i = 0; i < user.size(); ++i) {
    ss << "  " << SigTypeName(user[i]) << " u" << i << (user_is_arr[i] ? "[1]" : "") << " : " << user[i].semantic_name << user[i].semantic_index << ";\n";
  }
  ss << "};\n";

  ss << "struct DSOut {\n";
  uint32_t tc = 0;
  std::ostringstream body;
  for (size_t i = 0; i < edges.size(); ++i) {
    ss << "  float p_e" << i << " : TEXCOORD" << tc++ << ";\n";
    body << "  o.p_e" << i << " = patch.edges[" << i << "];\n";
  }
  if (inside.size() == 1) {
    ss << "  float p_in0 : TEXCOORD" << tc++ << ";\n";
    body << "  o.p_in0 = patch.inside;\n";
  } else {
    for (size_t i = 0; i < inside.size(); ++i) {
      ss << "  float p_in" << i << " : TEXCOORD" << tc++ << ";\n";
      body << "  o.p_in" << i << " = patch.inside[" << i << "];\n";
    }
  }
  for (size_t i = 0; i < user.size(); ++i) {
    ss << "  " << SigTypeName(user[i]) << " p_u" << i << " : TEXCOORD" << tc++ << ";\n";
    body << "  o.p_u" << i << " = patch.u" << i << (user_is_arr[i] ? "[0]" : "") << ";\n";
  }
  if (emit_all_cp) {
    for (uint32_t c = 0; c < out_cp; ++c) {
      for (size_t i = 0; i < meta.outputs.size(); ++i) {
        ss << "  " << SigTypeName(meta.outputs[i]) << " cp" << c << "_" << i << " : TEXCOORD" << tc++ << ";\n";
        body << "  o.cp" << c << "_" << i << " = op[" << c << "].c" << i << ";\n";
      }
    }
  } else if (!meta.outputs.empty()) {
    for (size_t i = 0; i < meta.outputs.size(); ++i) {
      const std::string t = SigTypeName(meta.outputs[i]);
      ss << "  " << t << " cp0_" << i << " : TEXCOORD" << tc++ << ";\n";
      body << "  o.cp0_" << i << " = op[0].c" << i << ";\n";
      if (out_cp > 1) {
        ss << "  " << t << " cpL_" << i << " : TEXCOORD" << tc++ << ";\n";
        body << "  o.cpL_" << i << " = op[" << (out_cp - 1) << "].c" << i << ";\n";
      }
      if (meta.outputs[i].component_type == D3D_REGISTER_COMPONENT_FLOAT32) {
        ss << "  " << t << " cpB_" << i << " : TEXCOORD" << tc++ << ";\n";
        body << "  o.cpB_" << i << " = (" << t << ")0;\n";
        body << "  [unroll] for (uint k = 0; k < " << out_cp << "u; ++k) o.cpB_" << i << " += op[k].c" << i << " * (uv.x + (float)k * 0.0625);\n";
      }
    }
  }
  ss << "  float2 domLoc : TEXCOORD" << tc++ << ";\n";
  body << "  o.domLoc = uv.xy;\n";
  ss << "};\n";

  ss << "[domain(\"" << meta.tess_domain << "\")]\n"
     << "DSOut main(DSPatch patch, " << uv_type << " uv : SV_DomainLocation, const OutputPatch<DSIn, " << out_cp << "> op) {\n"
     << "  DSOut o = (DSOut)0;\n"
     << body.str()
     << "  return o;\n}\n";
  return ss.str();
}

}  // namespace warp_verify
