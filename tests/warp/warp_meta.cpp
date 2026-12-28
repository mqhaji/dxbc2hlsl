// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "warp_common.h"

namespace warp_verify {

// -----------------------------------------------------------------------------
// Small helpers
// -----------------------------------------------------------------------------

uint64_t AlignUp(uint64_t v, uint64_t a) {
  return (v + a - 1) & ~(a - 1);
}

uint64_t SplitMix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

float RandFloat(uint64_t& s, float lo, float hi) {
  const double u = double(SplitMix64(s) >> 11) * (1.0 / 9007199254740992.0);
  return float(lo + (hi - lo) * u);
}

float MakeSafeFloat(uint64_t& s, int trial) {
  const uint64_t r = SplitMix64(s) % 10;
  if (r == 0) return trial == 0 ? 0.0f : 0.125f;
  if (r == 1) return RandFloat(s, -2.5f, -0.05f);
  if (r == 2) return RandFloat(s, 0.05f, 0.99f);
  if (r == 3) return RandFloat(s, 1.05f, 4.5f);
  return RandFloat(s, -1.5f, 2.5f);
}

std::vector<uint8_t> LoadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  const auto sz = static_cast<size_t>(f.tellg());
  std::vector<uint8_t> buf(sz);
  f.seekg(0);
  if (sz > 0) f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
  return buf;
}

uint16_t FloatToHalf(float value) {
  uint32_t f = 0;
  std::memcpy(&f, &value, 4);
  const uint32_t sign = (f >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = f & 0x007FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant = (mant | 0x00800000u) >> (1 - exp);
    return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x1000u) >> 13));
}

int16_t FloatToSnorm16(float v) {
  v = std::max(-1.0f, std::min(1.0f, v));
  return static_cast<int16_t>(std::lround(v * 32767.0f));
}

uint16_t FloatToUnorm16(float v) {
  v = std::max(0.0f, std::min(1.0f, v));
  return static_cast<uint16_t>(std::lround(v * 65535.0f));
}

int32_t OrderedFloatBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if (u & 0x80000000u) return static_cast<int32_t>(0x80000000u - u);
  return static_cast<int32_t>(u);
}

uint32_t FloatUlpDiff(float a, float b) {
  const int32_t oa = OrderedFloatBits(a);
  const int32_t ob = OrderedFloatBits(b);
  const int64_t d = static_cast<int64_t>(oa) - static_cast<int64_t>(ob);
  return static_cast<uint32_t>(d < 0 ? -d : d);
}

int MaskComponentCount(uint8_t mask) {
  int c = 0;
  for (int i = 0; i < 4; ++i)
    if (mask & (1u << i)) ++c;
  return c;
}

DXGI_FORMAT FormatForComponents(D3D_REGISTER_COMPONENT_TYPE ct, int count) {
  if (ct == D3D_REGISTER_COMPONENT_UINT32) {
    if (count == 1) return DXGI_FORMAT_R32_UINT;
    if (count == 2) return DXGI_FORMAT_R32G32_UINT;
    if (count == 3) return DXGI_FORMAT_R32G32B32_UINT;
    return DXGI_FORMAT_R32G32B32A32_UINT;
  }
  if (ct == D3D_REGISTER_COMPONENT_SINT32) {
    if (count == 1) return DXGI_FORMAT_R32_SINT;
    if (count == 2) return DXGI_FORMAT_R32G32_SINT;
    if (count == 3) return DXGI_FORMAT_R32G32B32_SINT;
    return DXGI_FORMAT_R32G32B32A32_SINT;
  }
  if (count == 1) return DXGI_FORMAT_R32_FLOAT;
  if (count == 2) return DXGI_FORMAT_R32G32_FLOAT;
  if (count == 3) return DXGI_FORMAT_R32G32B32_FLOAT;
  return DXGI_FORMAT_R32G32B32A32_FLOAT;
}

bool IsResourceFormatFloat(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R32_FLOAT:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32B32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
      return true;
    default:
      return false;
  }
}

uint32_t FormatBytesPerPixel(DXGI_FORMAT fmt) {
  switch (fmt) {
    case DXGI_FORMAT_R32G32B32A32_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_UINT:
    case DXGI_FORMAT_R32G32B32A32_SINT:
      return 16;
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R16G16B16A16_UNORM:
    case DXGI_FORMAT_R16G16B16A16_SNORM:
    case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
    case DXGI_FORMAT_R32G32_FLOAT:
    case DXGI_FORMAT_R32G32_UINT:
    case DXGI_FORMAT_R32G32_SINT:
      return 8;
    default:
      return 4;
  }
}

std::string ToUpper(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return s;
}

std::string ToLower(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

bool StartsWith(const std::string& s, const char* pfx) {
  const size_t n = std::strlen(pfx);
  return s.size() >= n && s.compare(0, n, pfx) == 0;
}

std::string Trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return {};
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

int ParseIntAfter(const std::string& s, size_t& pos) {
  bool neg = false;
  if (pos < s.size() && s[pos] == '-') {
    neg = true;
    ++pos;
  }
  int v = 0;
  bool any = false;
  while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
    v = v * 10 + (s[pos] - '0');
    ++pos;
    any = true;
  }
  return any ? (neg ? -v : v) : -1;
}

std::string FormatHR(HRESULT hr) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%08X", static_cast<unsigned>(hr));
  return buf;
}

SrvUavShape ShapeFromSrvDim(D3D_SRV_DIMENSION dim, D3D_SHADER_INPUT_TYPE t) {
  if (t == D3D_SIT_BYTEADDRESS || t == D3D_SIT_UAV_RWBYTEADDRESS) return SrvUavShape::RAW;
  if (t == D3D_SIT_STRUCTURED || t == D3D_SIT_UAV_RWSTRUCTURED || t == D3D_SIT_UAV_APPEND_STRUCTURED || t == D3D_SIT_UAV_CONSUME_STRUCTURED || t == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER)
    return SrvUavShape::STRUCTURED;
  switch (dim) {
    case D3D_SRV_DIMENSION_BUFFER:           return SrvUavShape::BUFFER;
    case D3D_SRV_DIMENSION_TEXTURE1D:        return SrvUavShape::TEX1_D;
    case D3D_SRV_DIMENSION_TEXTURE1DARRAY:   return SrvUavShape::TEX1_D_ARRAY;
    case D3D_SRV_DIMENSION_TEXTURE2D:        return SrvUavShape::TEX2_D;
    case D3D_SRV_DIMENSION_TEXTURE2DARRAY:   return SrvUavShape::TEX2_D_ARRAY;
    case D3D_SRV_DIMENSION_TEXTURE2DMS:      return SrvUavShape::TEX2_DMS;
    case D3D_SRV_DIMENSION_TEXTURE2DMSARRAY: return SrvUavShape::TEX2_DMS_ARRAY;
    case D3D_SRV_DIMENSION_TEXTURE3D:        return SrvUavShape::TEX3_D;
    case D3D_SRV_DIMENSION_TEXTURECUBE:      return SrvUavShape::TEX_CUBE;
    case D3D_SRV_DIMENSION_TEXTURECUBEARRAY: return SrvUavShape::TEX_CUBE_ARRAY;
    default:                                 return SrvUavShape::TEX2_D;
  }
}

bool IsIntOpcode(const std::string& op) {
  static const char* k_int_ops[] = {
      "iadd", "imad", "imul", "umul", "udiv", "idiv", "ineg", "iabs", "imax", "imin",
      "umax", "umin", "ishl", "ishr", "ushr", "and", "or", "xor", "not", "bfi", "ubfe",
      "ibfe", "bfrev", "countbits", "firstbit_hi", "firstbit_lo", "firstbit_shi", "msad",
      "ieq", "ine", "ilt", "ige", "ult", "uge", "itof", "utof", "itod", "utod",
      "ld_structured", "ld_raw", "store_structured", "store_raw", "ld_uav_typed",
      "store_uav_typed", "ld", "atomic_", "imm_atomic_", "switch"};
  for (const char* k : k_int_ops) {
    if (StartsWith(op, k)) return true;
  }
  return false;
}

void ParseCbRefs(const std::string& line, bool mark_int, ShaderMeta& meta) {
  size_t pos = 0;
  while (pos < line.size()) {
    size_t p_lo = line.find("cb", pos);
    size_t p_hi = line.find("CB", pos);
    pos = (p_lo == std::string::npos) ? p_hi : (p_hi == std::string::npos) ? p_lo
                                                                           : std::min(p_lo, p_hi);
    if (pos == std::string::npos) break;
    if (pos > 0 && (std::isalnum(static_cast<unsigned char>(line[pos - 1])) || line[pos - 1] == '_')) {
      pos += 2;
      continue;
    }
    size_t p = pos + 2;
    int slot = ParseIntAfter(line, p);
    if (slot < 0 || p >= line.size() || line[p] != '[') {
      pos += 2;
      continue;
    }
    ++p;
    int vec_idx = ParseIntAfter(line, p);
    if (vec_idx < 0 || p >= line.size() || line[p] != ']') {
      meta.dynamic_indexed_cb[static_cast<uint32_t>(slot)] = true;
      pos = p;
      continue;
    }
    ++p;
    // In SM 5.1 syntax CB0[arrayIdx][vecIdx], the second bracket is the vector index.
    if (p < line.size() && line[p] == '[') {
      ++p;
      vec_idx = ParseIntAfter(line, p);
      if (vec_idx < 0 || p >= line.size() || line[p] != ']') {
        meta.dynamic_indexed_cb[static_cast<uint32_t>(slot)] = true;
        pos = p;
        continue;
      }
      ++p;
    }
    if (mark_int) {
      if (p < line.size() && line[p] == '.') {
        ++p;
        while (p < line.size() && (line[p] == 'x' || line[p] == 'y' || line[p] == 'z' || line[p] == 'w')) {
          uint32_t c = line[p] == 'x' ? 0 : line[p] == 'y' ? 1
                                        : line[p] == 'z'   ? 2
                                                           : 3;
          meta.int_cb_lanes_by_slot[static_cast<uint32_t>(slot)].insert({static_cast<uint32_t>(vec_idx), c});
          ++p;
        }
      } else {
        for (uint32_t c = 0; c < 4; ++c)
          meta.int_cb_lanes_by_slot[static_cast<uint32_t>(slot)].insert({static_cast<uint32_t>(vec_idx), c});
      }
    }
    pos = p;
  }
}

D3D_RESOURCE_RETURN_TYPE ParseRetType(const std::string& tok) {
  if (tok == "sint") return D3D_RETURN_TYPE_SINT;
  if (tok == "uint") return D3D_RETURN_TYPE_UINT;
  if (tok == "unorm") return D3D_RETURN_TYPE_UNORM;
  if (tok == "snorm") return D3D_RETURN_TYPE_SNORM;
  if (tok == "double") return D3D_RETURN_TYPE_DOUBLE;
  return D3D_RETURN_TYPE_FLOAT;
}

void ParseSm51Range(const std::string& line, size_t after_token, uint32_t& reg_lo, uint32_t& count, uint32_t& space) {
  reg_lo = 0;
  count = 1;
  space = 0;
  size_t lb = line.find('[', after_token);
  size_t comma = line.find(',', after_token);
  if (lb != std::string::npos && (comma == std::string::npos || lb < comma)) {
    size_t p = lb + 1;
    int lo = ParseIntAfter(line, p);
    if (lo >= 0) reg_lo = static_cast<uint32_t>(lo);
    if (p < line.size() && line[p] == ':') {
      ++p;
      if (p < line.size() && line[p] == '*') {
        count = 0;
      } else {
        int hi = ParseIntAfter(line, p);
        if (hi >= lo) count = static_cast<uint32_t>(hi - lo + 1);
      }
    }
  } else {
    size_t p = after_token;
    int lo = ParseIntAfter(line, p);
    if (lo >= 0) reg_lo = static_cast<uint32_t>(lo);
  }
  size_t sp = line.find("space=");
  if (sp != std::string::npos) {
    size_t p = sp + 6;
    int sv = ParseIntAfter(line, p);
    if (sv >= 0) space = static_cast<uint32_t>(sv);
  }
}

void ParseDisassembly(const std::vector<uint8_t>& bc, ShaderMeta& meta) {
  ComPtr<ID3DBlob> asm_blob;
  {
    std::lock_guard<std::mutex> lk(g_compiler_mtx);
    if (FAILED(D3DDisassemble(bc.data(), bc.size(), 0, nullptr, &asm_blob)) || !asm_blob) return;
  }
  std::map<int, int> temp_from_buf_srv;  // temp reg -> tN slot from ld_indexable(buffer)
  const std::string text(static_cast<const char*>(asm_blob->GetBufferPointer()), asm_blob->GetBufferSize());
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    std::string t = Trim(line);
    if (t.empty() || StartsWith(t, "//")) continue;

    // Stage & version
    if (meta.stage == ShaderStage::UNKNOWN) {
      if (StartsWith(t, "vs_")) {
        meta.stage = ShaderStage::VS;
        meta.is_sm51 = t.find("_5_1") != std::string::npos;
        continue;
      }
      if (StartsWith(t, "ps_")) {
        meta.stage = ShaderStage::PS;
        meta.is_sm51 = t.find("_5_1") != std::string::npos;
        continue;
      }
      if (StartsWith(t, "cs_")) {
        meta.stage = ShaderStage::CS;
        meta.is_sm51 = t.find("_5_1") != std::string::npos;
        continue;
      }
      if (StartsWith(t, "gs_")) {
        meta.stage = ShaderStage::GS;
        meta.is_sm51 = t.find("_5_1") != std::string::npos;
        continue;
      }
      if (StartsWith(t, "hs_5_")) {
        meta.stage = ShaderStage::HS;
        meta.is_sm51 = t.find("_5_1") != std::string::npos;
        continue;
      }
      if (StartsWith(t, "ds_5_")) {
        meta.stage = ShaderStage::DS;
        meta.is_sm51 = t.find("_5_1") != std::string::npos;
        continue;
      }
    }
    if (StartsWith(t, "dcl_tessellator_domain")) {
      if (t.find("domain_quad") != std::string::npos)
        meta.tess_domain = "quad";
      else if (t.find("domain_isoline") != std::string::npos)
        meta.tess_domain = "isoline";
      else
        meta.tess_domain = "tri";
      continue;
    }
    if (StartsWith(t, "dcl_input_control_point_count")) {
      size_t p = 29;
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int n = ParseIntAfter(t, p);
      if (n > 0) meta.in_control_points = static_cast<uint32_t>(n);
      continue;
    }
    if (StartsWith(t, "dcl_output_control_point_count")) {
      size_t p = 30;
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int n = ParseIntAfter(t, p);
      if (n > 0) meta.out_control_points = static_cast<uint32_t>(n);
      continue;
    }
    if (StartsWith(t, "dcl_globalFlags")) {
      if (t.find("refactoringAllowed") != std::string::npos) meta.refactoring_allowed = true;
      continue;
    }
    if (t.find("{min16f}") != std::string::npos) meta.has_min16_float = true;
    if (StartsWith(t, "dcl_thread_group")) {
      size_t p = 16;
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int x = ParseIntAfter(t, p);
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int y = ParseIntAfter(t, p);
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int z = ParseIntAfter(t, p);
      if (x > 0) meta.tg_x = static_cast<uint32_t>(x);
      if (y > 0) meta.tg_y = static_cast<uint32_t>(y);
      if (z > 0) meta.tg_z = static_cast<uint32_t>(z);
      continue;
    }
    if (StartsWith(t, "dcl_inputprimitive")) {
      if (t.find("point") != std::string::npos) {
        meta.gs_topo_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
        meta.gs_topo = D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
      } else if (t.find("lineadj") != std::string::npos) {
        meta.gs_topo_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        meta.gs_topo = D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ;
      } else if (t.find("line") != std::string::npos) {
        meta.gs_topo_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        meta.gs_topo = D3D_PRIMITIVE_TOPOLOGY_LINELIST;
      } else if (t.find("triangleadj") != std::string::npos) {
        meta.gs_topo_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        meta.gs_topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ;
      } else {
        meta.gs_topo_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        meta.gs_topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
      }
      continue;
    }
    if (t.find("vInnerCoverage") != std::string::npos) meta.has_inner_coverage = true;
    if (t.find("vThreadID") != std::string::npos && t.find("vThreadIDInGroup") == std::string::npos) meta.uses_thread_or_group_id = true;
    if (t.find("vThreadGroupID") != std::string::npos) meta.uses_thread_or_group_id = true;
    if (t.find("oStencilRef") != std::string::npos) meta.has_stencil_ref = true;
    if (StartsWith(t, "dcl_output") && t.find("oDepth") != std::string::npos) meta.has_depth_out = true;

    // Constant buffers
    if (StartsWith(t, "dcl_constantbuffer")) {
      size_t p = t.find("CB");
      if (p == std::string::npos) p = t.find("cb");
      if (p != std::string::npos) {
        p += 2;
        uint32_t reg_lo = 0, count = 1, space = 0;
        if (meta.is_sm51) {
          ParseSm51Range(t, p, reg_lo, count, space);
        } else {
          int s = ParseIntAfter(t, p);
          if (s >= 0) reg_lo = static_cast<uint32_t>(s);
        }
        uint32_t vecs = 16;
        size_t lb = t.find('[', p);
        if (lb != std::string::npos) {
          // For SM 5.1 syntax: CB1[1:3][16] — take the second '[' if present
          size_t lb2 = t.find('[', lb + 1);
          size_t use_lb = (meta.is_sm51 && lb2 != std::string::npos) ? lb2 : lb;
          if (!meta.is_sm51 || lb2 != std::string::npos) {
            size_t q = use_lb + 1;
            int n = ParseIntAfter(t, q);
            if (n > 0) vecs = static_cast<uint32_t>(n);
          }
        }
        BindingKey k{BindingKind::CBV, space, reg_lo};
        auto& bi = meta.bindings[k];
        bi.kind = BindingKind::CBV;
        bi.space = space;
        bi.bind_point = reg_lo;
        bi.bind_count = count;
        bi.cb_byte_size = std::max(bi.cb_byte_size, static_cast<uint32_t>(AlignUp(vecs * 16ULL, 256)));
      }
      continue;
    }

    // Samplers
    if (StartsWith(t, "dcl_sampler")) {
      size_t p = t.find(" s", 10);
      if (p == std::string::npos) p = t.find(" S", 10);
      if (p != std::string::npos) {
        p += 2;
        uint32_t reg_lo = 0, count = 1, space = 0;
        if (meta.is_sm51) {
          ParseSm51Range(t, p, reg_lo, count, space);
        } else {
          int s = ParseIntAfter(t, p);
          if (s >= 0) reg_lo = static_cast<uint32_t>(s);
        }
        BindingKey k{BindingKind::SAMPLER, space, reg_lo};
        auto& bi = meta.bindings[k];
        bi.kind = BindingKind::SAMPLER;
        bi.space = space;
        bi.bind_point = reg_lo;
        bi.bind_count = count;
        if (t.find("mode_comparison") != std::string::npos) bi.is_comparison_sampler = true;
      }
      continue;
    }

    // Resources (SRV)
    if (StartsWith(t, "dcl_resource_")) {
      size_t p = t.rfind(' ');
      // Find token starting with t or T before space=
      size_t sp_pos = t.find("space=");
      size_t search_end = sp_pos != std::string::npos ? sp_pos : t.size();
      size_t tp = t.find_last_of(" \t", search_end > 0 ? search_end - 2 : 0);
      if (tp != std::string::npos && tp + 1 < t.size() && (t[tp + 1] == 't' || t[tp + 1] == 'T')) {
        p = tp + 2;
      } else {
        size_t ft = t.find(" t");
        if (ft == std::string::npos) ft = t.find(" T");
        if (ft == std::string::npos) continue;
        p = ft + 2;
      }
      uint32_t reg_lo = 0, count = 1, space = 0;
      if (meta.is_sm51) {
        ParseSm51Range(t, p, reg_lo, count, space);
      } else {
        int s = ParseIntAfter(t, p);
        if (s >= 0) reg_lo = static_cast<uint32_t>(s);
      }
      BindingKey k{BindingKind::SRV, space, reg_lo};
      auto& bi = meta.bindings[k];
      bi.kind = BindingKind::SRV;
      bi.space = space;
      bi.bind_point = reg_lo;
      bi.bind_count = count;
      if (StartsWith(t, "dcl_resource_raw")) {
        bi.shape = SrvUavShape::RAW;
        bi.return_type = D3D_RETURN_TYPE_UINT;
      } else if (StartsWith(t, "dcl_resource_structured")) {
        bi.shape = SrvUavShape::STRUCTURED;
        size_t cp = t.find(',');
        if (cp != std::string::npos) {
          size_t q = cp + 1;
          while (q < t.size() && t[q] == ' ') ++q;
          int st = ParseIntAfter(t, q);
          if (st > 0) bi.struct_stride = static_cast<uint32_t>(st);
        }
      } else {
        if (t.find("_texture1darray") != std::string::npos)
          bi.shape = SrvUavShape::TEX1_D_ARRAY;
        else if (t.find("_texture1d") != std::string::npos)
          bi.shape = SrvUavShape::TEX1_D;
        else if (t.find("_texture2dmsarray") != std::string::npos)
          bi.shape = SrvUavShape::TEX2_DMS_ARRAY;
        else if (t.find("_texture2dms") != std::string::npos)
          bi.shape = SrvUavShape::TEX2_DMS;
        else if (t.find("_texture2darray") != std::string::npos)
          bi.shape = SrvUavShape::TEX2_D_ARRAY;
        else if (t.find("_texture2d") != std::string::npos)
          bi.shape = SrvUavShape::TEX2_D;
        else if (t.find("_texture3d") != std::string::npos)
          bi.shape = SrvUavShape::TEX3_D;
        else if (t.find("_texturecubearray") != std::string::npos)
          bi.shape = SrvUavShape::TEX_CUBE_ARRAY;
        else if (t.find("_texturecube") != std::string::npos)
          bi.shape = SrvUavShape::TEX_CUBE;
        else if (t.find("_buffer") != std::string::npos)
          bi.shape = SrvUavShape::BUFFER;
        size_t lp = t.find('(');
        size_t rp = lp != std::string::npos ? t.find(')', lp) : std::string::npos;
        if (lp != std::string::npos && rp != std::string::npos) {
          std::string inside = t.substr(lp + 1, rp - lp - 1);
          size_t c = inside.find(',');
          bi.return_type = ParseRetType(Trim(c == std::string::npos ? inside : inside.substr(0, c)));
        }
      }
      continue;
    }

    // UAVs
    if (StartsWith(t, "dcl_uav_")) {
      size_t sp_pos = t.find("space=");
      size_t search_end = sp_pos != std::string::npos ? sp_pos : t.size();
      size_t up = t.find_last_of(" \t", search_end > 0 ? search_end - 2 : 0);
      size_t p = 0;
      if (up != std::string::npos && up + 1 < t.size() && (t[up + 1] == 'u' || t[up + 1] == 'U')) {
        p = up + 2;
      } else {
        size_t fu = t.find(" u");
        if (fu == std::string::npos) fu = t.find(" U");
        if (fu == std::string::npos) continue;
        p = fu + 2;
      }
      uint32_t reg_lo = 0, count = 1, space = 0;
      if (meta.is_sm51) {
        ParseSm51Range(t, p, reg_lo, count, space);
      } else {
        int s = ParseIntAfter(t, p);
        if (s >= 0) reg_lo = static_cast<uint32_t>(s);
      }
      BindingKey k{BindingKind::UAV, space, reg_lo};
      auto& bi = meta.bindings[k];
      bi.kind = BindingKind::UAV;
      bi.space = space;
      bi.bind_point = reg_lo;
      bi.bind_count = count;
      if (t.find("_rov") != std::string::npos) bi.is_rov = true;
      if (StartsWith(t, "dcl_uav_raw")) {
        bi.shape = SrvUavShape::RAW;
        bi.return_type = D3D_RETURN_TYPE_UINT;
      } else if (StartsWith(t, "dcl_uav_structured")) {
        bi.shape = SrvUavShape::STRUCTURED;
        if (t.find("_counter") != std::string::npos || t.find("with_counter") != std::string::npos)
          bi.is_counter_uav = true;
        size_t cp = t.find(',');
        if (cp != std::string::npos) {
          size_t q = cp + 1;
          while (q < t.size() && t[q] == ' ') ++q;
          int st = ParseIntAfter(t, q);
          if (st > 0) bi.struct_stride = static_cast<uint32_t>(st);
        }
      } else {
        if (t.find("_texture1darray") != std::string::npos)
          bi.shape = SrvUavShape::TEX1_D_ARRAY;
        else if (t.find("_texture1d") != std::string::npos)
          bi.shape = SrvUavShape::TEX1_D;
        else if (t.find("_texture2darray") != std::string::npos)
          bi.shape = SrvUavShape::TEX2_D_ARRAY;
        else if (t.find("_texture2d") != std::string::npos)
          bi.shape = SrvUavShape::TEX2_D;
        else if (t.find("_texture3d") != std::string::npos)
          bi.shape = SrvUavShape::TEX3_D;
        else if (t.find("_buffer") != std::string::npos)
          bi.shape = SrvUavShape::BUFFER;
        size_t lp = t.find('(');
        size_t rp = lp != std::string::npos ? t.find(')', lp) : std::string::npos;
        if (lp != std::string::npos && rp != std::string::npos) {
          std::string inside = t.substr(lp + 1, rp - lp - 1);
          size_t c = inside.find(',');
          bi.return_type = ParseRetType(Trim(c == std::string::npos ? inside : inside.substr(0, c)));
        }
      }
      continue;
    }

    // Instructions: detect atomic UAVs, counter ops, and integer-used CB lanes
    if (StartsWith(t, "dcl_")) continue;
    size_t sp = t.find_first_of(" \t");
    std::string op = sp == std::string::npos ? t : t.substr(0, sp);
    if (op == "store_structured" && t.find("{min16f}") != std::string::npos) {
      size_t u = t.find(" u");
      if (u == std::string::npos) u = t.find(" U");
      if (u != std::string::npos) {
        size_t q = u + 2;
        int s = ParseIntAfter(t, q);
        if (s >= 0) {
          for (auto& kv : meta.bindings) {
            if (kv.first.kind == BindingKind::UAV && kv.first.bind_point == static_cast<uint32_t>(s))
              kv.second.struct_is_float = true;
          }
        }
      }
    }
    if (StartsWith(op, "atomic_") || StartsWith(op, "imm_atomic_")) {
      const bool is_cnt = StartsWith(op, "imm_atomic_alloc") || StartsWith(op, "imm_atomic_consume");
      size_t u = t.find(" u");
      if (u == std::string::npos) u = t.find(" U");
      if (u != std::string::npos) {
        size_t q = u + 2;
        int s = ParseIntAfter(t, q);
        if (s >= 0) {
          for (auto& kv : meta.bindings) {
            if (kv.first.kind != BindingKind::UAV) continue;
            if (kv.first.bind_point == static_cast<uint32_t>(s) || (meta.is_sm51 && kv.second.shape == SrvUavShape::STRUCTURED && is_cnt)) {
              if (is_cnt)
                kv.second.is_counter_uav = true;
              else
                kv.second.is_atomic_uav = true;
            }
          }
        }
      }
    }
    if (IsIntOpcode(op)) {
      ParseCbRefs(t, true, meta);
    } else {
      ParseCbRefs(t, false, meta);
    }
    // Track Buffer<float> loads whose destination temp feeds an integer/loop comparison (e.g. light-list offset/count).
    if ((StartsWith(op, "ld_indexable") && t.find("(buffer)") != std::string::npos) || op == "ld") {
      size_t rp = t.find(") r");
      if (rp != std::string::npos)
        rp += 1;
      else
        rp = t.find(" r");
      size_t tp = t.find(", t");
      if (rp != std::string::npos && tp != std::string::npos) {
        size_t qr = rp + 2;
        int rreg = ParseIntAfter(t, qr);
        size_t qt = tp + 3;
        int treg = ParseIntAfter(t, qt);
        if (rreg >= 0 && treg >= 0) temp_from_buf_srv[rreg] = treg;
      }
    } else if (op == "ult" || op == "ilt" || op == "uge" || op == "ige") {
      size_t cp = t.find(',');
      while (cp != std::string::npos) {
        size_t rp = t.find(" r", cp);
        if (rp == std::string::npos) break;
        size_t qr = rp + 2;
        int rreg = ParseIntAfter(t, qr);
        auto it = temp_from_buf_srv.find(rreg);
        if (it != temp_from_buf_srv.end()) {
          for (auto& kv : meta.bindings) {
            if (kv.first.kind == BindingKind::SRV && kv.first.bind_point == static_cast<uint32_t>(it->second))
              kv.second.buffer_as_uint_hint = true;
          }
        }
        cp = t.find(',', rp);
      }
    }
  }
}

void ParseReflection(const std::vector<uint8_t>& bc, ShaderMeta& meta, bool capture_sigs) {
  ComPtr<ID3D12ShaderReflection> refl;
  {
    std::lock_guard<std::mutex> lk(g_compiler_mtx);
    if (FAILED(D3DReflect(bc.data(), bc.size(), IID_PPV_ARGS(&refl))) || !refl) return;
  }
  D3D12_SHADER_DESC sd = {};
  if (FAILED(refl->GetDesc(&sd))) return;

  const UINT type = D3D12_SHVER_GET_TYPE(sd.Version);
  if (type == D3D12_SHVER_VERTEX_SHADER)
    meta.stage = ShaderStage::VS;
  else if (type == D3D12_SHVER_PIXEL_SHADER)
    meta.stage = ShaderStage::PS;
  else if (type == D3D12_SHVER_COMPUTE_SHADER)
    meta.stage = ShaderStage::CS;
  else if (type == D3D12_SHVER_GEOMETRY_SHADER)
    meta.stage = ShaderStage::GS;
  else if (type == D3D12_SHVER_HULL_SHADER)
    meta.stage = ShaderStage::HS;
  else if (type == D3D12_SHVER_DOMAIN_SHADER)
    meta.stage = ShaderStage::DS;
  if (D3D12_SHVER_GET_MAJOR(sd.Version) == 5 && D3D12_SHVER_GET_MINOR(sd.Version) >= 1)
    meta.is_sm51 = true;

  if (meta.stage == ShaderStage::CS) {
    UINT x = 1, y = 1, z = 1;
    refl->GetThreadGroupSize(&x, &y, &z);
    if (x > 0 && y > 0 && z > 0) {
      meta.tg_x = x;
      meta.tg_y = y;
      meta.tg_z = z;
    }
  }

  for (UINT i = 0; i < sd.BoundResources; ++i) {
    D3D12_SHADER_INPUT_BIND_DESC bd = {};
    if (FAILED(refl->GetResourceBindingDesc(i, &bd))) continue;
    BindingKey k;
    k.space = bd.Space;
    k.bind_point = bd.BindPoint;
    if (bd.Type == D3D_SIT_CBUFFER)
      k.kind = BindingKind::CBV;
    else if (bd.Type == D3D_SIT_SAMPLER)
      k.kind = BindingKind::SAMPLER;
    else if (bd.Type == D3D_SIT_UAV_RWTYPED || bd.Type == D3D_SIT_UAV_RWSTRUCTURED || bd.Type == D3D_SIT_UAV_RWBYTEADDRESS || bd.Type == D3D_SIT_UAV_APPEND_STRUCTURED || bd.Type == D3D_SIT_UAV_CONSUME_STRUCTURED || bd.Type == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER)
      k.kind = BindingKind::UAV;
    else
      k.kind = BindingKind::SRV;

    auto& bi = meta.bindings[k];
    bi.kind = k.kind;
    bi.space = bd.Space;
    bi.bind_point = bd.BindPoint;
    bi.bind_count = (bd.BindCount == UINT_MAX) ? 0u : bd.BindCount;  // 0 = unbounded
    if (k.kind == BindingKind::SAMPLER) {
      if (bd.uFlags & D3D_SIF_COMPARISON_SAMPLER) bi.is_comparison_sampler = true;
    } else if (k.kind == BindingKind::CBV) {
      ID3D12ShaderReflectionConstantBuffer* cb = refl->GetConstantBufferByName(bd.Name);
      if (cb) {
        D3D12_SHADER_BUFFER_DESC cbd = {};
        if (SUCCEEDED(cb->GetDesc(&cbd))) {
          bi.cb_byte_size = std::max(bi.cb_byte_size, static_cast<uint32_t>(AlignUp(cbd.Size, 256)));
          for (UINT v = 0; v < cbd.Variables; ++v) {
            ID3D12ShaderReflectionVariable* var = cb->GetVariableByIndex(v);
            if (!var) continue;
            D3D12_SHADER_VARIABLE_DESC vd = {};
            if (FAILED(var->GetDesc(&vd))) continue;
            ID3D12ShaderReflectionType* vt = var->GetType();
            if (!vt) continue;
            D3D12_SHADER_TYPE_DESC td = {};
            if (FAILED(vt->GetDesc(&td))) continue;
            if (td.Type == D3D_SVT_BOOL || td.Type == D3D_SVT_INT || td.Type == D3D_SVT_UINT || td.Type == D3D_SVT_DOUBLE) {
              const uint32_t elem_sz = td.Type == D3D_SVT_DOUBLE ? 8u : 4u;
              const uint32_t count = std::max(1u, vd.Size / elem_sz);
              for (uint32_t e = 0; e < count; ++e) {
                bi.cb_scalar_types.push_back({vd.StartOffset + e * elem_sz, td.Type});
              }
            }
          }
        }
      }
    } else {
      bi.shape = ShapeFromSrvDim(bd.Dimension, bd.Type);
      if (bd.ReturnType != 0) bi.return_type = bd.ReturnType;
      if (bi.shape == SrvUavShape::STRUCTURED && bd.NumSamples > 0) bi.struct_stride = bd.NumSamples;
      if (bi.shape == SrvUavShape::STRUCTURED) {
        ID3D12ShaderReflectionConstantBuffer* sb = refl->GetConstantBufferByName(bd.Name);
        if (sb) {
          D3D12_SHADER_BUFFER_DESC sbd = {};
          if (SUCCEEDED(sb->GetDesc(&sbd)) && sbd.Variables > 0) {
            bool all_float = true;
            for (UINT v = 0; v < sbd.Variables; ++v) {
              ID3D12ShaderReflectionVariable* var = sb->GetVariableByIndex(v);
              D3D12_SHADER_TYPE_DESC td = {};
              if (!var || !var->GetType() || FAILED(var->GetType()->GetDesc(&td)) || td.Type != D3D_SVT_FLOAT) {
                all_float = false;
                break;
              }
            }
            if (all_float) bi.struct_is_float = true;
          }
        }
      }
      if (bd.Type == D3D_SIT_UAV_APPEND_STRUCTURED || bd.Type == D3D_SIT_UAV_CONSUME_STRUCTURED || bd.Type == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER)
        bi.is_counter_uav = true;
      if (bd.Type == D3D_SIT_UAV_RWTYPED && (bd.uFlags & D3D_SIF_TEXTURE_COMPONENTS)) {
        // Not exact component count, handled via atomic detection and default RGBA32.
      }
    }
  }

  if (capture_sigs) {
    meta.inputs.clear();
    meta.outputs.clear();
    for (UINT i = 0; i < sd.InputParameters; ++i) {
      D3D12_SIGNATURE_PARAMETER_DESC pd = {};
      if (FAILED(refl->GetInputParameterDesc(i, &pd))) continue;
      SigParam sp;
      sp.semantic_name = pd.SemanticName ? pd.SemanticName : "";
      sp.semantic_index = pd.SemanticIndex;
      sp.register_index = pd.Register;
      sp.mask = pd.Mask;
      sp.read_write_mask = pd.ReadWriteMask;
      sp.stream = pd.Stream;
      sp.system_value_type = pd.SystemValueType;
      sp.component_type = pd.ComponentType;
      meta.inputs.push_back(sp);
      if (sp.system_value_type == D3D_NAME_INNER_COVERAGE || ToUpper(sp.semantic_name) == "SV_INNERCOVERAGE")
        meta.has_inner_coverage = true;
    }
    for (UINT i = 0; i < sd.OutputParameters; ++i) {
      D3D12_SIGNATURE_PARAMETER_DESC pd = {};
      if (FAILED(refl->GetOutputParameterDesc(i, &pd))) continue;
      SigParam sp;
      sp.semantic_name = pd.SemanticName ? pd.SemanticName : "";
      sp.semantic_index = pd.SemanticIndex;
      sp.register_index = pd.Register;
      sp.mask = pd.Mask;
      sp.read_write_mask = pd.ReadWriteMask;
      sp.stream = pd.Stream;
      sp.system_value_type = pd.SystemValueType;
      sp.component_type = pd.ComponentType;
      meta.outputs.push_back(sp);
      const std::string up = ToUpper(sp.semantic_name);
      if (up == "SV_STENCILREF" || sp.system_value_type == D3D_NAME_STENCIL_REF) meta.has_stencil_ref = true;
      if (StartsWith(up, "SV_DEPTH") || sp.system_value_type == D3D_NAME_DEPTH || sp.system_value_type == D3D_NAME_DEPTH_GREATER_EQUAL || sp.system_value_type == D3D_NAME_DEPTH_LESS_EQUAL)
        meta.has_depth_out = true;
    }
    meta.patch_constants.clear();
    for (UINT i = 0; i < sd.PatchConstantParameters; ++i) {
      D3D12_SIGNATURE_PARAMETER_DESC pd = {};
      if (FAILED(refl->GetPatchConstantParameterDesc(i, &pd))) continue;
      SigParam sp;
      sp.semantic_name = pd.SemanticName ? pd.SemanticName : "";
      sp.semantic_index = pd.SemanticIndex;
      sp.register_index = pd.Register;
      sp.mask = pd.Mask;
      sp.read_write_mask = pd.ReadWriteMask;
      sp.stream = pd.Stream;
      sp.system_value_type = pd.SystemValueType;
      sp.component_type = pd.ComponentType;
      meta.patch_constants.push_back(sp);
    }
  }
}

void MergeBindings(ShaderMeta& dst, const ShaderMeta& src) {
  for (const auto& kv : src.bindings) {
    auto it = dst.bindings.find(kv.first);
    if (it == dst.bindings.end()) {
      dst.bindings[kv.first] = kv.second;
    } else {
      auto& a = it->second;
      const auto& b = kv.second;
      if (a.bind_count != 0 && b.bind_count == 0)
        a.bind_count = 0;
      else if (a.bind_count != 0 && b.bind_count != UINT_MAX && b.bind_count > a.bind_count)
        a.bind_count = b.bind_count;
      if (a.bind_count == UINT_MAX) a.bind_count = 0;
      a.cb_byte_size = std::max(a.cb_byte_size, b.cb_byte_size);
      if (b.struct_stride > a.struct_stride) a.struct_stride = b.struct_stride;
      a.is_comparison_sampler = a.is_comparison_sampler || b.is_comparison_sampler;
      a.is_counter_uav = a.is_counter_uav || b.is_counter_uav;
      a.is_atomic_uav = a.is_atomic_uav || b.is_atomic_uav;
      a.is_rov = a.is_rov || b.is_rov;
      a.struct_is_float = a.struct_is_float || b.struct_is_float;
      a.buffer_as_uint_hint = a.buffer_as_uint_hint || b.buffer_as_uint_hint;
      for (const auto& st : b.cb_scalar_types) a.cb_scalar_types.push_back(st);
      if (a.shape == SrvUavShape::UNKNOWN) a.shape = b.shape;
    }
  }
  for (const auto& slot_kv : src.int_cb_lanes_by_slot) {
    for (const auto& lane : slot_kv.second) {
      for (auto& bkv : dst.bindings) {
        if (bkv.first.kind == BindingKind::CBV && bkv.first.bind_point == slot_kv.first)
          bkv.second.int_cb_lanes.insert(lane);
      }
    }
  }
  for (const auto& dkv : src.dynamic_indexed_cb) {
    if (!dkv.second) continue;
    for (auto& bkv : dst.bindings) {
      if (bkv.first.kind == BindingKind::CBV && bkv.first.bind_point == dkv.first)
        bkv.second.cb_byte_size = std::max(bkv.second.cb_byte_size, 65536u);
    }
  }
}

bool FindDxbcChunk(const std::vector<uint8_t>& dxbc, const char tag[4], size_t& out_offset, size_t& out_size) {
  if (dxbc.size() < 32) return false;
  if (std::memcmp(dxbc.data(), "DXBC", 4) != 0) return false;
  uint32_t count = 0;
  std::memcpy(&count, dxbc.data() + 28, 4);
  if (32 + size_t(count) * 4 > dxbc.size()) return false;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t off = 0;
    std::memcpy(&off, dxbc.data() + 32 + i * 4, 4);
    if (size_t(off) + 8 > dxbc.size()) continue;
    if (std::memcmp(dxbc.data() + off, tag, 4) == 0) {
      uint32_t sz = 0;
      std::memcpy(&sz, dxbc.data() + off + 4, 4);
      if (size_t(off) + 8 + sz > dxbc.size()) return false;
      out_offset = size_t(off) + 8;
      out_size = sz;
      return true;
    }
  }
  return false;
}

bool HasIfceChunk(const std::vector<uint8_t>& dxbc) {
  size_t off = 0, sz = 0;
  return FindDxbcChunk(dxbc, "IFCE", off, sz);
}

IfceInfo ParseIfceChunk(const std::vector<uint8_t>& dxbc) {
  IfceInfo info;
  size_t base = 0, sz = 0;
  if (!FindDxbcChunk(dxbc, "IFCE", base, sz) || sz < 28) return info;
  const uint8_t* p = dxbc.data() + base;
  auto rd32 = [&](size_t o) -> uint32_t {
    uint32_t v = 0;
    if (o + 4 <= sz) std::memcpy(&v, p + o, 4);
    return v;
  };
  auto rd16 = [&](size_t o) -> uint16_t {
    uint16_t v = 0;
    if (o + 2 <= sz) std::memcpy(&v, p + o, 2);
    return v;
  };
  auto rd_str = [&](size_t o) -> std::string {
    if (o >= sz) return {};
    size_t end = o;
    while (end < sz && p[end] != 0) ++end;
    return std::string(reinterpret_cast<const char*>(p + o), end - o);
  };

  const uint32_t inst_count = rd32(0);
  const uint32_t type_count = rd32(4);
  const uint32_t rec_count = rd32(8);
  const uint32_t slot_count = rd32(12);
  const uint32_t inst_off = rd32(16);
  const uint32_t type_off = rd32(20);
  const uint32_t slot_off = rd32(24);
  info.slot_count = slot_count;

  info.class_types.resize(type_count);
  for (uint32_t i = 0; i < type_count; ++i) {
    const size_t o = size_t(type_off) + size_t(i) * 12;
    if (o + 12 > sz) return info;
    info.class_types[i].name = rd_str(rd32(o));
    info.class_types[i].id = uint16_t(i);
    info.class_types[i].cb_stride = rd16(o + 6);
  }

  info.class_instances.resize(inst_count);
  for (uint32_t i = 0; i < inst_count; ++i) {
    const size_t o = size_t(inst_off) + size_t(i) * 16;
    if (o + 16 > sz) return info;
    info.class_instances[i].name = rd_str(rd32(o));
    info.class_instances[i].type_id = rd16(o + 4);
    info.class_instances[i].cb_slot = rd16(o + 8);
    info.class_instances[i].cb_offset = rd16(o + 10);
  }

  info.slot_options.resize(slot_count);
  uint32_t start_slot = 0;
  for (uint32_t r = 0; r < rec_count; ++r) {
    const size_t o = size_t(slot_off) + size_t(r) * 16;
    if (o + 16 > sz) return info;
    const uint32_t span = rd32(o);
    const uint32_t count = rd32(o + 4);
    const uint32_t type_id_off = rd32(o + 8);
    const uint32_t table_id_off = rd32(o + 12);
    std::vector<std::pair<uint16_t, uint32_t>> opts;
    for (uint32_t k = 0; k < count; ++k) {
      opts.push_back({rd16(size_t(type_id_off) + size_t(k) * 2), rd32(size_t(table_id_off) + size_t(k) * 4)});
    }
    for (uint32_t s = 0; s < span && start_slot + s < slot_count; ++s) {
      info.slot_options[start_slot + s] = opts;
    }
    start_slot += span;
  }
  info.valid = true;
  return info;
}

}  // namespace warp_verify
