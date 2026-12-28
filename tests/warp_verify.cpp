#define NOMINMAX
#include <d3d11.h>
#include <d3d12.h>
#include <d3d12shader.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
#include <windows.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace {

// -----------------------------------------------------------------------------
// Small helpers
// -----------------------------------------------------------------------------

static uint64_t AlignUp(uint64_t v, uint64_t a) {
  return (v + a - 1) & ~(a - 1);
}

static uint64_t SplitMix64(uint64_t& x) {
  uint64_t z = (x += 0x9E3779B97F4A7C15ULL);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

static float RandFloat(uint64_t& s, float lo, float hi) {
  const double u = double(SplitMix64(s) >> 11) * (1.0 / 9007199254740992.0);
  return float(lo + (hi - lo) * u);
}

static float MakeSafeFloat(uint64_t& s, int trial) {
  const uint64_t r = SplitMix64(s) % 10;
  if (r == 0) return trial == 0 ? 0.0f : 0.125f;
  if (r == 1) return RandFloat(s, -2.5f, -0.05f);
  if (r == 2) return RandFloat(s, 0.05f, 0.99f);
  if (r == 3) return RandFloat(s, 1.05f, 4.5f);
  return RandFloat(s, -1.5f, 2.5f);
}

static std::vector<uint8_t> LoadFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) return {};
  const auto sz = static_cast<size_t>(f.tellg());
  std::vector<uint8_t> buf(sz);
  f.seekg(0);
  if (sz > 0) f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(sz));
  return buf;
}

static uint16_t FloatToHalf(float value) {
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

static int16_t FloatToSnorm16(float v) {
  v = std::max(-1.0f, std::min(1.0f, v));
  return static_cast<int16_t>(std::lround(v * 32767.0f));
}

static uint16_t FloatToUnorm16(float v) {
  v = std::max(0.0f, std::min(1.0f, v));
  return static_cast<uint16_t>(std::lround(v * 65535.0f));
}

static int32_t OrderedFloatBits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, 4);
  if (u & 0x80000000u) return static_cast<int32_t>(0x80000000u - u);
  return static_cast<int32_t>(u);
}

static uint32_t FloatUlpDiff(float a, float b) {
  const int32_t oa = OrderedFloatBits(a);
  const int32_t ob = OrderedFloatBits(b);
  const int64_t d = static_cast<int64_t>(oa) - static_cast<int64_t>(ob);
  return static_cast<uint32_t>(d < 0 ? -d : d);
}

static int MaskComponentCount(uint8_t mask) {
  int c = 0;
  for (int i = 0; i < 4; ++i)
    if (mask & (1u << i)) ++c;
  return c;
}

static DXGI_FORMAT FormatForComponents(D3D_REGISTER_COMPONENT_TYPE ct, int count) {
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

static bool IsResourceFormatFloat(DXGI_FORMAT fmt) {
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

static uint32_t FormatBytesPerPixel(DXGI_FORMAT fmt) {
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

static std::string ToUpper(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
  return s;
}

static std::string ToLower(std::string s) {
  for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  return s;
}

static bool StartsWith(const std::string& s, const char* pfx) {
  const size_t n = std::strlen(pfx);
  return s.size() >= n && s.compare(0, n, pfx) == 0;
}

static std::string Trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return {};
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

static int ParseIntAfter(const std::string& s, size_t& pos) {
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

static std::string FormatHR(HRESULT hr) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "0x%08X", static_cast<unsigned>(hr));
  return buf;
}

// -----------------------------------------------------------------------------
// Shader Info / Binding Metadata
// -----------------------------------------------------------------------------

enum class BindingKind { CBV,
                         SRV,
                         UAV,
                         SAMPLER };

enum class SrvUavShape {
  UNKNOWN,
  BUFFER,
  RAW,
  STRUCTURED,
  TEX1_D,
  TEX1_D_ARRAY,
  TEX2_D,
  TEX2_D_ARRAY,
  TEX2_DMS,
  TEX2_DMS_ARRAY,
  TEX3_D,
  TEX_CUBE,
  TEX_CUBE_ARRAY,
};

struct BindingKey {
  BindingKind kind = BindingKind::SRV;
  uint32_t space = 0;
  uint32_t bind_point = 0;
  bool operator<(const BindingKey& o) const {
    return std::tie(kind, space, bind_point) < std::tie(o.kind, o.space, o.bind_point);
  }
};

static std::mutex g_compiler_mtx;

struct BindingInfo {
  BindingKind kind = BindingKind::SRV;
  uint32_t space = 0;
  uint32_t bind_point = 0;
  uint32_t bind_count = 1;  // 0 = unbounded
  SrvUavShape shape = SrvUavShape::TEX2_D;
  D3D_RESOURCE_RETURN_TYPE return_type = D3D_RETURN_TYPE_FLOAT;
  uint32_t struct_stride = 16;
  uint32_t cb_byte_size = 256;
  bool is_comparison_sampler = false;
  bool is_counter_uav = false;
  bool is_atomic_uav = false;
  bool is_rov = false;
  bool struct_is_float = false;
  bool buffer_as_uint_hint = false;
  uint32_t uav_typed_components = 4;
  std::vector<std::pair<uint32_t, D3D_SHADER_VARIABLE_TYPE>> cb_scalar_types;  // (byteOffset, type)
  std::set<std::pair<uint32_t, uint32_t>> int_cb_lanes;                        // (vecIndex, comp 0..3)
};

enum class ShaderStage { UNKNOWN,
                         VS,
                         PS,
                         CS,
                         GS,
                         HS,
                         DS };

struct SigParam {
  std::string semantic_name;
  uint32_t semantic_index = 0;
  uint32_t register_index = 0;
  uint8_t mask = 0;
  uint8_t read_write_mask = 0;
  uint32_t stream = 0;
  D3D_NAME system_value_type = D3D_NAME_UNDEFINED;
  D3D_REGISTER_COMPONENT_TYPE component_type = D3D_REGISTER_COMPONENT_FLOAT32;
};

struct ShaderMeta {
  ShaderStage stage = ShaderStage::UNKNOWN;
  bool is_sm51 = false;
  bool refactoring_allowed = false;
  bool has_min16_float = false;
  bool has_inner_coverage = false;
  bool has_stencil_ref = false;
  bool has_depth_out = false;
  bool uses_thread_or_group_id = false;
  uint32_t tg_x = 1, tg_y = 1, tg_z = 1;
  D3D12_PRIMITIVE_TOPOLOGY_TYPE gs_topo_type = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  D3D12_PRIMITIVE_TOPOLOGY gs_topo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
  std::string tess_domain = "tri";
  uint32_t in_control_points = 0;
  uint32_t out_control_points = 0;
  std::vector<SigParam> patch_constants;
  std::map<BindingKey, BindingInfo> bindings;
  std::vector<SigParam> inputs;
  std::vector<SigParam> outputs;
  std::map<uint32_t, std::set<std::pair<uint32_t, uint32_t>>> int_cb_lanes_by_slot;  // orig slot -> (vec, comp)
  std::map<uint32_t, bool> dynamic_indexed_cb;
};

static SrvUavShape ShapeFromSrvDim(D3D_SRV_DIMENSION dim, D3D_SHADER_INPUT_TYPE t) {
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

static bool IsIntOpcode(const std::string& op) {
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

static void ParseCbRefs(const std::string& line, bool mark_int, ShaderMeta& meta) {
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

static D3D_RESOURCE_RETURN_TYPE ParseRetType(const std::string& tok) {
  if (tok == "sint") return D3D_RETURN_TYPE_SINT;
  if (tok == "uint") return D3D_RETURN_TYPE_UINT;
  if (tok == "unorm") return D3D_RETURN_TYPE_UNORM;
  if (tok == "snorm") return D3D_RETURN_TYPE_SNORM;
  if (tok == "double") return D3D_RETURN_TYPE_DOUBLE;
  return D3D_RETURN_TYPE_FLOAT;
}

static void ParseSm51Range(const std::string& line, size_t after_token, uint32_t& reg_lo, uint32_t& count, uint32_t& space) {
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

static void ParseDisassembly(const std::vector<uint8_t>& bc, ShaderMeta& meta) {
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

static void ParseReflection(const std::vector<uint8_t>& bc, ShaderMeta& meta, bool capture_sigs) {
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

static void MergeBindings(ShaderMeta& dst, const ShaderMeta& src) {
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

// -----------------------------------------------------------------------------
// Worker Context (1 per thread, owns D3D12 WARP device)
// -----------------------------------------------------------------------------

struct GpuBuf {
  ComPtr<ID3D12Resource> res;
  uint64_t size = 0;
};

static ComPtr<ID3D12Device> CreateD3D12Device(bool debug_layer, bool use_hardware, bool verbose = false) {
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

struct WorkerCtx {
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12CommandAllocator> alloc;
  ComPtr<ID3D12GraphicsCommandList> cmd;
  ComPtr<ID3D12Fence> fence;
  HANDLE fence_event = nullptr;
  uint64_t fence_val = 0;
  D3D12_FEATURE_DATA_D3D12_OPTIONS opts = {};
  uint32_t cbv_srv_uav_inc = 0;
  uint32_t sampler_inc = 0;
  uint32_t rtv_inc = 0;
  uint32_t dsv_inc = 0;
  bool use_hardware = false;

  ~WorkerCtx() {
    if (fence_event) CloseHandle(fence_event);
  }

  bool Init(ID3D12Device* shared_device) {
    if (!shared_device) return false;
    device = shared_device;
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts));

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) return false;
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)))) return false;
    if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd)))) return false;
    cmd->Close();
    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return false;
    fence_event = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!fence_event) return false;

    cbv_srv_uav_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    sampler_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    rtv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    dsv_inc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
    return true;
  }

  bool ResetCmd() {
    if (FAILED(alloc->Reset())) return false;
    if (FAILED(cmd->Reset(alloc.Get(), nullptr))) return false;
    return true;
  }

  bool ExecuteAndWait() {
    if (FAILED(cmd->Close())) return false;
    ID3D12CommandList* lists[] = {cmd.Get()};
    queue->ExecuteCommandLists(1, lists);
    const uint64_t val = ++fence_val;
    if (FAILED(queue->Signal(fence.Get(), val))) return false;
    if (fence->GetCompletedValue() < val) {
      if (FAILED(fence->SetEventOnCompletion(val, fence_event))) return false;
      WaitForSingleObject(fence_event, INFINITE);
    }
    return true;
  }

  ComPtr<ID3D12Resource> CreateBuffer(uint64_t size, D3D12_HEAP_TYPE heap, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heap;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = std::max<uint64_t>(4, size);
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    if (FAILED(device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, state, nullptr, IID_PPV_ARGS(&res))))
      return nullptr;
    return res;
  }

  ComPtr<ID3D12Resource> CreateUploadFilled(const void* data, uint64_t size) {
    auto buf = CreateBuffer(size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    if (!buf) return nullptr;
    void* ptr = nullptr;
    D3D12_RANGE r = {0, 0};
    if (FAILED(buf->Map(0, &r, &ptr))) return nullptr;
    if (data && size > 0) std::memcpy(ptr, data, static_cast<size_t>(size));
    buf->Unmap(0, nullptr);
    return buf;
  }

  void Barrier(ID3D12Resource* res, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    if (before == after) return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    cmd->ResourceBarrier(1, &b);
  }

  void UavBarrier(ID3D12Resource* res) {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cmd->ResourceBarrier(1, &b);
  }

  bool InitMsTexture(ID3D12Resource* tex, DXGI_FORMAT fmt, uint32_t array_size, uint32_t seed,
                     std::vector<ComPtr<ID3D12Resource>>& keep_alive) {
    const bool is_uint = fmt == DXGI_FORMAT_R32G32B32A32_UINT;
    const bool is_sint = fmt == DXGI_FORMAT_R32G32B32A32_SINT;
    const char* out_type = is_uint ? "uint4" : is_sint ? "int4"
                                                       : "float4";
    std::string ps_src;
    if (is_uint) {
      ps_src =
          "uint4 main(float4 p : SV_Position, uint s : SV_SampleIndex) : SV_Target0 {"
          " uint x = (uint)p.x; uint y = (uint)p.y; return uint4(x*3u+s+1u, y*5u+s+2u, (x^y)+s, 1u+s); }";
    } else if (is_sint) {
      ps_src =
          "int4 main(float4 p : SV_Position, uint s : SV_SampleIndex) : SV_Target0 {"
          " int x = (int)p.x; int y = (int)p.y; return int4(x-(int)s-3, y*2-(int)s, (x^y)-4, (int)s+1); }";
    } else {
      ps_src = std::string(
                   "float4 main(float4 p : SV_Position, uint s : SV_SampleIndex) : SV_Target0 {"
                   " float x = p.x / 16.0; float y = p.y / 16.0; float k = ")
               + std::to_string((seed % 7) * 0.1f + 0.1f) + "; return float4(x + k, y + s * 0.125, abs(x - y) + 0.05, 0.25 + s * 0.2); }";
    }
    const char* vs_src =
        "float4 main(uint id : SV_VertexID) : SV_Position {"
        " float2 uv = float2((id << 1) & 2, id & 2);"
        " return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); }";
    (void)out_type;
    ComPtr<ID3DBlob> vsb, psb, err;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      if (FAILED(D3DCompile(vs_src, std::strlen(vs_src), "msvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &vsb, &err))) return false;
      if (FAILED(D3DCompile(ps_src.c_str(), ps_src.size(), "msps", nullptr, nullptr, "main", "ps_5_0", 0, 0, &psb, &err))) return false;
    }

    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> rsb;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &err))) return false;
    ComPtr<ID3D12RootSignature> rs;
    ComPtr<ID3D12PipelineState> pso;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      if (FAILED(device->CreateRootSignature(0, rsb->GetBufferPointer(), rsb->GetBufferSize(), IID_PPV_ARGS(&rs)))) return false;

      D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
      psd.pRootSignature = rs.Get();
      psd.VS = {vsb->GetBufferPointer(), vsb->GetBufferSize()};
      psd.PS = {psb->GetBufferPointer(), psb->GetBufferSize()};
      psd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
      psd.SampleMask = UINT_MAX;
      psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
      psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
      psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
      psd.NumRenderTargets = 1;
      psd.RTVFormats[0] = fmt;
      psd.SampleDesc.Count = 4;
      if (FAILED(device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso)))) return false;
    }

    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    hd.NumDescriptors = array_size;
    ComPtr<ID3D12DescriptorHeap> rtv_heap;
    if (FAILED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv_heap)))) return false;

    Barrier(tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
    cmd->SetGraphicsRootSignature(rs.Get());
    cmd->SetPipelineState(pso.Get());
    D3D12_VIEWPORT vp = {0, 0, 16, 16, 0, 1};
    D3D12_RECT sc = {0, 0, 16, 16};
    cmd->RSSetViewports(1, &vp);
    cmd->RSSetScissorRects(1, &sc);
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    auto h = rtv_heap->GetCPUDescriptorHandleForHeapStart();
    for (uint32_t a = 0; a < array_size; ++a) {
      D3D12_RENDER_TARGET_VIEW_DESC rtvd = {};
      rtvd.Format = fmt;
      rtvd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
      rtvd.Texture2DMSArray.FirstArraySlice = a;
      rtvd.Texture2DMSArray.ArraySize = 1;
      device->CreateRenderTargetView(tex, &rtvd, h);
      cmd->OMSetRenderTargets(1, &h, FALSE, nullptr);
      cmd->DrawInstanced(3, 1, 0, 0);
      h.ptr += rtv_inc;
    }
    Barrier(tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    (void)keep_alive;
    // Keep shader objects alive until ExecuteAndWait returns.
    if (!ExecuteAndWait()) return false;
    return ResetCmd();
  }
};

// -----------------------------------------------------------------------------
// Resource Builders & Snapshot/Readback
// -----------------------------------------------------------------------------

static DXGI_FORMAT PickResourceFormat(const BindingInfo& bi, bool is_uav) {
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

static void FillTexelData(std::vector<uint8_t>& out, DXGI_FORMAT fmt, uint32_t count, uint64_t seed) {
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

struct UavTrack {
  BindingInfo info;
  DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
  uint32_t width = 1, height = 1, depth_or_array = 1;
  uint64_t buf_size = 0;
  uint64_t counter_offset = 0;
  bool is_buffer = false;
  ComPtr<ID3D12Resource> snapshot;
  ComPtr<ID3D12Resource> work;
  ComPtr<ID3D12Resource> readback_orig;
  ComPtr<ID3D12Resource> readback_new;
  std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps;
  uint32_t num_subresources = 1;
  UINT64 total_copy_bytes = 0;
};

struct CompareResult {
  enum Status { EXACT,
                EXACT_NAN,
                EXACT_MIN16,
                ULP_OK,
                FAIL,
                SKIP } status = EXACT;
  uint64_t total_elements = 0;
  uint64_t mismatches = 0;
  uint64_t nan_inf_matches = 0;
  uint32_t max_ulp = 0;
  double max_abs = 0.0;
  std::string detail;
};

static void MergeCompare(CompareResult& acc, const CompareResult& part) {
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

static void CompareDwords(const uint32_t* a, const uint32_t* b, size_t count, bool is_float,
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

static void CompareTextureBytes(const uint8_t* a, const uint8_t* b, uint32_t width, uint32_t height,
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

static bool BuildSoEntries(const std::vector<SigParam>& outputs,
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

static std::string GeneratePassthroughVS(const std::vector<SigParam>& ps_or_gs_inputs, bool for_gs) {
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

static std::string SigTypeName(const SigParam& p) {
  const int n = std::max(1, MaskComponentCount(p.mask));
  std::string type = p.component_type == D3D_REGISTER_COMPONENT_UINT32   ? "uint"
                     : p.component_type == D3D_REGISTER_COMPONENT_SINT32 ? "int"
                                                                         : "float";
  if (n > 1) type += std::to_string(n);
  return type;
}

static std::string GeneratePassthroughHS(const ShaderMeta& meta) {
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

static std::string GenerateCompanionDS(const ShaderMeta& meta) {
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

// -----------------------------------------------------------------------------
// D3D11 Dynamic Shader Linkage (IFCE) Verification
// -----------------------------------------------------------------------------

struct IfceClassType {
  std::string name;
  uint16_t id = 0;
  uint16_t cb_stride = 0;
};

struct IfceClassInstance {
  std::string name;
  uint16_t type_id = 0;
  uint16_t cb_slot = 0;
  uint16_t cb_offset = 0;
};

struct IfceInfo {
  bool valid = false;
  uint32_t slot_count = 0;
  std::vector<IfceClassType> class_types;
  std::vector<IfceClassInstance> class_instances;
  std::vector<std::vector<std::pair<uint16_t, uint32_t>>> slot_options;
};

static bool FindDxbcChunk(const std::vector<uint8_t>& dxbc, const char tag[4], size_t& out_offset, size_t& out_size) {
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

static bool HasIfceChunk(const std::vector<uint8_t>& dxbc) {
  size_t off = 0, sz = 0;
  return FindDxbcChunk(dxbc, "IFCE", off, sz);
}

static IfceInfo ParseIfceChunk(const std::vector<uint8_t>& dxbc) {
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

static CompareResult VerifyD3D11InterfacePair(const std::vector<uint8_t>& orig_bc, const std::vector<uint8_t>& new_bc,
                                              const ShaderMeta& meta, int trials, uint32_t max_ulp,
                                              uint32_t refactor_ulp, bool use_hardware, bool verbose) {
  CompareResult overall;
  const IfceInfo orig_ifce = ParseIfceChunk(orig_bc);
  if (!orig_ifce.valid || orig_ifce.slot_count == 0) {
    overall.status = CompareResult::SKIP;
    overall.detail = "invalid or empty IFCE chunk";
    return overall;
  }
  if (meta.stage != ShaderStage::PS) {
    overall.status = CompareResult::SKIP;
    overall.detail = "D3D11 IFCE verification only implemented for PS";
    return overall;
  }

  ComPtr<ID3D11Device> dev;
  ComPtr<ID3D11DeviceContext> ctx;
  D3D_FEATURE_LEVEL fl = D3D_FEATURE_LEVEL_11_0;
  HRESULT hr = D3D11CreateDevice(nullptr, use_hardware ? D3D_DRIVER_TYPE_HARDWARE : D3D_DRIVER_TYPE_WARP,
                                 nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "D3D11CreateDevice " + FormatHR(hr);
    return overall;
  }

  ComPtr<ID3D11ClassLinkage> orig_linkage, new_linkage;
  if (FAILED(dev->CreateClassLinkage(&orig_linkage)) || FAILED(dev->CreateClassLinkage(&new_linkage))) {
    overall.status = CompareResult::SKIP;
    overall.detail = "CreateClassLinkage failed";
    return overall;
  }

  ComPtr<ID3D11PixelShader> orig_ps, new_ps;
  hr = dev->CreatePixelShader(orig_bc.data(), orig_bc.size(), orig_linkage.Get(), &orig_ps);
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "CreatePixelShader orig " + FormatHR(hr);
    return overall;
  }
  hr = dev->CreatePixelShader(new_bc.data(), new_bc.size(), new_linkage.Get(), &new_ps);
  if (FAILED(hr)) {
    overall.status = CompareResult::FAIL;
    overall.detail = "CreatePixelShader new " + FormatHR(hr);
    return overall;
  }

  std::string vs_src = GeneratePassthroughVS(meta.inputs, false);
  ComPtr<ID3DBlob> vs_blob, err_blob;
  {
    std::lock_guard<std::mutex> lk(g_compiler_mtx);
    hr = D3DCompile(vs_src.c_str(), vs_src.size(), "ifcevs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &vs_blob, &err_blob);
  }
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "compile D3D11 passthrough VS failed";
    return overall;
  }
  ComPtr<ID3D11VertexShader> vs;
  if (FAILED(dev->CreateVertexShader(vs_blob->GetBufferPointer(), vs_blob->GetBufferSize(), nullptr, &vs))) {
    overall.status = CompareResult::SKIP;
    overall.detail = "CreateVertexShader failed";
    return overall;
  }

  constexpr UINT w = 16, h = 16;
  D3D11_TEXTURE2D_DESC rtd = {};
  rtd.Width = w;
  rtd.Height = h;
  rtd.MipLevels = 1;
  rtd.ArraySize = 1;
  rtd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
  rtd.SampleDesc.Count = 1;
  rtd.Usage = D3D11_USAGE_DEFAULT;
  rtd.BindFlags = D3D11_BIND_RENDER_TARGET;
  ComPtr<ID3D11Texture2D> rt_tex, st_orig, st_new;
  ComPtr<ID3D11RenderTargetView> rtv;
  if (FAILED(dev->CreateTexture2D(&rtd, nullptr, &rt_tex)) || FAILED(dev->CreateRenderTargetView(rt_tex.Get(), nullptr, &rtv))) {
    overall.status = CompareResult::SKIP;
    overall.detail = "Create RTV failed";
    return overall;
  }
  D3D11_TEXTURE2D_DESC stdsc = rtd;
  stdsc.Usage = D3D11_USAGE_STAGING;
  stdsc.BindFlags = 0;
  stdsc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  if (FAILED(dev->CreateTexture2D(&stdsc, nullptr, &st_orig)) || FAILED(dev->CreateTexture2D(&stdsc, nullptr, &st_new))) {
    overall.status = CompareResult::SKIP;
    overall.detail = "Create staging RT failed";
    return overall;
  }

  UINT max_srv = 0, max_samp = 0, max_cb = 0;
  for (const auto& kv : meta.bindings) {
    const auto& b = kv.second;
    if (b.kind == BindingKind::SRV)
      max_srv = std::max(max_srv, b.bind_point + std::max(1u, b.bind_count));
    else if (b.kind == BindingKind::SAMPLER)
      max_samp = std::max(max_samp, b.bind_point + std::max(1u, b.bind_count));
    else if (b.kind == BindingKind::CBV)
      max_cb = std::max(max_cb, b.bind_point + std::max(1u, b.bind_count));
  }

  std::vector<ComPtr<ID3D11ShaderResourceView>> srvs(max_srv);
  for (UINT i = 0; i < max_srv; ++i) {
    std::vector<uint8_t> texels;
    FillTexelData(texels, DXGI_FORMAT_R32G32B32A32_FLOAT, w * h, 0x1100ULL + i * 131ULL);
    D3D11_TEXTURE2D_DESC td = rtd;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init = {texels.data(), w * 16, 0};
    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(dev->CreateTexture2D(&td, &init, &tex)) || FAILED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srvs[i]))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "Create D3D11 SRV failed";
      return overall;
    }
  }
  std::vector<ID3D11ShaderResourceView*> srv_ptrs(max_srv);
  for (UINT i = 0; i < max_srv; ++i) srv_ptrs[i] = srvs[i].Get();

  std::vector<ComPtr<ID3D11SamplerState>> samps(max_samp);
  std::vector<ID3D11SamplerState*> samp_ptrs(max_samp);
  for (UINT i = 0; i < max_samp; ++i) {
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    if (FAILED(dev->CreateSamplerState(&sd, &samps[i]))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateSamplerState failed";
      return overall;
    }
    samp_ptrs[i] = samps[i].Get();
  }

  std::vector<ComPtr<ID3D11Buffer>> cbs(max_cb);
  std::vector<ID3D11Buffer*> cb_ptrs(max_cb);
  std::vector<UINT> cb_sizes(max_cb, 64);
  for (const auto& kv : meta.bindings) {
    const auto& b = kv.second;
    if (b.kind == BindingKind::CBV && b.bind_point < max_cb)
      cb_sizes[b.bind_point] = std::max<UINT>(cb_sizes[b.bind_point], static_cast<UINT>(AlignUp(std::max<UINT>(64, b.cb_byte_size), 16)));
  }
  for (UINT i = 0; i < max_cb; ++i) {
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = cb_sizes[i];
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cbs[i]))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateBuffer CB failed";
      return overall;
    }
    cb_ptrs[i] = cbs[i].Get();
  }

  D3D11_VIEWPORT vp = {0, 0, float(w), float(h), 0, 1};
  ctx->RSSetViewports(1, &vp);
  ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  ctx->IASetInputLayout(nullptr);
  ctx->VSSetShader(vs.Get(), nullptr, 0);
  ID3D11RenderTargetView* rtv_ptr = rtv.Get();
  ctx->OMSetRenderTargets(1, &rtv_ptr, nullptr);
  if (max_srv) ctx->PSSetShaderResources(0, max_srv, srv_ptrs.data());
  if (max_samp) ctx->PSSetSamplers(0, max_samp, samp_ptrs.data());
  if (max_cb) ctx->PSSetConstantBuffers(0, max_cb, cb_ptrs.data());

  const uint32_t eff_max_ulp = meta.refactoring_allowed ? std::max(max_ulp, refactor_ulp) : max_ulp;
  const int eff_trials = std::max(trials, 2);
  for (int t = 0; t < eff_trials; ++t) {
    uint64_t s = 0x51F0ULL + uint64_t(t) * 9973ULL;
    for (UINT i = 0; i < max_cb; ++i) {
      std::vector<uint8_t> data(cb_sizes[i], 0);
      for (size_t off = 0; off + 4 <= data.size(); off += 4) {
        float fv = MakeSafeFloat(s, t);
        std::memcpy(data.data() + off, &fv, 4);
      }
      if (i == 0 && data.size() >= 64) {
        uint32_t idx = uint32_t(t & 1);
        std::memcpy(data.data() + 48, &idx, 4);
      }
      ctx->UpdateSubresource(cbs[i].Get(), 0, nullptr, data.data(), 0, 0);
    }

    std::vector<ComPtr<ID3D11ClassInstance>> orig_insts(orig_ifce.slot_count), new_insts(orig_ifce.slot_count);
    std::vector<ID3D11ClassInstance*> orig_inst_ptrs(orig_ifce.slot_count), new_inst_ptrs(orig_ifce.slot_count);
    for (uint32_t slot = 0; slot < orig_ifce.slot_count; ++slot) {
      const auto& opts = orig_ifce.slot_options[slot];
      if (opts.empty()) {
        overall.status = CompareResult::SKIP;
        overall.detail = "empty IFCE slot options";
        return overall;
      }
      const auto pick = opts[(size_t(t) + size_t(slot)) % opts.size()];
      const uint16_t orig_type_id = pick.first;
      const uint32_t orig_table_id = pick.second;
      if (orig_type_id >= orig_ifce.class_types.size()) {
        overall.status = CompareResult::SKIP;
        overall.detail = "IFCE typeId out of range";
        return overall;
      }
      UINT cb_slot = 0, cb_off = 0;
      if (orig_ifce.class_types[orig_type_id].cb_stride > 0) {
        for (const auto& ci : orig_ifce.class_instances) {
          if (ci.type_id == orig_type_id && ci.cb_slot != 0xFFFFu && ci.cb_offset != 0xFFFFu) {
            cb_slot = ci.cb_slot;
            cb_off = ci.cb_offset;
            break;
          }
        }
      }
      const std::string& orig_name = orig_ifce.class_types[orig_type_id].name;
      const std::string new_name = "CFt" + std::to_string(orig_table_id);
      hr = orig_linkage->CreateClassInstance(orig_name.c_str(), cb_slot, cb_off, 0, 0, &orig_insts[slot]);
      if (FAILED(hr)) {
        overall.status = CompareResult::SKIP;
        overall.detail = "orig CreateClassInstance(" + orig_name + ") " + FormatHR(hr);
        return overall;
      }
      hr = new_linkage->CreateClassInstance(new_name.c_str(), cb_slot, cb_off, 0, 0, &new_insts[slot]);
      if (FAILED(hr)) {
        overall.status = CompareResult::FAIL;
        overall.detail = "new CreateClassInstance(" + new_name + ") " + FormatHR(hr);
        return overall;
      }
      orig_inst_ptrs[slot] = orig_insts[slot].Get();
      new_inst_ptrs[slot] = new_insts[slot].Get();
    }

    const float clr[4] = {-7.25f, 3.5f, -1.75f, 9.125f};
    ctx->ClearRenderTargetView(rtv.Get(), clr);
    ctx->PSSetShader(orig_ps.Get(), orig_inst_ptrs.data(), orig_ifce.slot_count);
    ctx->Draw(3, 0);
    ctx->CopyResource(st_orig.Get(), rt_tex.Get());

    ctx->ClearRenderTargetView(rtv.Get(), clr);
    ctx->PSSetShader(new_ps.Get(), new_inst_ptrs.data(), orig_ifce.slot_count);
    ctx->Draw(3, 0);
    ctx->CopyResource(st_new.Get(), rt_tex.Get());

    D3D11_MAPPED_SUBRESOURCE ma = {}, mb = {};
    if (FAILED(ctx->Map(st_orig.Get(), 0, D3D11_MAP_READ, 0, &ma)) || FAILED(ctx->Map(st_new.Get(), 0, D3D11_MAP_READ, 0, &mb))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "D3D11 Map staging failed";
      return overall;
    }
    CompareResult part;
    CompareTextureBytes(static_cast<const uint8_t*>(ma.pData), static_cast<const uint8_t*>(mb.pData),
                        w, h, 1, ma.RowPitch, DXGI_FORMAT_R32G32B32A32_FLOAT, eff_max_ulp,
                        meta.has_min16_float, "d3d11_rt0(t" + std::to_string(t) + ")", part);
    ctx->Unmap(st_orig.Get(), 0);
    ctx->Unmap(st_new.Get(), 0);
    MergeCompare(overall, part);
    if (overall.status == CompareResult::FAIL) break;
  }

  overall.detail = meta.refactoring_allowed ? "[d3d11 refactor]" : "[d3d11 strict]";
  if (verbose) {
    std::printf("%s  elems=%llu  nan=%llu  max_ulp=%u  max_abs=%.3e  %s\n",
                overall.status == CompareResult::EXACT ? "EXACT" : (overall.status == CompareResult::FAIL ? "FAIL" : "SKIP"),
                static_cast<unsigned long long>(overall.total_elements),
                static_cast<unsigned long long>(overall.nan_inf_matches),
                overall.max_ulp, overall.max_abs, overall.detail.c_str());
    std::fflush(stdout);
  }
  return overall;
}

// -----------------------------------------------------------------------------
// Main Pair Verification
// -----------------------------------------------------------------------------

static CompareResult VerifyPair(WorkerCtx& ctx, const std::string& orig_path, const std::string& new_path,
                                int trials, uint32_t max_ulp, uint32_t refactor_ulp, bool verbose) {
  CompareResult overall;
  const auto orig_bc = LoadFile(orig_path);
  const auto new_bc = LoadFile(new_path);
  if (orig_bc.empty() || new_bc.empty()) {
    overall.status = CompareResult::SKIP;
    overall.detail = "missing bytecode file";
    return overall;
  }

  ShaderMeta orig_meta, new_meta;
  ParseDisassembly(orig_bc, orig_meta);
  ParseReflection(orig_bc, orig_meta, true);
  ParseReflection(new_bc, new_meta, true);

  if (orig_meta.stage == ShaderStage::UNKNOWN) orig_meta.stage = new_meta.stage;
  if (orig_meta.stage == ShaderStage::UNKNOWN) {
    overall.status = CompareResult::SKIP;
    overall.detail = "unknown shader stage";
    return overall;
  }

  ShaderMeta meta = new_meta;
  meta.stage = orig_meta.stage;
  meta.is_sm51 = orig_meta.is_sm51 || new_meta.is_sm51;
  meta.refactoring_allowed = orig_meta.refactoring_allowed;
  meta.has_min16_float = orig_meta.has_min16_float;
  meta.has_inner_coverage = orig_meta.has_inner_coverage || new_meta.has_inner_coverage;
  meta.has_stencil_ref = orig_meta.has_stencil_ref || new_meta.has_stencil_ref;
  meta.has_depth_out = orig_meta.has_depth_out || new_meta.has_depth_out;
  meta.uses_thread_or_group_id = orig_meta.uses_thread_or_group_id || new_meta.uses_thread_or_group_id;
  if (orig_meta.stage == ShaderStage::CS) {
    meta.tg_x = orig_meta.tg_x;
    meta.tg_y = orig_meta.tg_y;
    meta.tg_z = orig_meta.tg_z;
  }
  meta.gs_topo_type = orig_meta.gs_topo_type;
  meta.gs_topo = orig_meta.gs_topo;
  meta.tess_domain = orig_meta.tess_domain;
  meta.in_control_points = orig_meta.in_control_points ? orig_meta.in_control_points : new_meta.in_control_points;
  meta.out_control_points = orig_meta.out_control_points ? orig_meta.out_control_points : new_meta.out_control_points;
  if (!orig_meta.patch_constants.empty()) meta.patch_constants = orig_meta.patch_constants;
  MergeBindings(meta, orig_meta);

  if (HasIfceChunk(orig_bc)) {
    return VerifyD3D11InterfacePair(orig_bc, new_bc, meta, trials, max_ulp, refactor_ulp, ctx.use_hardware, verbose);
  }

  // Build Root Signature from union of bindings.
  // Root param 0: bounded CBV/SRV/UAV table (if any)
  // Root param 1: bounded Sampler table (if any)
  // Subsequent root params: one table per unbounded range (16 backing descriptors each)
  std::vector<BindingInfo> bounded_csu, bounded_samp, unbounded_csu, unbounded_samp;
  for (const auto& kv : meta.bindings) {
    const auto& bi = kv.second;
    if (bi.kind == BindingKind::SAMPLER) {
      if (bi.bind_count == 0)
        unbounded_samp.push_back(bi);
      else
        bounded_samp.push_back(bi);
    } else {
      if (bi.bind_count == 0)
        unbounded_csu.push_back(bi);
      else
        bounded_csu.push_back(bi);
    }
  }

  uint32_t total_csu_desc = 0;
  for (const auto& b : bounded_csu) total_csu_desc += b.bind_count;
  total_csu_desc += static_cast<uint32_t>(unbounded_csu.size()) * 16u;
  uint32_t total_samp_desc = 0;
  for (const auto& b : bounded_samp) total_samp_desc += b.bind_count;
  total_samp_desc += static_cast<uint32_t>(unbounded_samp.size()) * 16u;

  std::vector<D3D12_DESCRIPTOR_RANGE1> bounded_csu_ranges, bounded_samp_ranges;
  std::vector<std::vector<D3D12_DESCRIPTOR_RANGE1>> unbounded_ranges;
  std::vector<D3D12_ROOT_PARAMETER1> root_params;
  int rp_bounded_csu = -1, rp_bounded_samp = -1;
  std::vector<std::pair<int, uint32_t>> rp_unbounded_csu, rp_unbounded_samp;

  uint32_t csu_cursor = 0;
  for (const auto& b : bounded_csu) {
    D3D12_DESCRIPTOR_RANGE1 r = {};
    r.RangeType = b.kind == BindingKind::CBV   ? D3D12_DESCRIPTOR_RANGE_TYPE_CBV
                  : b.kind == BindingKind::UAV ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                               : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    r.NumDescriptors = b.bind_count;
    r.BaseShaderRegister = b.bind_point;
    r.RegisterSpace = b.space;
    r.Flags = b.kind == BindingKind::CBV ? D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                         : D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
    r.OffsetInDescriptorsFromTableStart = csu_cursor;
    bounded_csu_ranges.push_back(r);
    csu_cursor += b.bind_count;
  }
  uint32_t samp_cursor = 0;
  for (const auto& b : bounded_samp) {
    D3D12_DESCRIPTOR_RANGE1 r = {};
    r.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    r.NumDescriptors = b.bind_count;
    r.BaseShaderRegister = b.bind_point;
    r.RegisterSpace = b.space;
    r.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_NONE;
    r.OffsetInDescriptorsFromTableStart = samp_cursor;
    bounded_samp_ranges.push_back(r);
    samp_cursor += b.bind_count;
  }

  if (!bounded_csu_ranges.empty()) {
    D3D12_ROOT_PARAMETER1 rp = {};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = static_cast<UINT>(bounded_csu_ranges.size());
    rp.DescriptorTable.pDescriptorRanges = bounded_csu_ranges.data();
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp_bounded_csu = static_cast<int>(root_params.size());
    root_params.push_back(rp);
  }
  if (!bounded_samp_ranges.empty()) {
    D3D12_ROOT_PARAMETER1 rp = {};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = static_cast<UINT>(bounded_samp_ranges.size());
    rp.DescriptorTable.pDescriptorRanges = bounded_samp_ranges.data();
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp_bounded_samp = static_cast<int>(root_params.size());
    root_params.push_back(rp);
  }

  unbounded_ranges.reserve(unbounded_csu.size() + unbounded_samp.size());
  for (const auto& b : unbounded_csu) {
    D3D12_DESCRIPTOR_RANGE1 r = {};
    r.RangeType = b.kind == BindingKind::CBV   ? D3D12_DESCRIPTOR_RANGE_TYPE_CBV
                  : b.kind == BindingKind::UAV ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                               : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    r.NumDescriptors = UINT_MAX;
    r.BaseShaderRegister = b.bind_point;
    r.RegisterSpace = b.space;
    r.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
    r.OffsetInDescriptorsFromTableStart = 0;
    unbounded_ranges.push_back({r});
    D3D12_ROOT_PARAMETER1 rp = {};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = 1;
    rp.DescriptorTable.pDescriptorRanges = unbounded_ranges.back().data();
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp_unbounded_csu.push_back({static_cast<int>(root_params.size()), csu_cursor});
    csu_cursor += 16u;
    root_params.push_back(rp);
  }
  for (const auto& b : unbounded_samp) {
    D3D12_DESCRIPTOR_RANGE1 r = {};
    r.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    r.NumDescriptors = UINT_MAX;
    r.BaseShaderRegister = b.bind_point;
    r.RegisterSpace = b.space;
    r.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
    r.OffsetInDescriptorsFromTableStart = 0;
    unbounded_ranges.push_back({r});
    D3D12_ROOT_PARAMETER1 rp = {};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = 1;
    rp.DescriptorTable.pDescriptorRanges = unbounded_ranges.back().data();
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rp_unbounded_samp.push_back({static_cast<int>(root_params.size()), samp_cursor});
    samp_cursor += 16u;
    root_params.push_back(rp);
  }

  D3D12_VERSIONED_ROOT_SIGNATURE_DESC vrsd = {};
  vrsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  vrsd.Desc_1_1.NumParameters = static_cast<UINT>(root_params.size());
  vrsd.Desc_1_1.pParameters = root_params.empty() ? nullptr : root_params.data();
  vrsd.Desc_1_1.Flags = (meta.stage == ShaderStage::CS)
                            ? D3D12_ROOT_SIGNATURE_FLAG_NONE
                            : (D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT | D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT);

  ComPtr<ID3DBlob> rs_blob, rs_err;
  HRESULT hr = S_OK;
  {
    std::lock_guard<std::mutex> lk(g_compiler_mtx);
    hr = D3D12SerializeVersionedRootSignature(&vrsd, &rs_blob, &rs_err);
  }
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "root sig serialize " + FormatHR(hr);
    return overall;
  }
  ComPtr<ID3D12RootSignature> rs;
  {
    std::lock_guard<std::mutex> lk(g_compiler_mtx);
    hr = ctx.device->CreateRootSignature(0, rs_blob->GetBufferPointer(), rs_blob->GetBufferSize(), IID_PPV_ARGS(&rs));
  }
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "CreateRootSignature " + FormatHR(hr);
    return overall;
  }

  // Create descriptor heaps
  ComPtr<ID3D12DescriptorHeap> csu_heap, samp_heap;
  if (total_csu_desc > 0) {
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = total_csu_desc;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&csu_heap)))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateDescriptorHeap CSU failed";
      return overall;
    }
  }
  if (total_samp_desc > 0) {
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    hd.NumDescriptors = total_samp_desc;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&samp_heap)))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateDescriptorHeap Sampler failed";
      return overall;
    }
  }

  // Build PSOs
  ComPtr<ID3D12PipelineState> pso_orig, pso_new;
  ComPtr<ID3DBlob> helper_vs_blob, helper_hs_blob, helper_ds_blob;
  std::vector<DXGI_FORMAT> rtv_formats;
  std::vector<D3D12_INPUT_ELEMENT_DESC> input_elems;
  std::vector<D3D12_SO_DECLARATION_ENTRY> so_entries;
  std::vector<UINT> so_strides;
  std::map<uint32_t, std::vector<bool>> stream_float_map;
  bool use_dsv = false;

  if (meta.stage == ShaderStage::CS) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.CS = {orig_bc.data(), orig_bc.size()};
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateComputePipelineState(&psd, IID_PPV_ARGS(&pso_orig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateComputePSO orig " + FormatHR(hr);
      return overall;
    }
    psd.CS = {new_bc.data(), new_bc.size()};
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateComputePipelineState(&psd, IID_PPV_ARGS(&pso_new));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateComputePSO new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::PS) {
    std::string vs_src = GeneratePassthroughVS(meta.inputs, false);
    ComPtr<ID3DBlob> err;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = D3DCompile(vs_src.c_str(), vs_src.size(), "ptvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &helper_vs_blob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile passthrough VS failed";
      return overall;
    }
    int max_rt = -1;
    for (const auto& o : meta.outputs) {
      if (ToUpper(o.semantic_name) == "SV_TARGET") max_rt = std::max(max_rt, static_cast<int>(o.semantic_index));
    }
    if (max_rt >= 0) {
      rtv_formats.assign(static_cast<size_t>(max_rt + 1), DXGI_FORMAT_R32G32B32A32_FLOAT);
      for (const auto& o : meta.outputs) {
        if (ToUpper(o.semantic_name) == "SV_TARGET") {
          rtv_formats[o.semantic_index] = FormatForComponents(o.component_type, 4);
        }
      }
    }
    use_dsv = meta.has_depth_out || meta.has_stencil_ref;

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {helper_vs_blob->GetBufferPointer(), helper_vs_blob->GetBufferSize()};
    psd.PS = {orig_bc.data(), orig_bc.size()};
    for (UINT i = 0; i < 8; ++i) psd.BlendState.RenderTarget[i].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    if (meta.has_inner_coverage && ctx.opts.ConservativeRasterizationTier != D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED)
      psd.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
    psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    psd.NumRenderTargets = static_cast<UINT>(rtv_formats.size());
    for (size_t i = 0; i < rtv_formats.size(); ++i) psd.RTVFormats[i] = rtv_formats[i];
    if (use_dsv) {
      psd.DSVFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
      psd.DepthStencilState.DepthEnable = TRUE;
      psd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
      psd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
      psd.DepthStencilState.StencilEnable = meta.has_stencil_ref ? TRUE : FALSE;
      psd.DepthStencilState.StencilWriteMask = 0xFF;
      psd.DepthStencilState.FrontFace = {D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS};
      psd.DepthStencilState.BackFace = psd.DepthStencilState.FrontFace;
    }
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_orig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(PS) orig " + FormatHR(hr);
      return overall;
    }
    psd.PS = {new_bc.data(), new_bc.size()};
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_new));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(PS) new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::VS) {
    UINT offset = 0;
    for (const auto& p : meta.inputs) {
      const std::string up = ToUpper(p.semantic_name);
      if (up == "SV_VERTEXID" || up == "SV_INSTANCEID" || up == "SV_PRIMITIVEID") continue;
      D3D12_INPUT_ELEMENT_DESC ie = {};
      ie.SemanticName = p.semantic_name.c_str();
      ie.SemanticIndex = p.semantic_index;
      ie.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
      if (p.component_type == D3D_REGISTER_COMPONENT_UINT32)
        ie.Format = DXGI_FORMAT_R32G32B32A32_UINT;
      else if (p.component_type == D3D_REGISTER_COMPONENT_SINT32)
        ie.Format = DXGI_FORMAT_R32G32B32A32_SINT;
      ie.AlignedByteOffset = offset;
      ie.InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
      input_elems.push_back(ie);
      offset += 16;
    }
    if (!BuildSoEntries(meta.outputs, so_entries, so_strides, stream_float_map)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "VS has no stream-out outputs";
      return overall;
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {orig_bc.data(), orig_bc.size()};
    psd.InputLayout = {input_elems.empty() ? nullptr : input_elems.data(), static_cast<UINT>(input_elems.size())};
    psd.StreamOutput.pSODeclaration = so_entries.data();
    psd.StreamOutput.NumEntries = static_cast<UINT>(so_entries.size());
    psd.StreamOutput.pBufferStrides = so_strides.data();
    psd.StreamOutput.NumStrides = 4;
    psd.StreamOutput.RasterizedStream = D3D12_SO_NO_RASTERIZED_STREAM;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_orig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(VS) orig " + FormatHR(hr);
      return overall;
    }
    psd.VS = {new_bc.data(), new_bc.size()};
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_new));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(VS) new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::GS) {
    std::string vs_src = GeneratePassthroughVS(meta.inputs, true);
    ComPtr<ID3DBlob> err;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = D3DCompile(vs_src.c_str(), vs_src.size(), "gsvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &helper_vs_blob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile GS passthrough VS failed";
      return overall;
    }
    if (!BuildSoEntries(meta.outputs, so_entries, so_strides, stream_float_map)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "GS has no stream-out outputs";
      return overall;
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {helper_vs_blob->GetBufferPointer(), helper_vs_blob->GetBufferSize()};
    psd.GS = {orig_bc.data(), orig_bc.size()};
    psd.StreamOutput.pSODeclaration = so_entries.data();
    psd.StreamOutput.NumEntries = static_cast<UINT>(so_entries.size());
    psd.StreamOutput.pBufferStrides = so_strides.data();
    psd.StreamOutput.NumStrides = 4;
    psd.StreamOutput.RasterizedStream = D3D12_SO_NO_RASTERIZED_STREAM;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psd.PrimitiveTopologyType = meta.gs_topo_type;
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_orig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(GS) orig " + FormatHR(hr);
      return overall;
    }
    psd.GS = {new_bc.data(), new_bc.size()};
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_new));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(GS) new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::DS) {
    std::string vs_src = GeneratePassthroughVS(meta.inputs, true);
    std::string hs_src = GeneratePassthroughHS(meta);
    ComPtr<ID3DBlob> err;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = D3DCompile(vs_src.c_str(), vs_src.size(), "dsvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &helper_vs_blob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile DS passthrough VS failed";
      return overall;
    }
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = D3DCompile(hs_src.c_str(), hs_src.size(), "dshs", nullptr, nullptr, "main", "hs_5_0", 0, 0, &helper_hs_blob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile DS passthrough HS failed: " + (err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : FormatHR(hr));
      return overall;
    }
    if (!BuildSoEntries(meta.outputs, so_entries, so_strides, stream_float_map)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "DS has no stream-out outputs";
      return overall;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {helper_vs_blob->GetBufferPointer(), helper_vs_blob->GetBufferSize()};
    psd.HS = {helper_hs_blob->GetBufferPointer(), helper_hs_blob->GetBufferSize()};
    psd.DS = {orig_bc.data(), orig_bc.size()};
    psd.StreamOutput.pSODeclaration = so_entries.data();
    psd.StreamOutput.NumEntries = static_cast<UINT>(so_entries.size());
    psd.StreamOutput.pBufferStrides = so_strides.data();
    psd.StreamOutput.NumStrides = 4;
    psd.StreamOutput.RasterizedStream = D3D12_SO_NO_RASTERIZED_STREAM;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_orig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(DS) orig " + FormatHR(hr);
      return overall;
    }
    psd.DS = {new_bc.data(), new_bc.size()};
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_new));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(DS) new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::HS) {
    std::string vs_src = GeneratePassthroughVS(meta.inputs, true);
    std::string ds_src = GenerateCompanionDS(meta);
    ComPtr<ID3DBlob> err;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = D3DCompile(vs_src.c_str(), vs_src.size(), "hsvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &helper_vs_blob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile HS passthrough VS failed";
      return overall;
    }
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = D3DCompile(ds_src.c_str(), ds_src.size(), "hsds", nullptr, nullptr, "main", "ds_5_0", 0, 0, &helper_ds_blob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile HS companion DS failed: " + (err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : FormatHR(hr));
      return overall;
    }
    std::vector<uint8_t> ds_bc(
        static_cast<const uint8_t*>(helper_ds_blob->GetBufferPointer()),
        static_cast<const uint8_t*>(helper_ds_blob->GetBufferPointer()) + helper_ds_blob->GetBufferSize());
    ShaderMeta ds_meta;
    ParseReflection(ds_bc, ds_meta, true);
    if (!BuildSoEntries(ds_meta.outputs, so_entries, so_strides, stream_float_map)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "HS companion DS has no stream-out outputs";
      return overall;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {helper_vs_blob->GetBufferPointer(), helper_vs_blob->GetBufferSize()};
    psd.HS = {orig_bc.data(), orig_bc.size()};
    psd.DS = {helper_ds_blob->GetBufferPointer(), helper_ds_blob->GetBufferSize()};
    psd.StreamOutput.pSODeclaration = so_entries.data();
    psd.StreamOutput.NumEntries = static_cast<UINT>(so_entries.size());
    psd.StreamOutput.pBufferStrides = so_strides.data();
    psd.StreamOutput.NumStrides = 4;
    psd.StreamOutput.RasterizedStream = D3D12_SO_NO_RASTERIZED_STREAM;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_orig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(HS) orig " + FormatHR(hr);
      return overall;
    }
    psd.HS = {new_bc.data(), new_bc.size()};
    {
      std::lock_guard<std::mutex> lk(g_compiler_mtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&pso_new));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(HS) new " + FormatHR(hr);
      return overall;
    }
  }

  // Allocate & populate resources for all bindings
  std::vector<ComPtr<ID3D12Resource>> keep_alive;
  std::vector<std::pair<BindingInfo, ComPtr<ID3D12Resource>>> cb_resources;
  std::vector<UavTrack> uav_tracks;

  if (!ctx.ResetCmd()) {
    overall.status = CompareResult::SKIP;
    overall.detail = "ResetCmd failed";
    return overall;
  }

  auto make_srv = [&](const BindingInfo& bi, uint32_t arr_idx, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    const uint64_t seed = 0x51A00000ULL ^ (uint64_t(bi.space) << 24) ^ (uint64_t(bi.bind_point) << 12) ^ (arr_idx * 131ULL);
    DXGI_FORMAT fmt = PickResourceFormat(bi, false);
    if (bi.shape == SrvUavShape::RAW) {
      std::vector<uint8_t> data(4096);
      uint64_t s = seed;
      for (size_t i = 0; i < 1024; ++i) {
        uint32_t v = (i % 3 == 0) ? uint32_t(SplitMix64(s) % 32u) : [&] { float f = MakeSafeFloat(s, 0); uint32_t u; std::memcpy(&u, &f, 4); return u; }();
        std::memcpy(data.data() + i * 4, &v, 4);
      }
      auto buf = ctx.CreateUploadFilled(data.data(), data.size());
      keep_alive.push_back(buf);
      D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
      sd.Format = DXGI_FORMAT_R32_TYPELESS;
      sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      sd.Buffer.NumElements = 1024;
      sd.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
      ctx.device->CreateShaderResourceView(buf.Get(), &sd, dst);
      return;
    }
    if (bi.shape == SrvUavShape::STRUCTURED) {
      const uint32_t stride = std::max(4u, bi.struct_stride);
      const uint32_t elems = 64;
      std::vector<uint8_t> data(stride * elems);
      uint64_t s = seed;
      for (size_t off = 0; off + 4 <= data.size(); off += 4) {
        uint32_t u = (off % 8 == 0) ? uint32_t(SplitMix64(s) % 16u) : [&] { float f = MakeSafeFloat(s, 0); uint32_t w; std::memcpy(&w, &f, 4); return w; }();
        std::memcpy(data.data() + off, &u, 4);
      }
      auto buf = ctx.CreateUploadFilled(data.data(), data.size());
      keep_alive.push_back(buf);
      D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
      sd.Format = DXGI_FORMAT_UNKNOWN;
      sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      sd.Buffer.NumElements = elems;
      sd.Buffer.StructureByteStride = stride;
      ctx.device->CreateShaderResourceView(buf.Get(), &sd, dst);
      return;
    }
    if (bi.shape == SrvUavShape::BUFFER) {
      std::vector<uint8_t> data;
      if (bi.buffer_as_uint_hint && fmt == DXGI_FORMAT_R32G32B32A32_FLOAT) {
        data.resize(64 * 16);
        uint64_t s = seed;
        for (size_t off = 0; off + 4 <= data.size(); off += 4) {
          uint32_t v = uint32_t(SplitMix64(s) % 4u);
          std::memcpy(data.data() + off, &v, 4);
        }
      } else {
        FillTexelData(data, fmt, 64, seed);
      }
      auto buf = ctx.CreateUploadFilled(data.data(), data.size());
      keep_alive.push_back(buf);
      D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
      sd.Format = fmt;
      sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      sd.Buffer.NumElements = 64;
      ctx.device->CreateShaderResourceView(buf.Get(), &sd, dst);
      return;
    }

    D3D12_RESOURCE_DESC td = {};
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    td.MipLevels = 1;
    td.Flags = D3D12_RESOURCE_FLAG_NONE;
    uint32_t w = 16, h = 16, d = 1;
    bool is_ms = false;
    D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
    sd.Format = fmt;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;

    switch (bi.shape) {
      case SrvUavShape::TEX1_D:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        w = 16;
        h = 1;
        d = 1;
        td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D;
        sd.Texture1D.MipLevels = 2;
        break;
      case SrvUavShape::TEX1_D_ARRAY:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        w = 16;
        h = 1;
        d = 4;
        td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY;
        sd.Texture1DArray.MipLevels = 2;
        sd.Texture1DArray.ArraySize = 4;
        break;
      case SrvUavShape::TEX2_D_ARRAY:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        w = 16;
        h = 16;
        d = 4;
        td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
        sd.Texture2DArray.MipLevels = 2;
        sd.Texture2DArray.ArraySize = 4;
        break;
      case SrvUavShape::TEX2_DMS:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        w = 16;
        h = 16;
        d = 1;
        td.SampleDesc.Count = 4;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        is_ms = true;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS;
        break;
      case SrvUavShape::TEX2_DMS_ARRAY:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        w = 16;
        h = 16;
        d = 4;
        td.SampleDesc.Count = 4;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        is_ms = true;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY;
        sd.Texture2DMSArray.ArraySize = 4;
        break;
      case SrvUavShape::TEX3_D:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        w = 8;
        h = 8;
        d = 8;
        td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        sd.Texture3D.MipLevels = 2;
        break;
      case SrvUavShape::TEX_CUBE:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        w = 8;
        h = 8;
        d = 6;
        td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        sd.TextureCube.MipLevels = 2;
        break;
      case SrvUavShape::TEX_CUBE_ARRAY:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        w = 8;
        h = 8;
        d = 12;
        td.MipLevels = 1;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY;
        sd.TextureCubeArray.MipLevels = 1;
        sd.TextureCubeArray.NumCubes = 2;
        break;
      default:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        w = 16;
        h = 16;
        d = 1;
        td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sd.Texture2D.MipLevels = 2;
        break;
    }
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = static_cast<UINT16>(d);

    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    ComPtr<ID3D12Resource> tex;
    D3D12_RESOURCE_STATES init_state = is_ms ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_COPY_DEST;
    if (FAILED(ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, init_state, nullptr, IID_PPV_ARGS(&tex))))
      return;
    keep_alive.push_back(tex);

    if (is_ms) {
      ctx.InitMsTexture(tex.Get(), fmt, d, static_cast<uint32_t>(seed), keep_alive);
    } else {
      const UINT sub_count = static_cast<UINT>(td.MipLevels) * (td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : d);
      std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(sub_count);
      std::vector<UINT> rows(sub_count);
      std::vector<UINT64> rsz(sub_count);
      UINT64 total = 0;
      ctx.device->GetCopyableFootprints(&td, 0, sub_count, 0, fps.data(), rows.data(), rsz.data(), &total);
      std::vector<uint8_t> staging(static_cast<size_t>(total), 0);
      for (UINT s_idx = 0; s_idx < sub_count; ++s_idx) {
        const auto& f = fps[s_idx];
        const uint32_t bpp = FormatBytesPerPixel(fmt);
        std::vector<uint8_t> texels;
        FillTexelData(texels, fmt, f.Footprint.Width * f.Footprint.Height * f.Footprint.Depth, seed + s_idx * 97ULL);
        for (uint32_t z = 0; z < f.Footprint.Depth; ++z) {
          for (uint32_t y = 0; y < f.Footprint.Height; ++y) {
            std::memcpy(staging.data() + f.Offset + (uint64_t(z) * f.Footprint.Height + y) * f.Footprint.RowPitch,
                        texels.data() + (uint64_t(z) * f.Footprint.Height + y) * f.Footprint.Width * bpp,
                        static_cast<size_t>(f.Footprint.Width) * bpp);
          }
        }
      }
      auto up = ctx.CreateUploadFilled(staging.data(), staging.size());
      keep_alive.push_back(up);
      for (UINT s_idx = 0; s_idx < sub_count; ++s_idx) {
        D3D12_TEXTURE_COPY_LOCATION src_loc = {};
        src_loc.pResource = up.Get();
        src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src_loc.PlacedFootprint = fps[s_idx];
        D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
        dst_loc.pResource = tex.Get();
        dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst_loc.SubresourceIndex = s_idx;
        ctx.cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
      }
      ctx.Barrier(tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    }
    ctx.device->CreateShaderResourceView(tex.Get(), &sd, dst);
  };

  auto make_uav = [&](const BindingInfo& bi, uint32_t arr_idx, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    const uint64_t seed = 0x77B00000ULL ^ (uint64_t(bi.space) << 24) ^ (uint64_t(bi.bind_point) << 12) ^ (arr_idx * 179ULL);
    UavTrack tr;
    tr.info = bi;
    tr.fmt = PickResourceFormat(bi, true);

    if (bi.shape == SrvUavShape::RAW || bi.shape == SrvUavShape::STRUCTURED || bi.shape == SrvUavShape::BUFFER) {
      tr.is_buffer = true;
      uint64_t data_bytes = 4096;
      uint32_t elems = 1024;
      uint32_t stride = 0;
      if (bi.shape == SrvUavShape::STRUCTURED) {
        stride = std::max(4u, bi.struct_stride);
        elems = 64;
        data_bytes = uint64_t(stride) * elems;
      } else if (bi.shape == SrvUavShape::BUFFER) {
        elems = 64;
        data_bytes = uint64_t(FormatBytesPerPixel(tr.fmt)) * elems;
      }
      tr.counter_offset = bi.is_counter_uav ? AlignUp(data_bytes, 4096) : 0;
      tr.buf_size = bi.is_counter_uav ? (tr.counter_offset + 4096) : AlignUp(data_bytes, 256);

      std::vector<uint8_t> init(static_cast<size_t>(tr.buf_size), 0);
      if (bi.shape == SrvUavShape::BUFFER) {
        std::vector<uint8_t> td;
        FillTexelData(td, tr.fmt, elems, seed);
        std::memcpy(init.data(), td.data(), td.size());
      } else {
        uint64_t s = seed;
        for (size_t off = 0; off + 4 <= data_bytes; off += 4) {
          uint32_t v = uint32_t(SplitMix64(s) % 16u);
          std::memcpy(init.data() + off, &v, 4);
        }
      }
      if (bi.is_counter_uav) {
        const uint32_t init_cnt = 16;
        std::memcpy(init.data() + tr.counter_offset, &init_cnt, 4);
      }
      auto up = ctx.CreateUploadFilled(init.data(), init.size());
      keep_alive.push_back(up);
      tr.snapshot = ctx.CreateBuffer(tr.buf_size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      tr.work = ctx.CreateBuffer(tr.buf_size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      tr.readback_orig = ctx.CreateBuffer(tr.buf_size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      tr.readback_new = ctx.CreateBuffer(tr.buf_size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      ctx.cmd->CopyBufferRegion(tr.snapshot.Get(), 0, up.Get(), 0, tr.buf_size);
      ctx.Barrier(tr.snapshot.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);

      D3D12_UNORDERED_ACCESS_VIEW_DESC ud = {};
      ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      ud.Format = tr.fmt;
      ud.Buffer.NumElements = elems;
      if (bi.shape == SrvUavShape::RAW) {
        ud.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
      } else if (bi.shape == SrvUavShape::STRUCTURED) {
        ud.Buffer.StructureByteStride = stride;
        ud.Buffer.CounterOffsetInBytes = tr.counter_offset;
      }
      ctx.device->CreateUnorderedAccessView(tr.work.Get(), bi.is_counter_uav ? tr.work.Get() : nullptr, &ud, dst);
      uav_tracks.push_back(std::move(tr));
      return;
    }

    D3D12_RESOURCE_DESC td = {};
    td.Format = tr.fmt;
    td.SampleDesc.Count = 1;
    td.MipLevels = 1;
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    D3D12_UNORDERED_ACCESS_VIEW_DESC ud = {};
    ud.Format = tr.fmt;
    switch (bi.shape) {
      case SrvUavShape::TEX1_D:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        tr.width = 16;
        tr.height = 1;
        tr.depth_or_array = 1;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D;
        break;
      case SrvUavShape::TEX1_D_ARRAY:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
        tr.width = 16;
        tr.height = 1;
        tr.depth_or_array = 4;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY;
        ud.Texture1DArray.ArraySize = 4;
        break;
      case SrvUavShape::TEX2_D_ARRAY:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        tr.width = 16;
        tr.height = 16;
        tr.depth_or_array = 4;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
        ud.Texture2DArray.ArraySize = 4;
        break;
      case SrvUavShape::TEX3_D:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        tr.width = 8;
        tr.height = 8;
        tr.depth_or_array = 8;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D;
        ud.Texture3D.WSize = 8;
        break;
      default:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        tr.width = 16;
        tr.height = 16;
        tr.depth_or_array = 1;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        break;
    }
    td.Width = tr.width;
    td.Height = tr.height;
    td.DepthOrArraySize = static_cast<UINT16>(tr.depth_or_array);
    D3D12_RESOURCE_DESC snap_desc = td;
    snap_desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &snap_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tr.snapshot));
    ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&tr.work));

    tr.num_subresources = (bi.shape == SrvUavShape::TEX3_D) ? 1u : tr.depth_or_array;
    tr.fps.resize(tr.num_subresources);
    std::vector<UINT> num_rows_vec(tr.num_subresources);
    std::vector<UINT64> row_size_vec(tr.num_subresources);
    ctx.device->GetCopyableFootprints(&td, 0, tr.num_subresources, 0, tr.fps.data(), num_rows_vec.data(), row_size_vec.data(), &tr.total_copy_bytes);
    const uint32_t bpp = FormatBytesPerPixel(tr.fmt);
    std::vector<uint8_t> staging(static_cast<size_t>(tr.total_copy_bytes), 0);
    for (uint32_t s = 0; s < tr.num_subresources; ++s) {
      const auto& f = tr.fps[s];
      std::vector<uint8_t> texels;
      FillTexelData(texels, tr.fmt, f.Footprint.Width * f.Footprint.Height * f.Footprint.Depth, seed + s * 97ULL);
      for (uint32_t z = 0; z < f.Footprint.Depth; ++z) {
        for (uint32_t y = 0; y < f.Footprint.Height; ++y) {
          std::memcpy(staging.data() + f.Offset + (uint64_t(z) * f.Footprint.Height + y) * f.Footprint.RowPitch,
                      texels.data() + (uint64_t(z) * f.Footprint.Height + y) * f.Footprint.Width * bpp,
                      static_cast<size_t>(f.Footprint.Width) * bpp);
        }
      }
    }
    auto up = ctx.CreateUploadFilled(staging.data(), staging.size());
    keep_alive.push_back(up);
    for (uint32_t s = 0; s < tr.num_subresources; ++s) {
      D3D12_TEXTURE_COPY_LOCATION src_loc = {};
      src_loc.pResource = up.Get();
      src_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      src_loc.PlacedFootprint = tr.fps[s];
      D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
      dst_loc.pResource = tr.snapshot.Get();
      dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      dst_loc.SubresourceIndex = s;
      ctx.cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
    }
    ctx.Barrier(tr.snapshot.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);

    tr.readback_orig = ctx.CreateBuffer(tr.total_copy_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    tr.readback_new = ctx.CreateBuffer(tr.total_copy_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    ctx.device->CreateUnorderedAccessView(tr.work.Get(), nullptr, &ud, dst);
    uav_tracks.push_back(std::move(tr));
  };

  auto make_cbv = [&](const BindingInfo& bi, uint32_t arr_idx, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    (void)arr_idx;
    auto buf = ctx.CreateBuffer(bi.cb_byte_size, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    D3D12_CONSTANT_BUFFER_VIEW_DESC cd = {};
    cd.BufferLocation = buf->GetGPUVirtualAddress();
    cd.SizeInBytes = bi.cb_byte_size;
    ctx.device->CreateConstantBufferView(&cd, dst);
    cb_resources.push_back({bi, buf});
  };

  auto make_sampler = [&](const BindingInfo& bi, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    D3D12_SAMPLER_DESC sd = {};
    sd.Filter = bi.is_comparison_sampler ? D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    sd.ComparisonFunc = bi.is_comparison_sampler ? D3D12_COMPARISON_FUNC_LESS_EQUAL : D3D12_COMPARISON_FUNC_NEVER;
    sd.MaxLOD = D3D12_FLOAT32_MAX;
    ctx.device->CreateSampler(&sd, dst);
  };

  if (csu_heap) {
    auto start = csu_heap->GetCPUDescriptorHandleForHeapStart();
    uint32_t cur = 0;
    for (const auto& b : bounded_csu) {
      for (uint32_t i = 0; i < b.bind_count; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = {start.ptr + SIZE_T(cur++) * ctx.cbv_srv_uav_inc};
        if (b.kind == BindingKind::CBV)
          make_cbv(b, i, h);
        else if (b.kind == BindingKind::UAV)
          make_uav(b, i, h);
        else
          make_srv(b, i, h);
      }
    }
    for (const auto& b : unbounded_csu) {
      for (uint32_t i = 0; i < 16u; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = {start.ptr + SIZE_T(cur++) * ctx.cbv_srv_uav_inc};
        if (b.kind == BindingKind::CBV)
          make_cbv(b, i, h);
        else if (b.kind == BindingKind::UAV)
          make_uav(b, i, h);
        else
          make_srv(b, i, h);
      }
    }
  }
  if (samp_heap) {
    auto start = samp_heap->GetCPUDescriptorHandleForHeapStart();
    uint32_t cur = 0;
    for (const auto& b : bounded_samp) {
      for (uint32_t i = 0; i < b.bind_count; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = {start.ptr + SIZE_T(cur++) * ctx.sampler_inc};
        make_sampler(b, h);
      }
    }
    for (const auto& b : unbounded_samp) {
      for (uint32_t i = 0; i < 16u; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = {start.ptr + SIZE_T(cur++) * ctx.sampler_inc};
        make_sampler(b, h);
      }
    }
  }

  // Upload resource/snapshot initializations once before trials
  if (!ctx.ExecuteAndWait()) {
    overall.status = CompareResult::SKIP;
    overall.detail = "initial upload ExecuteAndWait failed";
    return overall;
  }

  // Stage-specific output targets (RTVs / DSV / VB / SO)
  std::vector<ComPtr<ID3D12Resource>> rtv_texs, rtv_rb_orig, rtv_rb_new;
  ComPtr<ID3D12DescriptorHeap> rtv_heap, dsv_heap;
  ComPtr<ID3D12Resource> dsv_tex, dsv_rb_orig, dsv_rb_new;
  std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> rtv_fps;
  std::vector<UINT64> rtv_copy_bytes;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT dsv_fp = {};
  UINT64 dsv_copy_bytes = 0;
  constexpr uint32_t rt_w = 16, rt_h = 16;

  if (meta.stage == ShaderStage::PS) {
    if (!rtv_formats.empty()) {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
      hd.NumDescriptors = static_cast<UINT>(rtv_formats.size());
      ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtv_heap));
      auto h = rtv_heap->GetCPUDescriptorHandleForHeapStart();
      for (size_t i = 0; i < rtv_formats.size(); ++i) {
        D3D12_HEAP_PROPERTIES hp = {};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = rt_w;
        rd.Height = rt_h;
        rd.DepthOrArraySize = 1;
        rd.MipLevels = 1;
        rd.Format = rtv_formats[i];
        rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        ComPtr<ID3D12Resource> rt;
        ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&rt));
        ctx.device->CreateRenderTargetView(rt.Get(), nullptr, h);
        h.ptr += ctx.rtv_inc;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {};
        UINT nr = 0;
        UINT64 rs_sz = 0, tot = 0;
        ctx.device->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &nr, &rs_sz, &tot);
        rtv_texs.push_back(rt);
        rtv_fps.push_back(fp);
        rtv_copy_bytes.push_back(tot);
        rtv_rb_orig.push_back(ctx.CreateBuffer(tot, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
        rtv_rb_new.push_back(ctx.CreateBuffer(tot, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
      }
    }
    if (use_dsv) {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV;
      hd.NumDescriptors = 1;
      ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dsv_heap));
      D3D12_HEAP_PROPERTIES hp = {};
      hp.Type = D3D12_HEAP_TYPE_DEFAULT;
      D3D12_RESOURCE_DESC rd = {};
      rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
      rd.Width = rt_w;
      rd.Height = rt_h;
      rd.DepthOrArraySize = 1;
      rd.MipLevels = 1;
      rd.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
      rd.SampleDesc.Count = 1;
      rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
      ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_DEPTH_WRITE, nullptr, IID_PPV_ARGS(&dsv_tex));
      ctx.device->CreateDepthStencilView(dsv_tex.Get(), nullptr, dsv_heap->GetCPUDescriptorHandleForHeapStart());
      // Read back plane 0 (depth) only cleanly or copy depth+stencil via separate planes.
      D3D12_RESOURCE_DESC depth_plane_desc = rd;
      depth_plane_desc.Format = DXGI_FORMAT_R32_FLOAT;
      UINT nr = 0;
      UINT64 rs_sz = 0;
      ctx.device->GetCopyableFootprints(&rd, 0, 1, 0, &dsv_fp, &nr, &rs_sz, &dsv_copy_bytes);
      dsv_rb_orig = ctx.CreateBuffer(dsv_copy_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      dsv_rb_new = ctx.CreateBuffer(dsv_copy_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    }
  }

  // VS vertex buffer
  ComPtr<ID3D12Resource> vb;
  D3D12_VERTEX_BUFFER_VIEW vbv = {};
  if (meta.stage == ShaderStage::VS && !input_elems.empty()) {
    const uint32_t stride = static_cast<uint32_t>(input_elems.size() * 16);
    const uint32_t num_verts = 64;
    std::vector<uint8_t> vdata(static_cast<size_t>(stride) * num_verts);
    uint64_t s = 0xBEEF1234ULL;
    for (uint32_t v = 0; v < num_verts; ++v) {
      for (size_t e = 0; e < input_elems.size(); ++e) {
        uint8_t* p = vdata.data() + v * stride + e * 16;
        if (input_elems[e].Format == DXGI_FORMAT_R32G32B32A32_UINT) {
          uint32_t vals[4] = {uint32_t(SplitMix64(s) % 16u), uint32_t(SplitMix64(s) % 16u), uint32_t(SplitMix64(s) % 16u), uint32_t(SplitMix64(s) % 16u)};
          std::memcpy(p, vals, 16);
        } else if (input_elems[e].Format == DXGI_FORMAT_R32G32B32A32_SINT) {
          int32_t vals[4] = {int32_t(SplitMix64(s) % 17u) - 8, int32_t(SplitMix64(s) % 17u) - 8, int32_t(SplitMix64(s) % 17u) - 8, int32_t(SplitMix64(s) % 17u) - 8};
          std::memcpy(p, vals, 16);
        } else {
          float vals[4] = {MakeSafeFloat(s, 0), MakeSafeFloat(s, 1), MakeSafeFloat(s, 0), RandFloat(s, 0.25f, 1.5f)};
          std::memcpy(p, vals, 16);
        }
      }
    }
    vb = ctx.CreateUploadFilled(vdata.data(), vdata.size());
    vbv.BufferLocation = vb->GetGPUVirtualAddress();
    vbv.StrideInBytes = stride;
    vbv.SizeInBytes = static_cast<UINT>(vdata.size());
  }

  // SO buffers for VS / GS / DS / HS
  constexpr uint64_t so_cap = 65536;
  constexpr uint64_t so_filled_bytes = 256;
  std::vector<ComPtr<ID3D12Resource>> so_bufs, so_rb_orig, so_rb_new;
  std::vector<ComPtr<ID3D12Resource>> so_filled_bufs, so_filled_rb_orig, so_filled_rb_new;
  ComPtr<ID3D12Resource> zero_fill;
  if (meta.stage == ShaderStage::VS || meta.stage == ShaderStage::GS || meta.stage == ShaderStage::DS || meta.stage == ShaderStage::HS) {
    std::vector<uint8_t> zeros(so_cap, 0);
    zero_fill = ctx.CreateUploadFilled(zeros.data(), zeros.size());
    for (int i = 0; i < 4; ++i) {
      if (so_strides[i] == 0) {
        so_bufs.push_back(nullptr);
        so_rb_orig.push_back(nullptr);
        so_rb_new.push_back(nullptr);
        so_filled_bufs.push_back(nullptr);
        so_filled_rb_orig.push_back(nullptr);
        so_filled_rb_new.push_back(nullptr);
        continue;
      }
      so_bufs.push_back(ctx.CreateBuffer(so_cap, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON));
      so_rb_orig.push_back(ctx.CreateBuffer(so_cap, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
      so_rb_new.push_back(ctx.CreateBuffer(so_cap, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
      so_filled_bufs.push_back(ctx.CreateBuffer(so_filled_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON));
      so_filled_rb_orig.push_back(ctx.CreateBuffer(so_filled_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
      so_filled_rb_new.push_back(ctx.CreateBuffer(so_filled_bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
    }
  }

  // Run trials
  for (int trial = 0; trial < trials; ++trial) {
    // Fill CBs for this trial
    for (auto& kv : cb_resources) {
      const auto& bi = kv.first;
      std::vector<uint8_t> data(bi.cb_byte_size, 0);
      uint64_t s = 0xC0B00000ULL ^ (uint64_t(bi.space) << 24) ^ (uint64_t(bi.bind_point) << 12) ^ (uint64_t(trial) * 997ULL);
      for (size_t off = 0; off + 4 <= data.size(); off += 4) {
        float f = MakeSafeFloat(s, trial);
        std::memcpy(data.data() + off, &f, 4);
      }
      for (const auto& lane : bi.int_cb_lanes) {
        const size_t off = (static_cast<size_t>(lane.first) * 4 + lane.second) * 4;
        if (off + 4 <= data.size()) {
          uint32_t v = static_cast<uint32_t>((trial == 0 ? 2 : 3) + (SplitMix64(s) % 3u));
          std::memcpy(data.data() + off, &v, 4);
        }
      }
      for (const auto& st : bi.cb_scalar_types) {
        if (st.second == D3D_SVT_DOUBLE) {
          if (st.first + 8 <= data.size()) {
            static const double DBLS[] = {1.375, -2.625, 0.1875, 3.25, -0.75, 2.5};
            double dv = DBLS[(SplitMix64(s) + trial) % 6];
            std::memcpy(data.data() + st.first, &dv, 8);
          }
        } else if (st.first + 4 <= data.size()) {
          if (st.second == D3D_SVT_BOOL) {
            uint32_t bv = ((trial + (st.first / 4)) & 1) ? 1u : 0u;
            std::memcpy(data.data() + st.first, &bv, 4);
          } else if (st.second == D3D_SVT_INT) {
            int32_t iv = int32_t(1 + (SplitMix64(s) % 5u)) * (trial == 0 ? 1 : 1);
            std::memcpy(data.data() + st.first, &iv, 4);
          } else if (st.second == D3D_SVT_UINT) {
            uint32_t uv = uint32_t((trial == 0 ? 1 : 2) + (SplitMix64(s) % 4u));
            std::memcpy(data.data() + st.first, &uv, 4);
          }
        }
      }
      void* p = nullptr;
      D3D12_RANGE r = {0, 0};
      kv.second->Map(0, &r, &p);
      std::memcpy(p, data.data(), data.size());
      kv.second->Unmap(0, nullptr);
    }

    auto record_run = [&](bool is_orig) {
      // Reset UAVs from snapshot
      for (auto& tr : uav_tracks) {
        ctx.Barrier(tr.work.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        if (tr.is_buffer) {
          ctx.cmd->CopyBufferRegion(tr.work.Get(), 0, tr.snapshot.Get(), 0, tr.buf_size);
        } else {
          ctx.cmd->CopyResource(tr.work.Get(), tr.snapshot.Get());
        }
        ctx.Barrier(tr.work.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }

      ID3D12DescriptorHeap* heaps[2] = {};
      UINT n_heaps = 0;
      if (csu_heap) heaps[n_heaps++] = csu_heap.Get();
      if (samp_heap) heaps[n_heaps++] = samp_heap.Get();
      if (n_heaps > 0) ctx.cmd->SetDescriptorHeaps(n_heaps, heaps);

      if (meta.stage == ShaderStage::CS) {
        ctx.cmd->SetComputeRootSignature(rs.Get());
        ctx.cmd->SetPipelineState(is_orig ? pso_orig.Get() : pso_new.Get());
        if (rp_bounded_csu >= 0) ctx.cmd->SetComputeRootDescriptorTable(rp_bounded_csu, csu_heap->GetGPUDescriptorHandleForHeapStart());
        if (rp_bounded_samp >= 0) ctx.cmd->SetComputeRootDescriptorTable(rp_bounded_samp, samp_heap->GetGPUDescriptorHandleForHeapStart());
        for (const auto& u : rp_unbounded_csu) {
          D3D12_GPU_DESCRIPTOR_HANDLE gh = {csu_heap->GetGPUDescriptorHandleForHeapStart().ptr + SIZE_T(u.second) * ctx.cbv_srv_uav_inc};
          ctx.cmd->SetComputeRootDescriptorTable(u.first, gh);
        }
        for (const auto& u : rp_unbounded_samp) {
          D3D12_GPU_DESCRIPTOR_HANDLE gh = {samp_heap->GetGPUDescriptorHandleForHeapStart().ptr + SIZE_T(u.second) * ctx.sampler_inc};
          ctx.cmd->SetComputeRootDescriptorTable(u.first, gh);
        }
        const bool single_group_only = (meta.tg_x == 1 && meta.tg_y == 1 && meta.tg_z == 1 && !meta.uses_thread_or_group_id);
        const uint32_t dx = (meta.tg_x >= 32 || single_group_only) ? 1u : 2u;
        const uint32_t dy = (meta.tg_y >= 32 || meta.tg_y == 1) ? 1u : 2u;
        ctx.cmd->Dispatch(dx, dy, 1);
      } else {
        ctx.cmd->SetGraphicsRootSignature(rs.Get());
        ctx.cmd->SetPipelineState(is_orig ? pso_orig.Get() : pso_new.Get());
        if (rp_bounded_csu >= 0) ctx.cmd->SetGraphicsRootDescriptorTable(rp_bounded_csu, csu_heap->GetGPUDescriptorHandleForHeapStart());
        if (rp_bounded_samp >= 0) ctx.cmd->SetGraphicsRootDescriptorTable(rp_bounded_samp, samp_heap->GetGPUDescriptorHandleForHeapStart());
        for (const auto& u : rp_unbounded_csu) {
          D3D12_GPU_DESCRIPTOR_HANDLE gh = {csu_heap->GetGPUDescriptorHandleForHeapStart().ptr + SIZE_T(u.second) * ctx.cbv_srv_uav_inc};
          ctx.cmd->SetGraphicsRootDescriptorTable(u.first, gh);
        }
        for (const auto& u : rp_unbounded_samp) {
          D3D12_GPU_DESCRIPTOR_HANDLE gh = {samp_heap->GetGPUDescriptorHandleForHeapStart().ptr + SIZE_T(u.second) * ctx.sampler_inc};
          ctx.cmd->SetGraphicsRootDescriptorTable(u.first, gh);
        }

        if (meta.stage == ShaderStage::PS) {
          D3D12_VIEWPORT vp = {0, 0, float(rt_w), float(rt_h), 0, 1};
          D3D12_RECT sc = {0, 0, static_cast<LONG>(rt_w), static_cast<LONG>(rt_h)};
          ctx.cmd->RSSetViewports(1, &vp);
          ctx.cmd->RSSetScissorRects(1, &sc);
          ctx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
          D3D12_CPU_DESCRIPTOR_HANDLE rtv_start = rtv_heap ? rtv_heap->GetCPUDescriptorHandleForHeapStart() : D3D12_CPU_DESCRIPTOR_HANDLE{0};
          D3D12_CPU_DESCRIPTOR_HANDLE dsv_start = dsv_heap ? dsv_heap->GetCPUDescriptorHandleForHeapStart() : D3D12_CPU_DESCRIPTOR_HANDLE{0};
          ctx.cmd->OMSetRenderTargets(static_cast<UINT>(rtv_formats.size()), rtv_heap ? &rtv_start : nullptr, TRUE, use_dsv ? &dsv_start : nullptr);
          for (size_t i = 0; i < rtv_formats.size(); ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE rh = {rtv_start.ptr + i * ctx.rtv_inc};
            if (rtv_formats[i] == DXGI_FORMAT_R32G32B32A32_FLOAT) {
              const float clr[4] = {-7.25f, 3.5f, -1.75f, 9.125f};
              ctx.cmd->ClearRenderTargetView(rh, clr, 0, nullptr);
            } else {
              // Note: ClearRenderTargetView takes float bits for UINT/SINT in D3D12? Better leave cleared via sentinel float.
              const float clr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              ctx.cmd->ClearRenderTargetView(rh, clr, 0, nullptr);
            }
          }
          if (use_dsv) ctx.cmd->ClearDepthStencilView(dsv_start, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.375f, 0x5Au, 0, nullptr);
          ctx.cmd->DrawInstanced(6, 1, 0, 0);
        } else {
          // VS or GS with Stream Output
          D3D12_STREAM_OUTPUT_BUFFER_VIEW sobv[4] = {};
          for (int i = 0; i < 4; ++i) {
            if (!so_bufs[i]) continue;
            ctx.Barrier(so_bufs[i].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.Barrier(so_filled_bufs[i].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.cmd->CopyBufferRegion(so_bufs[i].Get(), 0, zero_fill.Get(), 0, so_cap);
            ctx.cmd->CopyBufferRegion(so_filled_bufs[i].Get(), 0, zero_fill.Get(), 0, so_filled_bytes);
            ctx.Barrier(so_bufs[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_STREAM_OUT);
            ctx.Barrier(so_filled_bufs[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_STREAM_OUT);
            sobv[i].BufferLocation = so_bufs[i]->GetGPUVirtualAddress();
            sobv[i].SizeInBytes = so_cap;
            sobv[i].BufferFilledSizeLocation = so_filled_bufs[i]->GetGPUVirtualAddress();
          }
          ctx.cmd->SOSetTargets(0, 4, sobv);
          if (meta.stage == ShaderStage::VS) {
            ctx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            if (vb) ctx.cmd->IASetVertexBuffers(0, 1, &vbv);
            ctx.cmd->DrawInstanced(64, 2, 0, 0);
          } else if (meta.stage == ShaderStage::DS || meta.stage == ShaderStage::HS) {
            const uint32_t cp = std::max(1u, meta.in_control_points);
            ctx.cmd->IASetPrimitiveTopology(
                static_cast<D3D_PRIMITIVE_TOPOLOGY>(D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST + cp - 1));
            ctx.cmd->DrawInstanced(cp * 2, 1, 0, 0);
          } else {
            ctx.cmd->IASetPrimitiveTopology(meta.gs_topo);
            ctx.cmd->DrawInstanced(6, 1, 0, 0);
          }
          D3D12_STREAM_OUTPUT_BUFFER_VIEW null_sobv[4] = {};
          ctx.cmd->SOSetTargets(0, 4, null_sobv);
          for (int i = 0; i < 4; ++i) {
            if (!so_bufs[i]) continue;
            ctx.Barrier(so_bufs[i].Get(), D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_SOURCE);
            ctx.Barrier(so_filled_bufs[i].Get(), D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_SOURCE);
            ctx.cmd->CopyBufferRegion((is_orig ? so_rb_orig[i] : so_rb_new[i]).Get(), 0, so_bufs[i].Get(), 0, so_cap);
            ctx.cmd->CopyBufferRegion((is_orig ? so_filled_rb_orig[i] : so_filled_rb_new[i]).Get(), 0, so_filled_bufs[i].Get(), 0, so_filled_bytes);
            ctx.Barrier(so_bufs[i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            ctx.Barrier(so_filled_bufs[i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
          }
        }
      }

      // Copy UAVs to readback
      for (auto& tr : uav_tracks) {
        ctx.UavBarrier(tr.work.Get());
        ctx.Barrier(tr.work.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        ID3D12Resource* rb = (is_orig ? tr.readback_orig : tr.readback_new).Get();
        if (tr.is_buffer) {
          ctx.cmd->CopyBufferRegion(rb, 0, tr.work.Get(), 0, tr.buf_size);
        } else {
          for (uint32_t s = 0; s < tr.num_subresources; ++s) {
            D3D12_TEXTURE_COPY_LOCATION src_loc = {};
            src_loc.pResource = tr.work.Get();
            src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
            src_loc.SubresourceIndex = s;
            D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
            dst_loc.pResource = rb;
            dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
            dst_loc.PlacedFootprint = tr.fps[s];
            ctx.cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
          }
        }
        ctx.Barrier(tr.work.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }

      // Copy RTVs / DSV to readback
      if (meta.stage == ShaderStage::PS) {
        for (size_t i = 0; i < rtv_texs.size(); ++i) {
          ctx.Barrier(rtv_texs[i].Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
          D3D12_TEXTURE_COPY_LOCATION src_loc = {};
          src_loc.pResource = rtv_texs[i].Get();
          src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
          src_loc.SubresourceIndex = 0;
          D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
          dst_loc.pResource = (is_orig ? rtv_rb_orig[i] : rtv_rb_new[i]).Get();
          dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
          dst_loc.PlacedFootprint = rtv_fps[i];
          ctx.cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
          ctx.Barrier(rtv_texs[i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        }
        if (use_dsv) {
          ctx.Barrier(dsv_tex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE);
          D3D12_TEXTURE_COPY_LOCATION src_loc = {};
          src_loc.pResource = dsv_tex.Get();
          src_loc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
          src_loc.SubresourceIndex = 0;
          D3D12_TEXTURE_COPY_LOCATION dst_loc = {};
          dst_loc.pResource = (is_orig ? dsv_rb_orig : dsv_rb_new).Get();
          dst_loc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
          dst_loc.PlacedFootprint = dsv_fp;
          ctx.cmd->CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, nullptr);
          ctx.Barrier(dsv_tex.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        }
      }
    };

    if (!ctx.ResetCmd()) {
      overall.status = CompareResult::SKIP;
      overall.detail = "ResetCmd trial orig failed";
      return overall;
    }
    record_run(true);
    if (!ctx.ExecuteAndWait()) {
      overall.status = CompareResult::SKIP;
      overall.detail = "ExecuteAndWait trial orig failed";
      return overall;
    }
    if (!ctx.ResetCmd()) {
      overall.status = CompareResult::SKIP;
      overall.detail = "ResetCmd trial new failed";
      return overall;
    }
    record_run(false);
    if (!ctx.ExecuteAndWait()) {
      overall.status = CompareResult::SKIP;
      overall.detail = "ExecuteAndWait trial new failed";
      return overall;
    }

    const uint32_t eff_max_ulp = meta.refactoring_allowed ? std::max(max_ulp, refactor_ulp) : max_ulp;
    // Compare UAVs
    for (auto& tr : uav_tracks) {
      CompareResult part;
      void* pa = nullptr;
      void* pb = nullptr;
      const uint64_t bytes = tr.is_buffer ? tr.buf_size : tr.total_copy_bytes;
      D3D12_RANGE rr = {0, static_cast<SIZE_T>(bytes)};
      tr.readback_orig->Map(0, &rr, &pa);
      tr.readback_new->Map(0, &rr, &pb);
      std::string lbl = "u" + std::to_string(tr.info.bind_point) + "(t" + std::to_string(trial) + ")";
      if (tr.is_buffer) {
        const bool is_float = ((tr.info.shape == SrvUavShape::BUFFER) && IsResourceFormatFloat(tr.fmt)) || ((tr.info.shape == SrvUavShape::STRUCTURED) && tr.info.struct_is_float);
        const size_t data_dwords = tr.info.is_counter_uav ? static_cast<size_t>(tr.counter_offset / 4) : static_cast<size_t>(bytes / 4);
        CompareDwords(static_cast<const uint32_t*>(pa), static_cast<const uint32_t*>(pb),
                      data_dwords, is_float, eff_max_ulp, meta.has_min16_float, lbl, part);
        if (tr.info.is_counter_uav) {
          uint32_t ca = 0, cb = 0;
          std::memcpy(&ca, static_cast<const uint8_t*>(pa) + tr.counter_offset, 4);
          std::memcpy(&cb, static_cast<const uint8_t*>(pb) + tr.counter_offset, 4);
          CompareDwords(&ca, &cb, 1, false, 0, false, lbl + ".counter", part);
        }
      } else {
        for (uint32_t s = 0; s < tr.num_subresources; ++s) {
          const auto& f = tr.fps[s];
          CompareTextureBytes(static_cast<const uint8_t*>(pa) + f.Offset, static_cast<const uint8_t*>(pb) + f.Offset,
                              f.Footprint.Width, f.Footprint.Height, f.Footprint.Depth, f.Footprint.RowPitch,
                              tr.fmt, eff_max_ulp, meta.has_min16_float, lbl + ".s" + std::to_string(s), part);
        }
      }
      D3D12_RANGE wr = {0, 0};
      tr.readback_orig->Unmap(0, &wr);
      tr.readback_new->Unmap(0, &wr);
      MergeCompare(overall, part);
    }

    // Compare RTVs / DSV
    if (meta.stage == ShaderStage::PS) {
      for (size_t i = 0; i < rtv_texs.size(); ++i) {
        CompareResult part;
        void* pa = nullptr;
        void* pb = nullptr;
        D3D12_RANGE rr = {0, static_cast<SIZE_T>(rtv_copy_bytes[i])};
        rtv_rb_orig[i]->Map(0, &rr, &pa);
        rtv_rb_new[i]->Map(0, &rr, &pb);
        CompareTextureBytes(static_cast<const uint8_t*>(pa), static_cast<const uint8_t*>(pb),
                            rt_w, rt_h, 1, rtv_fps[i].Footprint.RowPitch, rtv_formats[i],
                            eff_max_ulp, meta.has_min16_float, "rt" + std::to_string(i) + "(t" + std::to_string(trial) + ")", part);
        D3D12_RANGE wr = {0, 0};
        rtv_rb_orig[i]->Unmap(0, &wr);
        rtv_rb_new[i]->Unmap(0, &wr);
        MergeCompare(overall, part);
      }
      if (use_dsv) {
        CompareResult part;
        void* pa = nullptr;
        void* pb = nullptr;
        D3D12_RANGE rr = {0, static_cast<SIZE_T>(dsv_copy_bytes)};
        dsv_rb_orig->Map(0, &rr, &pa);
        dsv_rb_new->Map(0, &rr, &pb);
        CompareTextureBytes(static_cast<const uint8_t*>(pa), static_cast<const uint8_t*>(pb),
                            rt_w, rt_h, 1, dsv_fp.Footprint.RowPitch, DXGI_FORMAT_R32_FLOAT,
                            eff_max_ulp, meta.has_min16_float, "depth(t" + std::to_string(trial) + ")", part);
        D3D12_RANGE wr = {0, 0};
        dsv_rb_orig->Unmap(0, &wr);
        dsv_rb_new->Unmap(0, &wr);
        MergeCompare(overall, part);
      }
    }

    // Compare SO buffers
    if (meta.stage == ShaderStage::VS || meta.stage == ShaderStage::GS || meta.stage == ShaderStage::DS || meta.stage == ShaderStage::HS) {
      for (int i = 0; i < 4; ++i) {
        if (!so_bufs[i]) continue;
        CompareResult part;
        void* pfa = nullptr;
        void* pfb = nullptr;
        D3D12_RANGE rrf = {0, 4};
        so_filled_rb_orig[i]->Map(0, &rrf, &pfa);
        so_filled_rb_new[i]->Map(0, &rrf, &pfb);
        uint32_t fa = 0, fb = 0;
        std::memcpy(&fa, pfa, 4);
        std::memcpy(&fb, pfb, 4);
        D3D12_RANGE wr = {0, 0};
        so_filled_rb_orig[i]->Unmap(0, &wr);
        so_filled_rb_new[i]->Unmap(0, &wr);
        void* pa = nullptr;
        void* pb = nullptr;
        D3D12_RANGE rr = {0, static_cast<SIZE_T>(so_cap)};
        so_rb_orig[i]->Map(0, &rr, &pa);
        so_rb_new[i]->Map(0, &rr, &pb);
        std::string lbl = "so" + std::to_string(i) + "(t" + std::to_string(trial) + ")";
        if (fa != fb) {
          part.status = CompareResult::FAIL;
          part.mismatches = 1;
          part.detail = lbl + ".filledSize orig=" + std::to_string(fa) + " new=" + std::to_string(fb);
        } else {
          const uint32_t* da = static_cast<const uint32_t*>(pa);
          const uint32_t* db = static_cast<const uint32_t*>(pb);
          const auto& fm = stream_float_map[static_cast<uint32_t>(i)];
          const size_t stride_dwords = so_strides[i] / 4;
          const size_t total_dwords = std::min<size_t>(so_cap / 4, fa / 4);
          for (size_t d = 0; d < total_dwords; ++d) {
            bool is_f = (!fm.empty() && stride_dwords > 0) ? fm[d % stride_dwords] : true;
            CompareDwords(&da[d], &db[d], 1, is_f, eff_max_ulp, meta.has_min16_float, lbl + "[" + std::to_string(d) + "]", part);
          }
        }
        so_rb_orig[i]->Unmap(0, &wr);
        so_rb_new[i]->Unmap(0, &wr);
        MergeCompare(overall, part);
      }
    }
  }

  if (verbose && overall.status != CompareResult::FAIL && overall.status != CompareResult::SKIP) {
    const char* tag = overall.status == CompareResult::EXACT         ? "EXACT"
                      : overall.status == CompareResult::EXACT_NAN   ? "EXACT_NAN"
                      : overall.status == CompareResult::EXACT_MIN16 ? "EXACT_MIN16"
                                                                     : "ULP_OK";
    std::printf("%s  elems=%llu  nan=%llu  max_ulp=%u  max_abs=%.3e  %s  %s\n",
                tag,
                static_cast<unsigned long long>(overall.total_elements),
                static_cast<unsigned long long>(overall.nan_inf_matches),
                overall.max_ulp, overall.max_abs,
                meta.refactoring_allowed ? "[refactor]" : "[strict]",
                orig_path.c_str());
  }
  return overall;
}

static void DumpInfoQueue(ID3D12Device* dev) {
  ComPtr<ID3D12InfoQueue> iq;
  if (FAILED(dev->QueryInterface(IID_PPV_ARGS(&iq)))) return;
  const UINT64 n = iq->GetNumStoredMessagesAllowedByRetrievalFilter();
  for (UINT64 i = 0; i < n; ++i) {
    SIZE_T len = 0;
    iq->GetMessage(i, nullptr, &len);
    std::vector<uint8_t> buf(len);
    auto* msg = reinterpret_cast<D3D12_MESSAGE*>(buf.data());
    if (SUCCEEDED(iq->GetMessage(i, msg, &len)) && msg->pDescription) {
      std::fprintf(stderr, "[D3D12] %s\n", msg->pDescription);
    }
  }
  iq->ClearStoredMessages();
}

static const char* StatusName(CompareResult::Status s) {
  switch (s) {
    case CompareResult::EXACT:       return "EXACT";
    case CompareResult::EXACT_NAN:   return "EXACT_NAN";
    case CompareResult::EXACT_MIN16: return "EXACT_MIN16";
    case CompareResult::ULP_OK:      return "ULP_OK";
    case CompareResult::FAIL:        return "FAIL";
    case CompareResult::SKIP:        return "SKIP";
  }
  return "UNKNOWN";
}

}  // namespace

int main(int argc, char** argv) {
  std::string batch_file, log_path;
  std::vector<std::string> positional;
  int jobs = 4;
  int trials = 2;
  uint32_t max_ulp = 0;
  uint32_t refactor_ulp = 0;
  bool verbose = false;
  bool debug_layer = false;
  bool low_priority = false;
  bool use_hardware = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--batch" && i + 1 < argc)
      batch_file = argv[++i];
    else if (a == "--jobs" && i + 1 < argc)
      jobs = std::max(1, std::min(4, std::atoi(argv[++i])));
    else if (a == "--trials" && i + 1 < argc)
      trials = std::max(1, std::atoi(argv[++i]));
    else if (a == "--max-ulp" && i + 1 < argc)
      max_ulp = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
    else if (a == "--refactor-ulp" && i + 1 < argc)
      refactor_ulp = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
    else if (a == "--log" && i + 1 < argc)
      log_path = argv[++i];
    else if (a == "--verbose")
      verbose = true;
    else if (a == "--debug-layer")
      debug_layer = true;
    else if (a == "--low-priority")
      low_priority = true;
    else if (a == "--hardware")
      use_hardware = true;
    else
      positional.push_back(a);
  }

  if (low_priority) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
  }

  if (batch_file.empty()) {
    if (positional.size() != 2) {
      std::fprintf(stderr,
                   "Usage:\n"
                   "  warp_verify <orig.cso> <new.cso> [--trials N] [--max-ulp U] [--refactor-ulp R] [--verbose] [--debug-layer] [--hardware]\n"
                   "  warp_verify --batch <pairs.tsv> [--jobs 1..4] [--trials N] [--max-ulp U] [--refactor-ulp R] [--low-priority] [--hardware] [--log path]\n");
      return 2;
    }
    auto shared_dev = CreateD3D12Device(debug_layer, use_hardware, verbose);
    WorkerCtx ctx;
    ctx.use_hardware = use_hardware;
    if (!shared_dev || !ctx.Init(shared_dev.Get())) {
      std::fprintf(stderr, "Failed to initialize D3D12 %s device\n", use_hardware ? "hardware" : "WARP");
      return 1;
    }
    auto r = VerifyPair(ctx, positional[0], positional[1], trials, max_ulp, refactor_ulp, verbose);
    if (debug_layer) DumpInfoQueue(ctx.device.Get());
    if (!verbose || r.status == CompareResult::FAIL || r.status == CompareResult::SKIP) {
      std::printf("%s  elems=%llu  mismatches=%llu  nan=%llu  max_ulp=%u  max_abs=%.3e  %s  %s\n",
                  StatusName(r.status),
                  static_cast<unsigned long long>(r.total_elements),
                  static_cast<unsigned long long>(r.mismatches),
                  static_cast<unsigned long long>(r.nan_inf_matches),
                  r.max_ulp, r.max_abs,
                  r.detail.c_str(), positional[0].c_str());
    }
    return (r.status == CompareResult::FAIL || r.status == CompareResult::SKIP) ? 1 : 0;
  }

  std::ifstream in(batch_file);
  if (!in) {
    std::fprintf(stderr, "Failed to open batch file: %s\n", batch_file.c_str());
    return 2;
  }
  std::vector<std::pair<std::string, std::string>> pairs;
  std::string line;
  while (std::getline(in, line)) {
    line = Trim(line);
    if (line.empty()) continue;
    size_t tab = line.find('\t');
    if (tab == std::string::npos) continue;
    pairs.push_back({line.substr(0, tab), line.substr(tab + 1)});
  }

  std::ofstream log_file;
  if (!log_path.empty()) log_file.open(log_path, std::ios::out | std::ios::trunc);

  auto shared_dev = CreateD3D12Device(false, use_hardware, verbose);
  if (!shared_dev) {
    std::fprintf(stderr, "Failed to initialize shared D3D12 %s device\n", use_hardware ? "hardware" : "WARP");
    return 1;
  }

  std::atomic<size_t> next_idx{0};
  std::atomic<uint64_t> c_exact{0}, c_exact_nan{0}, c_exact_min16{0}, c_ulp{0}, c_fail{0}, c_skip{0};
  std::mutex log_mtx;

  const int num_workers = std::min<int>(jobs, std::max<int>(1, static_cast<int>(pairs.size())));
  std::vector<std::thread> workers;
  for (int w = 0; w < num_workers; ++w) {
    workers.emplace_back([&]() {
      WorkerCtx ctx;
      ctx.use_hardware = use_hardware;
      if (!ctx.Init(shared_dev.Get())) {
        std::lock_guard<std::mutex> lk(log_mtx);
        std::fprintf(stderr, "Worker D3D12 WARP init failed\n");
        std::fflush(stderr);
        return;
      }
      while (true) {
        size_t i = next_idx.fetch_add(1);
        if (i >= pairs.size()) break;
        const auto& p = pairs[i];
        auto r = VerifyPair(ctx, p.first, p.second, trials, max_ulp, refactor_ulp, false);
        switch (r.status) {
          case CompareResult::EXACT:       c_exact++; break;
          case CompareResult::EXACT_NAN:   c_exact_nan++; break;
          case CompareResult::EXACT_MIN16: c_exact_min16++; break;
          case CompareResult::ULP_OK:      c_ulp++; break;
          case CompareResult::FAIL:        c_fail++; break;
          case CompareResult::SKIP:        c_skip++; break;
        }
        if (r.status == CompareResult::FAIL || r.status == CompareResult::SKIP || verbose) {
          std::lock_guard<std::mutex> lk(log_mtx);
          char buf[1024];
          std::snprintf(buf, sizeof(buf), "%s\t%s\telems=%llu\tmismatches=%llu\tmax_ulp=%u\tmax_abs=%.3e\t%s\n",
                        StatusName(r.status), p.first.c_str(),
                        static_cast<unsigned long long>(r.total_elements),
                        static_cast<unsigned long long>(r.mismatches),
                        r.max_ulp, r.max_abs, r.detail.c_str());
          if (log_file.is_open()) {
            log_file << buf;
            log_file.flush();
          }
          if (r.status == CompareResult::FAIL || verbose) {
            std::fputs(buf, stdout);
            std::fflush(stdout);
          }
        }
      }
    });
  }
  for (auto& t : workers) t.join();

  std::printf("SUMMARY: total=%zu EXACT=%llu EXACT_NAN=%llu EXACT_MIN16=%llu ULP_OK=%llu FAIL=%llu SKIP=%llu\n",
              pairs.size(),
              static_cast<unsigned long long>(c_exact.load()),
              static_cast<unsigned long long>(c_exact_nan.load()),
              static_cast<unsigned long long>(c_exact_min16.load()),
              static_cast<unsigned long long>(c_ulp.load()),
              static_cast<unsigned long long>(c_fail.load()),
              static_cast<unsigned long long>(c_skip.load()));
  std::fflush(stdout);
  if (log_file.is_open()) {
    log_file << "SUMMARY: total=" << pairs.size()
             << " EXACT=" << c_exact.load()
             << " EXACT_NAN=" << c_exact_nan.load()
             << " EXACT_MIN16=" << c_exact_min16.load()
             << " ULP_OK=" << c_ulp.load()
             << " FAIL=" << c_fail.load()
             << " SKIP=" << c_skip.load() << "\n";
  }
  return c_fail.load() == 0 ? 0 : 1;
}
