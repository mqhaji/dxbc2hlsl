#define NOMINMAX
#include <windows.h>
#include <d3d12.h>
#include <d3d11.h>
#include <d3d12shader.h>
#include <d3dcompiler.h>
#include <dxgi1_4.h>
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
  for (int i = 0; i < 4; ++i) if (mask & (1u << i)) ++c;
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
  if (pos < s.size() && s[pos] == '-') { neg = true; ++pos; }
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

enum class BindingKind { CBV, SRV, UAV, Sampler };

enum class SrvUavShape {
  Unknown,
  Buffer,
  Raw,
  Structured,
  Tex1D,
  Tex1DArray,
  Tex2D,
  Tex2DArray,
  Tex2DMS,
  Tex2DMSArray,
  Tex3D,
  TexCube,
  TexCubeArray,
};

struct BindingKey {
  BindingKind kind = BindingKind::SRV;
  uint32_t space = 0;
  uint32_t bindPoint = 0;
  bool operator<(const BindingKey& o) const {
    return std::tie(kind, space, bindPoint) < std::tie(o.kind, o.space, o.bindPoint);
  }
};

static std::mutex gCompilerMtx;

struct BindingInfo {
  BindingKind kind = BindingKind::SRV;
  uint32_t space = 0;
  uint32_t bindPoint = 0;
  uint32_t bindCount = 1; // 0 = unbounded
  SrvUavShape shape = SrvUavShape::Tex2D;
  D3D_RESOURCE_RETURN_TYPE returnType = D3D_RETURN_TYPE_FLOAT;
  uint32_t structStride = 16;
  uint32_t cbByteSize = 256;
  bool isComparisonSampler = false;
  bool isCounterUav = false;
  bool isAtomicUav = false;
  bool isRov = false;
  bool structIsFloat = false;
  bool bufferAsUintHint = false;
  uint32_t uavTypedComponents = 4;
  std::vector<std::pair<uint32_t, D3D_SHADER_VARIABLE_TYPE>> cbScalarTypes; // (byteOffset, type)
  std::set<std::pair<uint32_t, uint32_t>> intCbLanes; // (vecIndex, comp 0..3)
};

enum class ShaderStage { Unknown, VS, PS, CS, GS, HS, DS };

struct SigParam {
  std::string semanticName;
  uint32_t semanticIndex = 0;
  uint32_t registerIndex = 0;
  uint8_t mask = 0;
  uint8_t readWriteMask = 0;
  uint32_t stream = 0;
  D3D_NAME systemValueType = D3D_NAME_UNDEFINED;
  D3D_REGISTER_COMPONENT_TYPE componentType = D3D_REGISTER_COMPONENT_FLOAT32;
};

struct ShaderMeta {
  ShaderStage stage = ShaderStage::Unknown;
  bool isSm51 = false;
  bool refactoringAllowed = false;
  bool hasMin16Float = false;
  bool hasInnerCoverage = false;
  bool hasStencilRef = false;
  bool hasDepthOut = false;
  bool usesThreadOrGroupId = false;
  uint32_t tgX = 1, tgY = 1, tgZ = 1;
  D3D12_PRIMITIVE_TOPOLOGY_TYPE gsTopoType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  D3D12_PRIMITIVE_TOPOLOGY gsTopo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
  std::string tessDomain = "tri";
  uint32_t inControlPoints = 0;
  uint32_t outControlPoints = 0;
  std::vector<SigParam> patchConstants;
  std::map<BindingKey, BindingInfo> bindings;
  std::vector<SigParam> inputs;
  std::vector<SigParam> outputs;
  std::map<uint32_t, std::set<std::pair<uint32_t, uint32_t>>> intCbLanesBySlot; // orig slot -> (vec, comp)
  std::map<uint32_t, bool> dynamicIndexedCb;
};

static SrvUavShape ShapeFromSrvDim(D3D_SRV_DIMENSION dim, D3D_SHADER_INPUT_TYPE t) {
  if (t == D3D_SIT_BYTEADDRESS || t == D3D_SIT_UAV_RWBYTEADDRESS) return SrvUavShape::Raw;
  if (t == D3D_SIT_STRUCTURED || t == D3D_SIT_UAV_RWSTRUCTURED ||
      t == D3D_SIT_UAV_APPEND_STRUCTURED || t == D3D_SIT_UAV_CONSUME_STRUCTURED ||
      t == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER)
    return SrvUavShape::Structured;
  switch (dim) {
    case D3D_SRV_DIMENSION_BUFFER: return SrvUavShape::Buffer;
    case D3D_SRV_DIMENSION_TEXTURE1D: return SrvUavShape::Tex1D;
    case D3D_SRV_DIMENSION_TEXTURE1DARRAY: return SrvUavShape::Tex1DArray;
    case D3D_SRV_DIMENSION_TEXTURE2D: return SrvUavShape::Tex2D;
    case D3D_SRV_DIMENSION_TEXTURE2DARRAY: return SrvUavShape::Tex2DArray;
    case D3D_SRV_DIMENSION_TEXTURE2DMS: return SrvUavShape::Tex2DMS;
    case D3D_SRV_DIMENSION_TEXTURE2DMSARRAY: return SrvUavShape::Tex2DMSArray;
    case D3D_SRV_DIMENSION_TEXTURE3D: return SrvUavShape::Tex3D;
    case D3D_SRV_DIMENSION_TEXTURECUBE: return SrvUavShape::TexCube;
    case D3D_SRV_DIMENSION_TEXTURECUBEARRAY: return SrvUavShape::TexCubeArray;
    default: return SrvUavShape::Tex2D;
  }
}

static bool IsIntOpcode(const std::string& op) {
  static const char* kIntOps[] = {
      "iadd", "imad", "imul", "umul", "udiv", "idiv", "ineg", "iabs", "imax", "imin",
      "umax", "umin", "ishl", "ishr", "ushr", "and", "or", "xor", "not", "bfi", "ubfe",
      "ibfe", "bfrev", "countbits", "firstbit_hi", "firstbit_lo", "firstbit_shi", "msad",
      "ieq", "ine", "ilt", "ige", "ult", "uge", "itof", "utof", "itod", "utod",
      "ld_structured", "ld_raw", "store_structured", "store_raw", "ld_uav_typed",
      "store_uav_typed", "ld", "atomic_", "imm_atomic_", "switch"
  };
  for (const char* k : kIntOps) {
    if (StartsWith(op, k)) return true;
  }
  return false;
}

static void ParseCbRefs(const std::string& line, bool markInt, ShaderMeta& meta) {
  size_t pos = 0;
  while (pos < line.size()) {
    size_t pLo = line.find("cb", pos);
    size_t pHi = line.find("CB", pos);
    pos = (pLo == std::string::npos) ? pHi : (pHi == std::string::npos) ? pLo : std::min(pLo, pHi);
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
    int vecIdx = ParseIntAfter(line, p);
    if (vecIdx < 0 || p >= line.size() || line[p] != ']') {
      meta.dynamicIndexedCb[static_cast<uint32_t>(slot)] = true;
      pos = p;
      continue;
    }
    ++p;
    // In SM 5.1 syntax CB0[arrayIdx][vecIdx], the second bracket is the vector index.
    if (p < line.size() && line[p] == '[') {
      ++p;
      vecIdx = ParseIntAfter(line, p);
      if (vecIdx < 0 || p >= line.size() || line[p] != ']') {
        meta.dynamicIndexedCb[static_cast<uint32_t>(slot)] = true;
        pos = p;
        continue;
      }
      ++p;
    }
    if (markInt) {
      if (p < line.size() && line[p] == '.') {
        ++p;
        while (p < line.size() && (line[p] == 'x' || line[p] == 'y' || line[p] == 'z' || line[p] == 'w')) {
          uint32_t c = line[p] == 'x' ? 0 : line[p] == 'y' ? 1 : line[p] == 'z' ? 2 : 3;
          meta.intCbLanesBySlot[static_cast<uint32_t>(slot)].insert({static_cast<uint32_t>(vecIdx), c});
          ++p;
        }
      } else {
        for (uint32_t c = 0; c < 4; ++c)
          meta.intCbLanesBySlot[static_cast<uint32_t>(slot)].insert({static_cast<uint32_t>(vecIdx), c});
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

static void ParseSm51Range(const std::string& line, size_t afterToken, uint32_t& regLo, uint32_t& count, uint32_t& space) {
  regLo = 0; count = 1; space = 0;
  size_t lb = line.find('[', afterToken);
  size_t comma = line.find(',', afterToken);
  if (lb != std::string::npos && (comma == std::string::npos || lb < comma)) {
    size_t p = lb + 1;
    int lo = ParseIntAfter(line, p);
    if (lo >= 0) regLo = static_cast<uint32_t>(lo);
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
    size_t p = afterToken;
    int lo = ParseIntAfter(line, p);
    if (lo >= 0) regLo = static_cast<uint32_t>(lo);
  }
  size_t sp = line.find("space=");
  if (sp != std::string::npos) {
    size_t p = sp + 6;
    int sv = ParseIntAfter(line, p);
    if (sv >= 0) space = static_cast<uint32_t>(sv);
  }
}

static void ParseDisassembly(const std::vector<uint8_t>& bc, ShaderMeta& meta) {
  ComPtr<ID3DBlob> asmBlob;
  {
    std::lock_guard<std::mutex> lk(gCompilerMtx);
    if (FAILED(D3DDisassemble(bc.data(), bc.size(), 0, nullptr, &asmBlob)) || !asmBlob) return;
  }
  std::map<int, int> tempFromBufSrv; // temp reg -> tN slot from ld_indexable(buffer)
  const std::string text(static_cast<const char*>(asmBlob->GetBufferPointer()), asmBlob->GetBufferSize());
  std::istringstream iss(text);
  std::string line;
  while (std::getline(iss, line)) {
    std::string t = Trim(line);
    if (t.empty() || StartsWith(t, "//")) continue;

    // Stage & version
    if (meta.stage == ShaderStage::Unknown) {
      if (StartsWith(t, "vs_")) { meta.stage = ShaderStage::VS; meta.isSm51 = t.find("_5_1") != std::string::npos; continue; }
      if (StartsWith(t, "ps_")) { meta.stage = ShaderStage::PS; meta.isSm51 = t.find("_5_1") != std::string::npos; continue; }
      if (StartsWith(t, "cs_")) { meta.stage = ShaderStage::CS; meta.isSm51 = t.find("_5_1") != std::string::npos; continue; }
      if (StartsWith(t, "gs_")) { meta.stage = ShaderStage::GS; meta.isSm51 = t.find("_5_1") != std::string::npos; continue; }
      if (StartsWith(t, "hs_5_")) { meta.stage = ShaderStage::HS; meta.isSm51 = t.find("_5_1") != std::string::npos; continue; }
      if (StartsWith(t, "ds_5_")) { meta.stage = ShaderStage::DS; meta.isSm51 = t.find("_5_1") != std::string::npos; continue; }
    }
    if (StartsWith(t, "dcl_tessellator_domain")) {
      if (t.find("domain_quad") != std::string::npos) meta.tessDomain = "quad";
      else if (t.find("domain_isoline") != std::string::npos) meta.tessDomain = "isoline";
      else meta.tessDomain = "tri";
      continue;
    }
    if (StartsWith(t, "dcl_input_control_point_count")) {
      size_t p = 29;
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int n = ParseIntAfter(t, p);
      if (n > 0) meta.inControlPoints = static_cast<uint32_t>(n);
      continue;
    }
    if (StartsWith(t, "dcl_output_control_point_count")) {
      size_t p = 30;
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int n = ParseIntAfter(t, p);
      if (n > 0) meta.outControlPoints = static_cast<uint32_t>(n);
      continue;
    }
    if (StartsWith(t, "dcl_globalFlags")) {
      if (t.find("refactoringAllowed") != std::string::npos) meta.refactoringAllowed = true;
      continue;
    }
    if (t.find("{min16f}") != std::string::npos) meta.hasMin16Float = true;
    if (StartsWith(t, "dcl_thread_group")) {
      size_t p = 16;
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int x = ParseIntAfter(t, p);
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int y = ParseIntAfter(t, p);
      while (p < t.size() && !std::isdigit(static_cast<unsigned char>(t[p]))) ++p;
      int z = ParseIntAfter(t, p);
      if (x > 0) meta.tgX = static_cast<uint32_t>(x);
      if (y > 0) meta.tgY = static_cast<uint32_t>(y);
      if (z > 0) meta.tgZ = static_cast<uint32_t>(z);
      continue;
    }
    if (StartsWith(t, "dcl_inputprimitive")) {
      if (t.find("point") != std::string::npos) {
        meta.gsTopoType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
        meta.gsTopo = D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
      } else if (t.find("lineadj") != std::string::npos) {
        meta.gsTopoType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        meta.gsTopo = D3D_PRIMITIVE_TOPOLOGY_LINELIST_ADJ;
      } else if (t.find("line") != std::string::npos) {
        meta.gsTopoType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        meta.gsTopo = D3D_PRIMITIVE_TOPOLOGY_LINELIST;
      } else if (t.find("triangleadj") != std::string::npos) {
        meta.gsTopoType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        meta.gsTopo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ;
      } else {
        meta.gsTopoType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        meta.gsTopo = D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
      }
      continue;
    }
    if (t.find("vInnerCoverage") != std::string::npos) meta.hasInnerCoverage = true;
    if (t.find("vThreadID") != std::string::npos && t.find("vThreadIDInGroup") == std::string::npos) meta.usesThreadOrGroupId = true;
    if (t.find("vThreadGroupID") != std::string::npos) meta.usesThreadOrGroupId = true;
    if (t.find("oStencilRef") != std::string::npos) meta.hasStencilRef = true;
    if (StartsWith(t, "dcl_output") && t.find("oDepth") != std::string::npos) meta.hasDepthOut = true;

    // Constant buffers
    if (StartsWith(t, "dcl_constantbuffer")) {
      size_t p = t.find("CB");
      if (p == std::string::npos) p = t.find("cb");
      if (p != std::string::npos) {
        p += 2;
        uint32_t regLo = 0, count = 1, space = 0;
        if (meta.isSm51) {
          ParseSm51Range(t, p, regLo, count, space);
        } else {
          int s = ParseIntAfter(t, p);
          if (s >= 0) regLo = static_cast<uint32_t>(s);
        }
        uint32_t vecs = 16;
        size_t lb = t.find('[', p);
        if (lb != std::string::npos) {
          // For SM 5.1 syntax: CB1[1:3][16] — take the second '[' if present
          size_t lb2 = t.find('[', lb + 1);
          size_t useLb = (meta.isSm51 && lb2 != std::string::npos) ? lb2 : lb;
          if (!meta.isSm51 || lb2 != std::string::npos) {
            size_t q = useLb + 1;
            int n = ParseIntAfter(t, q);
            if (n > 0) vecs = static_cast<uint32_t>(n);
          }
        }
        BindingKey k{BindingKind::CBV, space, regLo};
        auto& bi = meta.bindings[k];
        bi.kind = BindingKind::CBV;
        bi.space = space;
        bi.bindPoint = regLo;
        bi.bindCount = count;
        bi.cbByteSize = std::max(bi.cbByteSize, static_cast<uint32_t>(AlignUp(vecs * 16ULL, 256)));
      }
      continue;
    }

    // Samplers
    if (StartsWith(t, "dcl_sampler")) {
      size_t p = t.find(" s", 10);
      if (p == std::string::npos) p = t.find(" S", 10);
      if (p != std::string::npos) {
        p += 2;
        uint32_t regLo = 0, count = 1, space = 0;
        if (meta.isSm51) {
          ParseSm51Range(t, p, regLo, count, space);
        } else {
          int s = ParseIntAfter(t, p);
          if (s >= 0) regLo = static_cast<uint32_t>(s);
        }
        BindingKey k{BindingKind::Sampler, space, regLo};
        auto& bi = meta.bindings[k];
        bi.kind = BindingKind::Sampler;
        bi.space = space;
        bi.bindPoint = regLo;
        bi.bindCount = count;
        if (t.find("mode_comparison") != std::string::npos) bi.isComparisonSampler = true;
      }
      continue;
    }

    // Resources (SRV)
    if (StartsWith(t, "dcl_resource_")) {
      size_t p = t.rfind(' ');
      // Find token starting with t or T before space=
      size_t spPos = t.find("space=");
      size_t searchEnd = spPos != std::string::npos ? spPos : t.size();
      size_t tp = t.find_last_of(" \t", searchEnd > 0 ? searchEnd - 2 : 0);
      if (tp != std::string::npos && tp + 1 < t.size() && (t[tp + 1] == 't' || t[tp + 1] == 'T')) {
        p = tp + 2;
      } else {
        size_t ft = t.find(" t");
        if (ft == std::string::npos) ft = t.find(" T");
        if (ft == std::string::npos) continue;
        p = ft + 2;
      }
      uint32_t regLo = 0, count = 1, space = 0;
      if (meta.isSm51) {
        ParseSm51Range(t, p, regLo, count, space);
      } else {
        int s = ParseIntAfter(t, p);
        if (s >= 0) regLo = static_cast<uint32_t>(s);
      }
      BindingKey k{BindingKind::SRV, space, regLo};
      auto& bi = meta.bindings[k];
      bi.kind = BindingKind::SRV;
      bi.space = space;
      bi.bindPoint = regLo;
      bi.bindCount = count;
      if (StartsWith(t, "dcl_resource_raw")) {
        bi.shape = SrvUavShape::Raw;
        bi.returnType = D3D_RETURN_TYPE_UINT;
      } else if (StartsWith(t, "dcl_resource_structured")) {
        bi.shape = SrvUavShape::Structured;
        size_t cp = t.find(',');
        if (cp != std::string::npos) {
          size_t q = cp + 1;
          while (q < t.size() && t[q] == ' ') ++q;
          int st = ParseIntAfter(t, q);
          if (st > 0) bi.structStride = static_cast<uint32_t>(st);
        }
      } else {
        if (t.find("_texture1darray") != std::string::npos) bi.shape = SrvUavShape::Tex1DArray;
        else if (t.find("_texture1d") != std::string::npos) bi.shape = SrvUavShape::Tex1D;
        else if (t.find("_texture2dmsarray") != std::string::npos) bi.shape = SrvUavShape::Tex2DMSArray;
        else if (t.find("_texture2dms") != std::string::npos) bi.shape = SrvUavShape::Tex2DMS;
        else if (t.find("_texture2darray") != std::string::npos) bi.shape = SrvUavShape::Tex2DArray;
        else if (t.find("_texture2d") != std::string::npos) bi.shape = SrvUavShape::Tex2D;
        else if (t.find("_texture3d") != std::string::npos) bi.shape = SrvUavShape::Tex3D;
        else if (t.find("_texturecubearray") != std::string::npos) bi.shape = SrvUavShape::TexCubeArray;
        else if (t.find("_texturecube") != std::string::npos) bi.shape = SrvUavShape::TexCube;
        else if (t.find("_buffer") != std::string::npos) bi.shape = SrvUavShape::Buffer;
        size_t lp = t.find('(');
        size_t rp = lp != std::string::npos ? t.find(')', lp) : std::string::npos;
        if (lp != std::string::npos && rp != std::string::npos) {
          std::string inside = t.substr(lp + 1, rp - lp - 1);
          size_t c = inside.find(',');
          bi.returnType = ParseRetType(Trim(c == std::string::npos ? inside : inside.substr(0, c)));
        }
      }
      continue;
    }

    // UAVs
    if (StartsWith(t, "dcl_uav_")) {
      size_t spPos = t.find("space=");
      size_t searchEnd = spPos != std::string::npos ? spPos : t.size();
      size_t up = t.find_last_of(" \t", searchEnd > 0 ? searchEnd - 2 : 0);
      size_t p = 0;
      if (up != std::string::npos && up + 1 < t.size() && (t[up + 1] == 'u' || t[up + 1] == 'U')) {
        p = up + 2;
      } else {
        size_t fu = t.find(" u");
        if (fu == std::string::npos) fu = t.find(" U");
        if (fu == std::string::npos) continue;
        p = fu + 2;
      }
      uint32_t regLo = 0, count = 1, space = 0;
      if (meta.isSm51) {
        ParseSm51Range(t, p, regLo, count, space);
      } else {
        int s = ParseIntAfter(t, p);
        if (s >= 0) regLo = static_cast<uint32_t>(s);
      }
      BindingKey k{BindingKind::UAV, space, regLo};
      auto& bi = meta.bindings[k];
      bi.kind = BindingKind::UAV;
      bi.space = space;
      bi.bindPoint = regLo;
      bi.bindCount = count;
      if (t.find("_rov") != std::string::npos) bi.isRov = true;
      if (StartsWith(t, "dcl_uav_raw")) {
        bi.shape = SrvUavShape::Raw;
        bi.returnType = D3D_RETURN_TYPE_UINT;
      } else if (StartsWith(t, "dcl_uav_structured")) {
        bi.shape = SrvUavShape::Structured;
        if (t.find("_counter") != std::string::npos || t.find("with_counter") != std::string::npos)
          bi.isCounterUav = true;
        size_t cp = t.find(',');
        if (cp != std::string::npos) {
          size_t q = cp + 1;
          while (q < t.size() && t[q] == ' ') ++q;
          int st = ParseIntAfter(t, q);
          if (st > 0) bi.structStride = static_cast<uint32_t>(st);
        }
      } else {
        if (t.find("_texture1darray") != std::string::npos) bi.shape = SrvUavShape::Tex1DArray;
        else if (t.find("_texture1d") != std::string::npos) bi.shape = SrvUavShape::Tex1D;
        else if (t.find("_texture2darray") != std::string::npos) bi.shape = SrvUavShape::Tex2DArray;
        else if (t.find("_texture2d") != std::string::npos) bi.shape = SrvUavShape::Tex2D;
        else if (t.find("_texture3d") != std::string::npos) bi.shape = SrvUavShape::Tex3D;
        else if (t.find("_buffer") != std::string::npos) bi.shape = SrvUavShape::Buffer;
        size_t lp = t.find('(');
        size_t rp = lp != std::string::npos ? t.find(')', lp) : std::string::npos;
        if (lp != std::string::npos && rp != std::string::npos) {
          std::string inside = t.substr(lp + 1, rp - lp - 1);
          size_t c = inside.find(',');
          bi.returnType = ParseRetType(Trim(c == std::string::npos ? inside : inside.substr(0, c)));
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
            if (kv.first.kind == BindingKind::UAV && kv.first.bindPoint == static_cast<uint32_t>(s))
              kv.second.structIsFloat = true;
          }
        }
      }
    }
    if (StartsWith(op, "atomic_") || StartsWith(op, "imm_atomic_")) {
      const bool isCnt = StartsWith(op, "imm_atomic_alloc") || StartsWith(op, "imm_atomic_consume");
      size_t u = t.find(" u");
      if (u == std::string::npos) u = t.find(" U");
      if (u != std::string::npos) {
        size_t q = u + 2;
        int s = ParseIntAfter(t, q);
        if (s >= 0) {
          for (auto& kv : meta.bindings) {
            if (kv.first.kind != BindingKind::UAV) continue;
            if (kv.first.bindPoint == static_cast<uint32_t>(s) || (meta.isSm51 && kv.second.shape == SrvUavShape::Structured && isCnt)) {
              if (isCnt) kv.second.isCounterUav = true;
              else kv.second.isAtomicUav = true;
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
      if (rp != std::string::npos) rp += 1;
      else rp = t.find(" r");
      size_t tp = t.find(", t");
      if (rp != std::string::npos && tp != std::string::npos) {
        size_t qr = rp + 2; int rreg = ParseIntAfter(t, qr);
        size_t qt = tp + 3; int treg = ParseIntAfter(t, qt);
        if (rreg >= 0 && treg >= 0) tempFromBufSrv[rreg] = treg;
      }
    } else if (op == "ult" || op == "ilt" || op == "uge" || op == "ige") {
      size_t cp = t.find(',');
      while (cp != std::string::npos) {
        size_t rp = t.find(" r", cp);
        if (rp == std::string::npos) break;
        size_t qr = rp + 2; int rreg = ParseIntAfter(t, qr);
        auto it = tempFromBufSrv.find(rreg);
        if (it != tempFromBufSrv.end()) {
          for (auto& kv : meta.bindings) {
            if (kv.first.kind == BindingKind::SRV && kv.first.bindPoint == static_cast<uint32_t>(it->second))
              kv.second.bufferAsUintHint = true;
          }
        }
        cp = t.find(',', rp);
      }
    }
  }
}

static void ParseReflection(const std::vector<uint8_t>& bc, ShaderMeta& meta, bool captureSigs) {
  ComPtr<ID3D12ShaderReflection> refl;
  {
    std::lock_guard<std::mutex> lk(gCompilerMtx);
    if (FAILED(D3DReflect(bc.data(), bc.size(), IID_PPV_ARGS(&refl))) || !refl) return;
  }
  D3D12_SHADER_DESC sd = {};
  if (FAILED(refl->GetDesc(&sd))) return;

  const UINT type = D3D12_SHVER_GET_TYPE(sd.Version);
  if (type == D3D12_SHVER_VERTEX_SHADER) meta.stage = ShaderStage::VS;
  else if (type == D3D12_SHVER_PIXEL_SHADER) meta.stage = ShaderStage::PS;
  else if (type == D3D12_SHVER_COMPUTE_SHADER) meta.stage = ShaderStage::CS;
  else if (type == D3D12_SHVER_GEOMETRY_SHADER) meta.stage = ShaderStage::GS;
  else if (type == D3D12_SHVER_HULL_SHADER) meta.stage = ShaderStage::HS;
  else if (type == D3D12_SHVER_DOMAIN_SHADER) meta.stage = ShaderStage::DS;
  if (D3D12_SHVER_GET_MAJOR(sd.Version) == 5 && D3D12_SHVER_GET_MINOR(sd.Version) >= 1)
    meta.isSm51 = true;

  if (meta.stage == ShaderStage::CS) {
    UINT x = 1, y = 1, z = 1;
    refl->GetThreadGroupSize(&x, &y, &z);
    if (x > 0 && y > 0 && z > 0) { meta.tgX = x; meta.tgY = y; meta.tgZ = z; }
  }

  for (UINT i = 0; i < sd.BoundResources; ++i) {
    D3D12_SHADER_INPUT_BIND_DESC bd = {};
    if (FAILED(refl->GetResourceBindingDesc(i, &bd))) continue;
    BindingKey k;
    k.space = bd.Space;
    k.bindPoint = bd.BindPoint;
    if (bd.Type == D3D_SIT_CBUFFER) k.kind = BindingKind::CBV;
    else if (bd.Type == D3D_SIT_SAMPLER) k.kind = BindingKind::Sampler;
    else if (bd.Type == D3D_SIT_UAV_RWTYPED || bd.Type == D3D_SIT_UAV_RWSTRUCTURED ||
             bd.Type == D3D_SIT_UAV_RWBYTEADDRESS || bd.Type == D3D_SIT_UAV_APPEND_STRUCTURED ||
             bd.Type == D3D_SIT_UAV_CONSUME_STRUCTURED || bd.Type == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER)
      k.kind = BindingKind::UAV;
    else
      k.kind = BindingKind::SRV;

    auto& bi = meta.bindings[k];
    bi.kind = k.kind;
    bi.space = bd.Space;
    bi.bindPoint = bd.BindPoint;
    bi.bindCount = (bd.BindCount == UINT_MAX) ? 0u : bd.BindCount; // 0 = unbounded
    if (k.kind == BindingKind::Sampler) {
      if (bd.uFlags & D3D_SIF_COMPARISON_SAMPLER) bi.isComparisonSampler = true;
    } else if (k.kind == BindingKind::CBV) {
      ID3D12ShaderReflectionConstantBuffer* cb = refl->GetConstantBufferByName(bd.Name);
      if (cb) {
        D3D12_SHADER_BUFFER_DESC cbd = {};
        if (SUCCEEDED(cb->GetDesc(&cbd))) {
          bi.cbByteSize = std::max(bi.cbByteSize, static_cast<uint32_t>(AlignUp(cbd.Size, 256)));
          for (UINT v = 0; v < cbd.Variables; ++v) {
            ID3D12ShaderReflectionVariable* var = cb->GetVariableByIndex(v);
            if (!var) continue;
            D3D12_SHADER_VARIABLE_DESC vd = {};
            if (FAILED(var->GetDesc(&vd))) continue;
            ID3D12ShaderReflectionType* vt = var->GetType();
            if (!vt) continue;
            D3D12_SHADER_TYPE_DESC td = {};
            if (FAILED(vt->GetDesc(&td))) continue;
            if (td.Type == D3D_SVT_BOOL || td.Type == D3D_SVT_INT || td.Type == D3D_SVT_UINT ||
                td.Type == D3D_SVT_DOUBLE) {
              const uint32_t elemSz = td.Type == D3D_SVT_DOUBLE ? 8u : 4u;
              const uint32_t count = std::max(1u, vd.Size / elemSz);
              for (uint32_t e = 0; e < count; ++e) {
                bi.cbScalarTypes.push_back({vd.StartOffset + e * elemSz, td.Type});
              }
            }
          }
        }
      }
    } else {
      bi.shape = ShapeFromSrvDim(bd.Dimension, bd.Type);
      if (bd.ReturnType != 0) bi.returnType = bd.ReturnType;
      if (bi.shape == SrvUavShape::Structured && bd.NumSamples > 0) bi.structStride = bd.NumSamples;
      if (bi.shape == SrvUavShape::Structured) {
        ID3D12ShaderReflectionConstantBuffer* sb = refl->GetConstantBufferByName(bd.Name);
        if (sb) {
          D3D12_SHADER_BUFFER_DESC sbd = {};
          if (SUCCEEDED(sb->GetDesc(&sbd)) && sbd.Variables > 0) {
            bool allFloat = true;
            for (UINT v = 0; v < sbd.Variables; ++v) {
              ID3D12ShaderReflectionVariable* var = sb->GetVariableByIndex(v);
              D3D12_SHADER_TYPE_DESC td = {};
              if (!var || !var->GetType() || FAILED(var->GetType()->GetDesc(&td)) || td.Type != D3D_SVT_FLOAT) {
                allFloat = false;
                break;
              }
            }
            if (allFloat) bi.structIsFloat = true;
          }
        }
      }
      if (bd.Type == D3D_SIT_UAV_APPEND_STRUCTURED || bd.Type == D3D_SIT_UAV_CONSUME_STRUCTURED ||
          bd.Type == D3D_SIT_UAV_RWSTRUCTURED_WITH_COUNTER)
        bi.isCounterUav = true;
      if (bd.Type == D3D_SIT_UAV_RWTYPED && (bd.uFlags & D3D_SIF_TEXTURE_COMPONENTS)) {
        // Not exact component count, handled via atomic detection and default RGBA32.
      }
    }
  }

  if (captureSigs) {
    meta.inputs.clear();
    meta.outputs.clear();
    for (UINT i = 0; i < sd.InputParameters; ++i) {
      D3D12_SIGNATURE_PARAMETER_DESC pd = {};
      if (FAILED(refl->GetInputParameterDesc(i, &pd))) continue;
      SigParam sp;
      sp.semanticName = pd.SemanticName ? pd.SemanticName : "";
      sp.semanticIndex = pd.SemanticIndex;
      sp.registerIndex = pd.Register;
      sp.mask = pd.Mask;
      sp.readWriteMask = pd.ReadWriteMask;
      sp.stream = pd.Stream;
      sp.systemValueType = pd.SystemValueType;
      sp.componentType = pd.ComponentType;
      meta.inputs.push_back(sp);
      if (sp.systemValueType == D3D_NAME_INNER_COVERAGE || ToUpper(sp.semanticName) == "SV_INNERCOVERAGE")
        meta.hasInnerCoverage = true;
    }
    for (UINT i = 0; i < sd.OutputParameters; ++i) {
      D3D12_SIGNATURE_PARAMETER_DESC pd = {};
      if (FAILED(refl->GetOutputParameterDesc(i, &pd))) continue;
      SigParam sp;
      sp.semanticName = pd.SemanticName ? pd.SemanticName : "";
      sp.semanticIndex = pd.SemanticIndex;
      sp.registerIndex = pd.Register;
      sp.mask = pd.Mask;
      sp.readWriteMask = pd.ReadWriteMask;
      sp.stream = pd.Stream;
      sp.systemValueType = pd.SystemValueType;
      sp.componentType = pd.ComponentType;
      meta.outputs.push_back(sp);
      const std::string up = ToUpper(sp.semanticName);
      if (up == "SV_STENCILREF" || sp.systemValueType == D3D_NAME_STENCIL_REF) meta.hasStencilRef = true;
      if (StartsWith(up, "SV_DEPTH") || sp.systemValueType == D3D_NAME_DEPTH ||
          sp.systemValueType == D3D_NAME_DEPTH_GREATER_EQUAL || sp.systemValueType == D3D_NAME_DEPTH_LESS_EQUAL)
        meta.hasDepthOut = true;
    }
    meta.patchConstants.clear();
    for (UINT i = 0; i < sd.PatchConstantParameters; ++i) {
      D3D12_SIGNATURE_PARAMETER_DESC pd = {};
      if (FAILED(refl->GetPatchConstantParameterDesc(i, &pd))) continue;
      SigParam sp;
      sp.semanticName = pd.SemanticName ? pd.SemanticName : "";
      sp.semanticIndex = pd.SemanticIndex;
      sp.registerIndex = pd.Register;
      sp.mask = pd.Mask;
      sp.readWriteMask = pd.ReadWriteMask;
      sp.stream = pd.Stream;
      sp.systemValueType = pd.SystemValueType;
      sp.componentType = pd.ComponentType;
      meta.patchConstants.push_back(sp);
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
      if (a.bindCount != 0 && b.bindCount == 0) a.bindCount = 0;
      else if (a.bindCount != 0 && b.bindCount != UINT_MAX && b.bindCount > a.bindCount) a.bindCount = b.bindCount;
      if (a.bindCount == UINT_MAX) a.bindCount = 0;
      a.cbByteSize = std::max(a.cbByteSize, b.cbByteSize);
      if (b.structStride > a.structStride) a.structStride = b.structStride;
      a.isComparisonSampler = a.isComparisonSampler || b.isComparisonSampler;
      a.isCounterUav = a.isCounterUav || b.isCounterUav;
      a.isAtomicUav = a.isAtomicUav || b.isAtomicUav;
      a.isRov = a.isRov || b.isRov;
      a.structIsFloat = a.structIsFloat || b.structIsFloat;
      a.bufferAsUintHint = a.bufferAsUintHint || b.bufferAsUintHint;
      for (const auto& st : b.cbScalarTypes) a.cbScalarTypes.push_back(st);
      if (a.shape == SrvUavShape::Unknown) a.shape = b.shape;
    }
  }
  for (const auto& slotKv : src.intCbLanesBySlot) {
    for (const auto& lane : slotKv.second) {
      for (auto& bkv : dst.bindings) {
        if (bkv.first.kind == BindingKind::CBV && bkv.first.bindPoint == slotKv.first)
          bkv.second.intCbLanes.insert(lane);
      }
    }
  }
  for (const auto& dkv : src.dynamicIndexedCb) {
    if (!dkv.second) continue;
    for (auto& bkv : dst.bindings) {
      if (bkv.first.kind == BindingKind::CBV && bkv.first.bindPoint == dkv.first)
        bkv.second.cbByteSize = std::max(bkv.second.cbByteSize, 65536u);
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

static ComPtr<ID3D12Device> CreateD3D12Device(bool debugLayer, bool useHardware, bool verbose = false) {
  if (debugLayer) {
    ComPtr<ID3D12Debug> dbg;
    if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
  }
  ComPtr<IDXGIFactory4> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return nullptr;
  if (!useHardware) {
    ComPtr<IDXGIAdapter1> warp;
    if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp)))) return nullptr;
    ComPtr<ID3D12Device> dev;
    HRESULT hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_1, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) hr = D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev));
    if (FAILED(hr)) return nullptr;
    return dev;
  }
  for (UINT idx = 0; ; ++idx) {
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
  HANDLE fenceEvent = nullptr;
  uint64_t fenceVal = 0;
  D3D12_FEATURE_DATA_D3D12_OPTIONS opts = {};
  uint32_t cbvSrvUavInc = 0;
  uint32_t samplerInc = 0;
  uint32_t rtvInc = 0;
  uint32_t dsvInc = 0;
  bool useHardware = false;

  ~WorkerCtx() {
    if (fenceEvent) CloseHandle(fenceEvent);
  }

  bool Init(ID3D12Device* sharedDevice) {
    if (!sharedDevice) return false;
    device = sharedDevice;
    device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &opts, sizeof(opts));

    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)))) return false;
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)))) return false;
    if (FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&cmd)))) return false;
    cmd->Close();
    if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)))) return false;
    fenceEvent = CreateEvent(nullptr, FALSE, FALSE, nullptr);
    if (!fenceEvent) return false;

    cbvSrvUavInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    samplerInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
    rtvInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
    dsvInc = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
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
    const uint64_t val = ++fenceVal;
    if (FAILED(queue->Signal(fence.Get(), val))) return false;
    if (fence->GetCompletedValue() < val) {
      if (FAILED(fence->SetEventOnCompletion(val, fenceEvent))) return false;
      WaitForSingleObject(fenceEvent, INFINITE);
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

  bool InitMsTexture(ID3D12Resource* tex, DXGI_FORMAT fmt, uint32_t arraySize, uint32_t seed,
                     std::vector<ComPtr<ID3D12Resource>>& keepAlive) {
    const bool isUint = fmt == DXGI_FORMAT_R32G32B32A32_UINT;
    const bool isSint = fmt == DXGI_FORMAT_R32G32B32A32_SINT;
    const char* outType = isUint ? "uint4" : isSint ? "int4" : "float4";
    std::string psSrc;
    if (isUint) {
      psSrc = "uint4 main(float4 p : SV_Position, uint s : SV_SampleIndex) : SV_Target0 {"
              " uint x = (uint)p.x; uint y = (uint)p.y; return uint4(x*3u+s+1u, y*5u+s+2u, (x^y)+s, 1u+s); }";
    } else if (isSint) {
      psSrc = "int4 main(float4 p : SV_Position, uint s : SV_SampleIndex) : SV_Target0 {"
              " int x = (int)p.x; int y = (int)p.y; return int4(x-(int)s-3, y*2-(int)s, (x^y)-4, (int)s+1); }";
    } else {
      psSrc = std::string("float4 main(float4 p : SV_Position, uint s : SV_SampleIndex) : SV_Target0 {"
              " float x = p.x / 16.0; float y = p.y / 16.0; float k = ") + std::to_string((seed % 7) * 0.1f + 0.1f) +
              "; return float4(x + k, y + s * 0.125, abs(x - y) + 0.05, 0.25 + s * 0.2); }";
    }
    const char* vsSrc =
        "float4 main(uint id : SV_VertexID) : SV_Position {"
        " float2 uv = float2((id << 1) & 2, id & 2);"
        " return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1); }";
    (void)outType;
    ComPtr<ID3DBlob> vsb, psb, err;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      if (FAILED(D3DCompile(vsSrc, std::strlen(vsSrc), "msvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &vsb, &err))) return false;
      if (FAILED(D3DCompile(psSrc.c_str(), psSrc.size(), "msps", nullptr, nullptr, "main", "ps_5_0", 0, 0, &psb, &err))) return false;
    }

    D3D12_ROOT_SIGNATURE_DESC rsd = {};
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> rsb;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rsb, &err))) return false;
    ComPtr<ID3D12RootSignature> rs;
    ComPtr<ID3D12PipelineState> pso;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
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
    hd.NumDescriptors = arraySize;
    ComPtr<ID3D12DescriptorHeap> rtvHeap;
    if (FAILED(device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvHeap)))) return false;

    Barrier(tex, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET);
    cmd->SetGraphicsRootSignature(rs.Get());
    cmd->SetPipelineState(pso.Get());
    D3D12_VIEWPORT vp = {0, 0, 16, 16, 0, 1};
    D3D12_RECT sc = {0, 0, 16, 16};
    cmd->RSSetViewports(1, &vp);
    cmd->RSSetScissorRects(1, &sc);
    cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    auto h = rtvHeap->GetCPUDescriptorHandleForHeapStart();
    for (uint32_t a = 0; a < arraySize; ++a) {
      D3D12_RENDER_TARGET_VIEW_DESC rtvd = {};
      rtvd.Format = fmt;
      rtvd.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
      rtvd.Texture2DMSArray.FirstArraySlice = a;
      rtvd.Texture2DMSArray.ArraySize = 1;
      device->CreateRenderTargetView(tex, &rtvd, h);
      cmd->OMSetRenderTargets(1, &h, FALSE, nullptr);
      cmd->DrawInstanced(3, 1, 0, 0);
      h.ptr += rtvInc;
    }
    Barrier(tex, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    (void)keepAlive;
    // Keep shader objects alive until ExecuteAndWait returns.
    if (!ExecuteAndWait()) return false;
    return ResetCmd();
  }
};

// -----------------------------------------------------------------------------
// Resource Builders & Snapshot/Readback
// -----------------------------------------------------------------------------

static DXGI_FORMAT PickResourceFormat(const BindingInfo& bi, bool isUav) {
  if (bi.shape == SrvUavShape::Raw) return DXGI_FORMAT_R32_TYPELESS;
  if (bi.shape == SrvUavShape::Structured) return DXGI_FORMAT_UNKNOWN;
  if (isUav && bi.isAtomicUav) {
    return bi.returnType == D3D_RETURN_TYPE_SINT ? DXGI_FORMAT_R32_SINT : DXGI_FORMAT_R32_UINT;
  }
  switch (bi.returnType) {
    case D3D_RETURN_TYPE_SINT: return DXGI_FORMAT_R32G32B32A32_SINT;
    case D3D_RETURN_TYPE_UINT: return DXGI_FORMAT_R32G32B32A32_UINT;
    case D3D_RETURN_TYPE_UNORM: return isUav ? DXGI_FORMAT_R32G32B32A32_FLOAT : DXGI_FORMAT_R16G16B16A16_UNORM;
    case D3D_RETURN_TYPE_SNORM: return isUav ? DXGI_FORMAT_R32G32B32A32_FLOAT : DXGI_FORMAT_R16G16B16A16_SNORM;
    default: return DXGI_FORMAT_R32G32B32A32_FLOAT;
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
  uint32_t width = 1, height = 1, depthOrArray = 1;
  uint64_t bufSize = 0;
  uint64_t counterOffset = 0;
  bool isBuffer = false;
  ComPtr<ID3D12Resource> snapshot;
  ComPtr<ID3D12Resource> work;
  ComPtr<ID3D12Resource> readbackOrig;
  ComPtr<ID3D12Resource> readbackNew;
  std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps;
  uint32_t numSubresources = 1;
  UINT64 totalCopyBytes = 0;
};

struct CompareResult {
  enum Status { EXACT, EXACT_NAN, EXACT_MIN16, ULP_OK, FAIL, SKIP } status = EXACT;
  uint64_t totalElements = 0;
  uint64_t mismatches = 0;
  uint64_t nanInfMatches = 0;
  uint32_t maxUlp = 0;
  double maxAbs = 0.0;
  std::string detail;
};

static void MergeCompare(CompareResult& acc, const CompareResult& part) {
  acc.totalElements += part.totalElements;
  acc.mismatches += part.mismatches;
  acc.nanInfMatches += part.nanInfMatches;
  if (part.maxUlp > acc.maxUlp) acc.maxUlp = part.maxUlp;
  if (part.maxAbs > acc.maxAbs) acc.maxAbs = part.maxAbs;
  if (part.status > acc.status) {
    acc.status = part.status;
    if (acc.detail.empty()) acc.detail = part.detail;
  }
}

static void CompareDwords(const uint32_t* a, const uint32_t* b, size_t count, bool isFloat,
                          uint32_t maxUlpAllowed, bool allowMin16, const std::string& label, CompareResult& res) {
  for (size_t i = 0; i < count; ++i) {
    ++res.totalElements;
    if (a[i] == b[i]) continue;
    if (isFloat) {
      float fa = 0, fb = 0;
      std::memcpy(&fa, &a[i], 4);
      std::memcpy(&fb, &b[i], 4);
      if (std::isnan(fa) && std::isnan(fb)) {
        ++res.nanInfMatches;
        if (res.status < CompareResult::EXACT_NAN) res.status = CompareResult::EXACT_NAN;
        continue;
      }
      if (std::isinf(fa) && std::isinf(fb) && (std::signbit(fa) == std::signbit(fb))) {
        continue;
      }
      if (std::isfinite(fa) && std::isfinite(fb)) {
        const uint32_t ulp = FloatUlpDiff(fa, fb);
        const double diff = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
        if (ulp > res.maxUlp) res.maxUlp = ulp;
        if (diff > res.maxAbs) res.maxAbs = diff;
        if (allowMin16 && (std::signbit(fa) == std::signbit(fb))) {
          const int ha = static_cast<int>(FloatToHalf(fa));
          const int hb = static_cast<int>(FloatToHalf(fb));
          if (std::abs(ha - hb) <= 1) {
            if (res.status < CompareResult::EXACT_MIN16) res.status = CompareResult::EXACT_MIN16;
            continue;
          }
        }
        if (ulp <= maxUlpAllowed) {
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
                                uint32_t depth, uint64_t rowPitch, DXGI_FORMAT fmt,
                                uint32_t maxUlpAllowed, bool allowMin16, const std::string& label, CompareResult& res) {
  const uint32_t bpp = FormatBytesPerPixel(fmt);
  const bool isFloat = IsResourceFormatFloat(fmt);
  for (uint32_t z = 0; z < depth; ++z) {
    for (uint32_t y = 0; y < height; ++y) {
      const uint8_t* ra = a + (static_cast<uint64_t>(z) * height + y) * rowPitch;
      const uint8_t* rb = b + (static_cast<uint64_t>(z) * height + y) * rowPitch;
      if (bpp % 4 == 0 && fmt != DXGI_FORMAT_D32_FLOAT_S8X24_UINT) {
        CompareDwords(reinterpret_cast<const uint32_t*>(ra), reinterpret_cast<const uint32_t*>(rb),
                      static_cast<size_t>(width) * (bpp / 4), isFloat, maxUlpAllowed, allowMin16, label, res);
      } else if (fmt == DXGI_FORMAT_D32_FLOAT_S8X24_UINT) {
        for (uint32_t x = 0; x < width; ++x) {
          float da = 0, db = 0;
          std::memcpy(&da, ra + x * 8, 4);
          std::memcpy(&db, rb + x * 8, 4);
          CompareDwords(reinterpret_cast<const uint32_t*>(&da), reinterpret_cast<const uint32_t*>(&db),
                        1, true, maxUlpAllowed, allowMin16, label + ".d", res);
          uint32_t sa = ra[x * 8 + 4], sb = rb[x * 8 + 4];
          CompareDwords(&sa, &sb, 1, false, 0, false, label + ".s", res);
        }
      } else {
        for (uint32_t x = 0; x < width * bpp; ++x) {
          ++res.totalElements;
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
                           std::map<uint32_t, std::vector<bool>>& streamDwordIsFloat) {
  entries.clear();
  strides.assign(4, 0);
  streamDwordIsFloat.clear();
  for (const auto& p : outputs) {
    if (p.stream >= 4) continue;
    uint8_t mask = p.mask & 0x0Fu;
    if (mask == 0) continue;
    // D3D12 Stream Output StartComponent is relative to the semantic's first component (0-based),
    // whereas signature Mask reflects the packed register lanes.
    int firstBit = 0;
    while (firstBit < 4 && !(mask & (1u << firstBit))) ++firstBit;
    int start = firstBit;
    while (start < 4) {
      if (!(mask & (1u << start))) { ++start; continue; }
      int end = start;
      while (end < 4 && (mask & (1u << end))) ++end;
      D3D12_SO_DECLARATION_ENTRY e = {};
      e.Stream = p.stream;
      e.SemanticName = p.semanticName.c_str();
      e.SemanticIndex = p.semanticIndex;
      e.StartComponent = static_cast<BYTE>(start - firstBit);
      e.ComponentCount = static_cast<BYTE>(end - start);
      e.OutputSlot = static_cast<BYTE>(p.stream);
      entries.push_back(e);
      strides[p.stream] += static_cast<UINT>((end - start) * 4);
      const bool isFloat = p.componentType == D3D_REGISTER_COMPONENT_FLOAT32;
      for (int c = start; c < end; ++c) streamDwordIsFloat[p.stream].push_back(isFloat);
      start = end;
    }
  }
  return !entries.empty();
}

static std::string GeneratePassthroughVS(const std::vector<SigParam>& psOrGsInputs, bool forGS) {
  std::ostringstream ss;
  ss << "struct VSOut {\n";
  bool hasPos = false;
  for (size_t i = 0; i < psOrGsInputs.size(); ++i) {
    const auto& p = psOrGsInputs[i];
    const std::string up = ToUpper(p.semanticName);
    if (up == "SV_ISFRONTFACE" || up == "SV_COVERAGE" || up == "SV_INNERCOVERAGE" ||
        up == "SV_SAMPLEINDEX" || up == "SV_PRIMITIVEID" || up == "SV_GSINSTANCEID")
      continue;
    const int n = std::max(1, MaskComponentCount(p.mask));
    const bool isInt = p.componentType == D3D_REGISTER_COMPONENT_SINT32;
    const bool isUint = p.componentType == D3D_REGISTER_COMPONENT_UINT32;
    std::string type = isUint ? "uint" : isInt ? "int" : "float";
    if (n > 1) type += std::to_string(n);
    std::string interp = (!forGS && (isInt || isUint)) ? "nointerpolation " : "";
    ss << "  " << interp << type << " v" << i << " : " << p.semanticName;
    if (p.semanticIndex > 0 || !StartsWith(up, "SV_")) ss << p.semanticIndex;
    ss << ";\n";
    if (up == "SV_POSITION") hasPos = true;
  }
  if (!hasPos) ss << "  float4 _pos : SV_Position;\n";
  ss << "};\n";
  ss << "VSOut main(uint id : SV_VertexID) {\n";
  ss << "  VSOut o = (VSOut)0;\n";
  ss << "  static const float2 kPos[6] = {\n"
        "    float2(-1.0, -1.0), float2(-1.0, 1.0), float2(1.0, -1.0),\n"
        "    float2(1.0, -1.0), float2(1.0, 1.0), float2(-1.0, 1.0)\n"
        "  };\n";
  ss << "  float2 xy = kPos[id % 6u];\n";
  ss << "  float f = (float)(id + 1u) * 0.25;\n";
  for (size_t i = 0; i < psOrGsInputs.size(); ++i) {
    const auto& p = psOrGsInputs[i];
    const std::string up = ToUpper(p.semanticName);
    if (up == "SV_ISFRONTFACE" || up == "SV_COVERAGE" || up == "SV_INNERCOVERAGE" ||
        up == "SV_SAMPLEINDEX" || up == "SV_PRIMITIVEID" || up == "SV_GSINSTANCEID")
      continue;
    const int n = std::max(1, MaskComponentCount(p.mask));
    const bool isInt = p.componentType == D3D_REGISTER_COMPONENT_SINT32;
    const bool isUint = p.componentType == D3D_REGISTER_COMPONENT_UINT32;
    if (up == "SV_POSITION") {
      ss << "  o.v" << i << " = float4(xy, 0.25 + 0.1 * (id % 3u), 1.0);\n";
    } else if (isUint) {
      ss << "  o.v" << i << " = uint" << (n > 1 ? std::to_string(n) : "") << "(";
      for (int c = 0; c < n; ++c) {
        if (c) ss << ", ";
        ss << "(id + " << (i * 3 + c + 1) << "u) % 13u";
      }
      ss << ");\n";
    } else if (isInt) {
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
        if (c == 0) ss << "xy.x * 0.4 + 0.5 + " << (0.07 * (i + 1));
        else if (c == 1) ss << "xy.y * 0.4 + 0.5 + " << (0.05 * (i + 1));
        else if (c == 2) ss << "f * 0.3 + " << (0.11 * (i + 1));
        else ss << "1.0 + 0.13 * (float)(id % 4u)";
      }
      ss << ");\n";
    }
  }
  if (!hasPos) ss << "  o._pos = float4(xy, 0.25, 1.0);\n";
  ss << "  return o;\n}\n";
  return ss.str();
}

static std::string SigTypeName(const SigParam& p) {
  const int n = std::max(1, MaskComponentCount(p.mask));
  std::string type = p.componentType == D3D_REGISTER_COMPONENT_UINT32 ? "uint"
                   : p.componentType == D3D_REGISTER_COMPONENT_SINT32 ? "int"
                   : "float";
  if (n > 1) type += std::to_string(n);
  return type;
}

static std::string GeneratePassthroughHS(const ShaderMeta& meta) {
  const uint32_t cp = std::max(1u, meta.inControlPoints);
  const std::string topo = meta.tessDomain == "isoline" ? "line" : "triangle_cw";
  std::vector<SigParam> edges, inside, user;
  for (const auto& p : meta.patchConstants) {
    const std::string up = ToUpper(p.semanticName);
    if (up == "SV_TESSFACTOR") edges.push_back(p);
    else if (up == "SV_INSIDETESSFACTOR") inside.push_back(p);
    else user.push_back(p);
  }
  auto bySemIdx = [](const SigParam& a, const SigParam& b) { return a.semanticIndex < b.semanticIndex; };
  std::sort(edges.begin(), edges.end(), bySemIdx);
  std::sort(inside.begin(), inside.end(), bySemIdx);
  auto byRegMask = [](const SigParam& a, const SigParam& b) {
    return (a.registerIndex != b.registerIndex) ? (a.registerIndex < b.registerIndex) : (a.mask < b.mask);
  };
  std::sort(user.begin(), user.end(), byRegMask);
  std::vector<bool> userIsArr(user.size(), false);
  for (size_t i = 0; i < user.size(); ++i) {
    bool sharesReg = false;
    for (const auto& p : meta.patchConstants) {
      if (p.registerIndex == user[i].registerIndex &&
          (p.semanticName != user[i].semanticName || p.semanticIndex != user[i].semanticIndex || p.mask != user[i].mask)) {
        sharesReg = true;
        break;
      }
    }
    userIsArr[i] = !sharesReg && (user[i].mask != 15) && ((user[i].mask & 1) != 0);
  }

  std::ostringstream ss;
  ss << "struct HSCP {\n";
  for (size_t i = 0; i < meta.inputs.size(); ++i) {
    const auto& p = meta.inputs[i];
    const std::string up = ToUpper(p.semanticName);
    if (up == "SV_PRIMITIVEID" || up == "SV_OUTPUTCONTROLPOINTID") continue;
    ss << "  " << SigTypeName(p) << " v" << i << " : " << p.semanticName;
    if (p.semanticIndex > 0 || !StartsWith(up, "SV_")) ss << p.semanticIndex;
    ss << ";\n";
  }
  ss << "};\n";

  ss << "struct HSPatch {\n";
  if (!edges.empty()) ss << "  float edges[" << edges.size() << "] : SV_TessFactor;\n";
  if (inside.size() == 1) ss << "  float inside : SV_InsideTessFactor;\n";
  else if (inside.size() > 1) ss << "  float inside[" << inside.size() << "] : SV_InsideTessFactor;\n";
  for (size_t i = 0; i < user.size(); ++i) {
    ss << "  " << SigTypeName(user[i]) << " u" << i << (userIsArr[i] ? "[1]" : "") << " : " << user[i].semanticName << user[i].semanticIndex << ";\n";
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
    ss << "  o.u" << i << (userIsArr[i] ? "[0]" : "") << " = " << t << "(";
    for (int c = 0; c < n; ++c) {
      if (c) ss << ", ";
      if (p.componentType == D3D_REGISTER_COMPONENT_UINT32)
        ss << "(vPrim + " << (i * 3 + c + 1) << "u)";
      else if (p.componentType == D3D_REGISTER_COMPONENT_SINT32)
        ss << "((int)vPrim - " << (int(i) - c + 1) << ")";
      else
        ss << "((float)(vPrim + 1u) * " << (0.25f + 0.125f * float(i + c)) << ")";
    }
    ss << ");\n";
  }
  ss << "  return o;\n}\n";

  ss << "[domain(\"" << meta.tessDomain << "\")]\n"
     << "[partitioning(\"integer\")]\n"
     << "[outputtopology(\"" << topo << "\")]\n"
     << "[outputcontrolpoints(" << cp << ")]\n"
     << "[patchconstantfunc(\"PCF\")]\n"
     << "HSCP main(InputPatch<HSCP, " << cp << "> ip, uint id : SV_OutputControlPointID) {\n"
     << "  return ip[id];\n}\n";
  return ss.str();
}

static std::string GenerateCompanionDS(const ShaderMeta& meta) {
  const uint32_t outCP = std::max(1u, meta.outControlPoints);
  std::vector<SigParam> edges, inside, user;
  for (const auto& p : meta.patchConstants) {
    const std::string up = ToUpper(p.semanticName);
    if (up == "SV_TESSFACTOR") edges.push_back(p);
    else if (up == "SV_INSIDETESSFACTOR") inside.push_back(p);
    else user.push_back(p);
  }
  auto bySemIdx = [](const SigParam& a, const SigParam& b) { return a.semanticIndex < b.semanticIndex; };
  std::sort(edges.begin(), edges.end(), bySemIdx);
  std::sort(inside.begin(), inside.end(), bySemIdx);
  auto byRegMask = [](const SigParam& a, const SigParam& b) {
    return (a.registerIndex != b.registerIndex) ? (a.registerIndex < b.registerIndex) : (a.mask < b.mask);
  };
  std::sort(user.begin(), user.end(), byRegMask);
  std::vector<bool> userIsArr(user.size(), false);
  for (size_t i = 0; i < user.size(); ++i) {
    bool sharesReg = false;
    for (const auto& p : meta.patchConstants) {
      if (p.registerIndex == user[i].registerIndex &&
          (p.semanticName != user[i].semanticName || p.semanticIndex != user[i].semanticIndex || p.mask != user[i].mask)) {
        sharesReg = true;
        break;
      }
    }
    userIsArr[i] = !sharesReg && (user[i].mask != 15) && ((user[i].mask & 1) != 0);
  }

  const size_t patchFieldCount = edges.size() + inside.size() + user.size();
  const bool emitAllCP = (size_t(outCP) * meta.outputs.size() + patchFieldCount) <= 28;
  const std::string uvType = (meta.tessDomain == "quad" || meta.tessDomain == "isoline") ? "float2" : "float3";

  std::ostringstream ss;
  ss << "struct DSIn {\n";
  for (size_t i = 0; i < meta.outputs.size(); ++i) {
    const auto& p = meta.outputs[i];
    const std::string up = ToUpper(p.semanticName);
    ss << "  " << SigTypeName(p) << " c" << i << " : " << p.semanticName;
    if (p.semanticIndex > 0 || !StartsWith(up, "SV_")) ss << p.semanticIndex;
    ss << ";\n";
  }
  ss << "};\n";

  ss << "struct DSPatch {\n";
  if (!edges.empty()) ss << "  float edges[" << edges.size() << "] : SV_TessFactor;\n";
  if (inside.size() == 1) ss << "  float inside : SV_InsideTessFactor;\n";
  else if (inside.size() > 1) ss << "  float inside[" << inside.size() << "] : SV_InsideTessFactor;\n";
  for (size_t i = 0; i < user.size(); ++i) {
    ss << "  " << SigTypeName(user[i]) << " u" << i << (userIsArr[i] ? "[1]" : "") << " : " << user[i].semanticName << user[i].semanticIndex << ";\n";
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
    body << "  o.p_u" << i << " = patch.u" << i << (userIsArr[i] ? "[0]" : "") << ";\n";
  }
  if (emitAllCP) {
    for (uint32_t c = 0; c < outCP; ++c) {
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
      if (outCP > 1) {
        ss << "  " << t << " cpL_" << i << " : TEXCOORD" << tc++ << ";\n";
        body << "  o.cpL_" << i << " = op[" << (outCP - 1) << "].c" << i << ";\n";
      }
      if (meta.outputs[i].componentType == D3D_REGISTER_COMPONENT_FLOAT32) {
        ss << "  " << t << " cpB_" << i << " : TEXCOORD" << tc++ << ";\n";
        body << "  o.cpB_" << i << " = (" << t << ")0;\n";
        body << "  [unroll] for (uint k = 0; k < " << outCP << "u; ++k) o.cpB_" << i << " += op[k].c" << i << " * (uv.x + (float)k * 0.0625);\n";
      }
    }
  }
  ss << "  float2 domLoc : TEXCOORD" << tc++ << ";\n";
  body << "  o.domLoc = uv.xy;\n";
  ss << "};\n";

  ss << "[domain(\"" << meta.tessDomain << "\")]\n"
     << "DSOut main(DSPatch patch, " << uvType << " uv : SV_DomainLocation, const OutputPatch<DSIn, " << outCP << "> op) {\n"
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
  uint16_t cbStride = 0;
};

struct IfceClassInstance {
  std::string name;
  uint16_t typeId = 0;
  uint16_t cbSlot = 0;
  uint16_t cbOffset = 0;
};

struct IfceInfo {
  bool valid = false;
  uint32_t slotCount = 0;
  std::vector<IfceClassType> classTypes;
  std::vector<IfceClassInstance> classInstances;
  std::vector<std::vector<std::pair<uint16_t, uint32_t>>> slotOptions;
};

static bool FindDxbcChunk(const std::vector<uint8_t>& dxbc, const char tag[4], size_t& outOffset, size_t& outSize) {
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
      outOffset = size_t(off) + 8;
      outSize = sz;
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
  auto rdStr = [&](size_t o) -> std::string {
    if (o >= sz) return {};
    size_t end = o;
    while (end < sz && p[end] != 0) ++end;
    return std::string(reinterpret_cast<const char*>(p + o), end - o);
  };

  const uint32_t instCount = rd32(0);
  const uint32_t typeCount = rd32(4);
  const uint32_t recCount = rd32(8);
  const uint32_t slotCount = rd32(12);
  const uint32_t instOff = rd32(16);
  const uint32_t typeOff = rd32(20);
  const uint32_t slotOff = rd32(24);
  info.slotCount = slotCount;

  info.classTypes.resize(typeCount);
  for (uint32_t i = 0; i < typeCount; ++i) {
    const size_t o = size_t(typeOff) + size_t(i) * 12;
    if (o + 12 > sz) return info;
    info.classTypes[i].name = rdStr(rd32(o));
    info.classTypes[i].id = uint16_t(i);
    info.classTypes[i].cbStride = rd16(o + 6);
  }

  info.classInstances.resize(instCount);
  for (uint32_t i = 0; i < instCount; ++i) {
    const size_t o = size_t(instOff) + size_t(i) * 16;
    if (o + 16 > sz) return info;
    info.classInstances[i].name = rdStr(rd32(o));
    info.classInstances[i].typeId = rd16(o + 4);
    info.classInstances[i].cbSlot = rd16(o + 8);
    info.classInstances[i].cbOffset = rd16(o + 10);
  }

  info.slotOptions.resize(slotCount);
  uint32_t startSlot = 0;
  for (uint32_t r = 0; r < recCount; ++r) {
    const size_t o = size_t(slotOff) + size_t(r) * 16;
    if (o + 16 > sz) return info;
    const uint32_t span = rd32(o);
    const uint32_t count = rd32(o + 4);
    const uint32_t typeIdOff = rd32(o + 8);
    const uint32_t tableIdOff = rd32(o + 12);
    std::vector<std::pair<uint16_t, uint32_t>> opts;
    for (uint32_t k = 0; k < count; ++k) {
      opts.push_back({rd16(size_t(typeIdOff) + size_t(k) * 2), rd32(size_t(tableIdOff) + size_t(k) * 4)});
    }
    for (uint32_t s = 0; s < span && startSlot + s < slotCount; ++s) {
      info.slotOptions[startSlot + s] = opts;
    }
    startSlot += span;
  }
  info.valid = true;
  return info;
}

static CompareResult VerifyD3D11InterfacePair(const std::vector<uint8_t>& origBc, const std::vector<uint8_t>& newBc,
                                              const ShaderMeta& meta, int trials, uint32_t maxUlp,
                                              uint32_t refactorUlp, bool useHardware, bool verbose) {
  CompareResult overall;
  const IfceInfo origIfce = ParseIfceChunk(origBc);
  if (!origIfce.valid || origIfce.slotCount == 0) {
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
  HRESULT hr = D3D11CreateDevice(nullptr, useHardware ? D3D_DRIVER_TYPE_HARDWARE : D3D_DRIVER_TYPE_WARP,
                                 nullptr, 0, &fl, 1, D3D11_SDK_VERSION, &dev, nullptr, &ctx);
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "D3D11CreateDevice " + FormatHR(hr);
    return overall;
  }

  ComPtr<ID3D11ClassLinkage> origLinkage, newLinkage;
  if (FAILED(dev->CreateClassLinkage(&origLinkage)) || FAILED(dev->CreateClassLinkage(&newLinkage))) {
    overall.status = CompareResult::SKIP;
    overall.detail = "CreateClassLinkage failed";
    return overall;
  }

  ComPtr<ID3D11PixelShader> origPS, newPS;
  hr = dev->CreatePixelShader(origBc.data(), origBc.size(), origLinkage.Get(), &origPS);
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "CreatePixelShader orig " + FormatHR(hr);
    return overall;
  }
  hr = dev->CreatePixelShader(newBc.data(), newBc.size(), newLinkage.Get(), &newPS);
  if (FAILED(hr)) {
    overall.status = CompareResult::FAIL;
    overall.detail = "CreatePixelShader new " + FormatHR(hr);
    return overall;
  }

  std::string vsSrc = GeneratePassthroughVS(meta.inputs, false);
  ComPtr<ID3DBlob> vsBlob, errBlob;
  {
    std::lock_guard<std::mutex> lk(gCompilerMtx);
    hr = D3DCompile(vsSrc.c_str(), vsSrc.size(), "ifcevs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &vsBlob, &errBlob);
  }
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "compile D3D11 passthrough VS failed";
    return overall;
  }
  ComPtr<ID3D11VertexShader> vs;
  if (FAILED(dev->CreateVertexShader(vsBlob->GetBufferPointer(), vsBlob->GetBufferSize(), nullptr, &vs))) {
    overall.status = CompareResult::SKIP;
    overall.detail = "CreateVertexShader failed";
    return overall;
  }

  constexpr UINT W = 16, H = 16;
  D3D11_TEXTURE2D_DESC rtd = {};
  rtd.Width = W; rtd.Height = H; rtd.MipLevels = 1; rtd.ArraySize = 1;
  rtd.Format = DXGI_FORMAT_R32G32B32A32_FLOAT; rtd.SampleDesc.Count = 1;
  rtd.Usage = D3D11_USAGE_DEFAULT; rtd.BindFlags = D3D11_BIND_RENDER_TARGET;
  ComPtr<ID3D11Texture2D> rtTex, stOrig, stNew;
  ComPtr<ID3D11RenderTargetView> rtv;
  if (FAILED(dev->CreateTexture2D(&rtd, nullptr, &rtTex)) || FAILED(dev->CreateRenderTargetView(rtTex.Get(), nullptr, &rtv))) {
    overall.status = CompareResult::SKIP;
    overall.detail = "Create RTV failed";
    return overall;
  }
  D3D11_TEXTURE2D_DESC stdsc = rtd;
  stdsc.Usage = D3D11_USAGE_STAGING; stdsc.BindFlags = 0; stdsc.CPUAccessFlags = D3D11_CPU_ACCESS_READ;
  if (FAILED(dev->CreateTexture2D(&stdsc, nullptr, &stOrig)) || FAILED(dev->CreateTexture2D(&stdsc, nullptr, &stNew))) {
    overall.status = CompareResult::SKIP;
    overall.detail = "Create staging RT failed";
    return overall;
  }

  UINT maxSrv = 0, maxSamp = 0, maxCb = 0;
  for (const auto& kv : meta.bindings) {
    const auto& b = kv.second;
    if (b.kind == BindingKind::SRV) maxSrv = std::max(maxSrv, b.bindPoint + std::max(1u, b.bindCount));
    else if (b.kind == BindingKind::Sampler) maxSamp = std::max(maxSamp, b.bindPoint + std::max(1u, b.bindCount));
    else if (b.kind == BindingKind::CBV) maxCb = std::max(maxCb, b.bindPoint + std::max(1u, b.bindCount));
  }

  std::vector<ComPtr<ID3D11ShaderResourceView>> srvs(maxSrv);
  for (UINT i = 0; i < maxSrv; ++i) {
    std::vector<uint8_t> texels;
    FillTexelData(texels, DXGI_FORMAT_R32G32B32A32_FLOAT, W * H, 0x1100ULL + i * 131ULL);
    D3D11_TEXTURE2D_DESC td = rtd;
    td.BindFlags = D3D11_BIND_SHADER_RESOURCE;
    D3D11_SUBRESOURCE_DATA init = {texels.data(), W * 16, 0};
    ComPtr<ID3D11Texture2D> tex;
    if (FAILED(dev->CreateTexture2D(&td, &init, &tex)) || FAILED(dev->CreateShaderResourceView(tex.Get(), nullptr, &srvs[i]))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "Create D3D11 SRV failed";
      return overall;
    }
  }
  std::vector<ID3D11ShaderResourceView*> srvPtrs(maxSrv);
  for (UINT i = 0; i < maxSrv; ++i) srvPtrs[i] = srvs[i].Get();

  std::vector<ComPtr<ID3D11SamplerState>> samps(maxSamp);
  std::vector<ID3D11SamplerState*> sampPtrs(maxSamp);
  for (UINT i = 0; i < maxSamp; ++i) {
    D3D11_SAMPLER_DESC sd = {};
    sd.Filter = D3D11_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D11_TEXTURE_ADDRESS_WRAP;
    sd.MaxLOD = D3D11_FLOAT32_MAX;
    if (FAILED(dev->CreateSamplerState(&sd, &samps[i]))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateSamplerState failed";
      return overall;
    }
    sampPtrs[i] = samps[i].Get();
  }

  std::vector<ComPtr<ID3D11Buffer>> cbs(maxCb);
  std::vector<ID3D11Buffer*> cbPtrs(maxCb);
  std::vector<UINT> cbSizes(maxCb, 64);
  for (const auto& kv : meta.bindings) {
    const auto& b = kv.second;
    if (b.kind == BindingKind::CBV && b.bindPoint < maxCb)
      cbSizes[b.bindPoint] = std::max<UINT>(cbSizes[b.bindPoint], static_cast<UINT>(AlignUp(std::max<UINT>(64, b.cbByteSize), 16)));
  }
  for (UINT i = 0; i < maxCb; ++i) {
    D3D11_BUFFER_DESC bd = {};
    bd.ByteWidth = cbSizes[i];
    bd.Usage = D3D11_USAGE_DEFAULT;
    bd.BindFlags = D3D11_BIND_CONSTANT_BUFFER;
    if (FAILED(dev->CreateBuffer(&bd, nullptr, &cbs[i]))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateBuffer CB failed";
      return overall;
    }
    cbPtrs[i] = cbs[i].Get();
  }

  D3D11_VIEWPORT vp = {0, 0, float(W), float(H), 0, 1};
  ctx->RSSetViewports(1, &vp);
  ctx->IASetPrimitiveTopology(D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  ctx->IASetInputLayout(nullptr);
  ctx->VSSetShader(vs.Get(), nullptr, 0);
  ID3D11RenderTargetView* rtvPtr = rtv.Get();
  ctx->OMSetRenderTargets(1, &rtvPtr, nullptr);
  if (maxSrv) ctx->PSSetShaderResources(0, maxSrv, srvPtrs.data());
  if (maxSamp) ctx->PSSetSamplers(0, maxSamp, sampPtrs.data());
  if (maxCb) ctx->PSSetConstantBuffers(0, maxCb, cbPtrs.data());

  const uint32_t effMaxUlp = meta.refactoringAllowed ? std::max(maxUlp, refactorUlp) : maxUlp;
  const int effTrials = std::max(trials, 2);
  for (int t = 0; t < effTrials; ++t) {
    uint64_t s = 0x51F0ULL + uint64_t(t) * 9973ULL;
    for (UINT i = 0; i < maxCb; ++i) {
      std::vector<uint8_t> data(cbSizes[i], 0);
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

    std::vector<ComPtr<ID3D11ClassInstance>> origInsts(origIfce.slotCount), newInsts(origIfce.slotCount);
    std::vector<ID3D11ClassInstance*> origInstPtrs(origIfce.slotCount), newInstPtrs(origIfce.slotCount);
    for (uint32_t slot = 0; slot < origIfce.slotCount; ++slot) {
      const auto& opts = origIfce.slotOptions[slot];
      if (opts.empty()) {
        overall.status = CompareResult::SKIP;
        overall.detail = "empty IFCE slot options";
        return overall;
      }
      const auto pick = opts[(size_t(t) + size_t(slot)) % opts.size()];
      const uint16_t origTypeId = pick.first;
      const uint32_t origTableId = pick.second;
      if (origTypeId >= origIfce.classTypes.size()) {
        overall.status = CompareResult::SKIP;
        overall.detail = "IFCE typeId out of range";
        return overall;
      }
      UINT cbSlot = 0, cbOff = 0;
      if (origIfce.classTypes[origTypeId].cbStride > 0) {
        for (const auto& ci : origIfce.classInstances) {
          if (ci.typeId == origTypeId && ci.cbSlot != 0xFFFFu && ci.cbOffset != 0xFFFFu) {
            cbSlot = ci.cbSlot;
            cbOff = ci.cbOffset;
            break;
          }
        }
      }
      const std::string& origName = origIfce.classTypes[origTypeId].name;
      const std::string newName = "CFt" + std::to_string(origTableId);
      hr = origLinkage->CreateClassInstance(origName.c_str(), cbSlot, cbOff, 0, 0, &origInsts[slot]);
      if (FAILED(hr)) {
        overall.status = CompareResult::SKIP;
        overall.detail = "orig CreateClassInstance(" + origName + ") " + FormatHR(hr);
        return overall;
      }
      hr = newLinkage->CreateClassInstance(newName.c_str(), cbSlot, cbOff, 0, 0, &newInsts[slot]);
      if (FAILED(hr)) {
        overall.status = CompareResult::FAIL;
        overall.detail = "new CreateClassInstance(" + newName + ") " + FormatHR(hr);
        return overall;
      }
      origInstPtrs[slot] = origInsts[slot].Get();
      newInstPtrs[slot] = newInsts[slot].Get();
    }

    const float clr[4] = {-7.25f, 3.5f, -1.75f, 9.125f};
    ctx->ClearRenderTargetView(rtv.Get(), clr);
    ctx->PSSetShader(origPS.Get(), origInstPtrs.data(), origIfce.slotCount);
    ctx->Draw(3, 0);
    ctx->CopyResource(stOrig.Get(), rtTex.Get());

    ctx->ClearRenderTargetView(rtv.Get(), clr);
    ctx->PSSetShader(newPS.Get(), newInstPtrs.data(), origIfce.slotCount);
    ctx->Draw(3, 0);
    ctx->CopyResource(stNew.Get(), rtTex.Get());

    D3D11_MAPPED_SUBRESOURCE ma = {}, mb = {};
    if (FAILED(ctx->Map(stOrig.Get(), 0, D3D11_MAP_READ, 0, &ma)) ||
        FAILED(ctx->Map(stNew.Get(), 0, D3D11_MAP_READ, 0, &mb))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "D3D11 Map staging failed";
      return overall;
    }
    CompareResult part;
    CompareTextureBytes(static_cast<const uint8_t*>(ma.pData), static_cast<const uint8_t*>(mb.pData),
                        W, H, 1, ma.RowPitch, DXGI_FORMAT_R32G32B32A32_FLOAT, effMaxUlp,
                        meta.hasMin16Float, "d3d11_rt0(t" + std::to_string(t) + ")", part);
    ctx->Unmap(stOrig.Get(), 0);
    ctx->Unmap(stNew.Get(), 0);
    MergeCompare(overall, part);
    if (overall.status == CompareResult::FAIL) break;
  }

  overall.detail = meta.refactoringAllowed ? "[d3d11 refactor]" : "[d3d11 strict]";
  if (verbose) {
    std::printf("%s  elems=%llu  nan=%llu  max_ulp=%u  max_abs=%.3e  %s\n",
                overall.status == CompareResult::EXACT ? "EXACT" : (overall.status == CompareResult::FAIL ? "FAIL" : "SKIP"),
                static_cast<unsigned long long>(overall.totalElements),
                static_cast<unsigned long long>(overall.nanInfMatches),
                overall.maxUlp, overall.maxAbs, overall.detail.c_str());
    std::fflush(stdout);
  }
  return overall;
}

// -----------------------------------------------------------------------------
// Main Pair Verification
// -----------------------------------------------------------------------------

static CompareResult VerifyPair(WorkerCtx& ctx, const std::string& origPath, const std::string& newPath,
                                int trials, uint32_t maxUlp, uint32_t refactorUlp, bool verbose) {
  CompareResult overall;
  const auto origBc = LoadFile(origPath);
  const auto newBc = LoadFile(newPath);
  if (origBc.empty() || newBc.empty()) {
    overall.status = CompareResult::SKIP;
    overall.detail = "missing bytecode file";
    return overall;
  }

  ShaderMeta origMeta, newMeta;
  ParseDisassembly(origBc, origMeta);
  ParseReflection(origBc, origMeta, true);
  ParseReflection(newBc, newMeta, true);

  if (origMeta.stage == ShaderStage::Unknown) origMeta.stage = newMeta.stage;
  if (origMeta.stage == ShaderStage::Unknown) {
    overall.status = CompareResult::SKIP;
    overall.detail = "unknown shader stage";
    return overall;
  }

  ShaderMeta meta = newMeta;
  meta.stage = origMeta.stage;
  meta.isSm51 = origMeta.isSm51 || newMeta.isSm51;
  meta.refactoringAllowed = origMeta.refactoringAllowed;
  meta.hasMin16Float = origMeta.hasMin16Float;
  meta.hasInnerCoverage = origMeta.hasInnerCoverage || newMeta.hasInnerCoverage;
  meta.hasStencilRef = origMeta.hasStencilRef || newMeta.hasStencilRef;
  meta.hasDepthOut = origMeta.hasDepthOut || newMeta.hasDepthOut;
  meta.usesThreadOrGroupId = origMeta.usesThreadOrGroupId || newMeta.usesThreadOrGroupId;
  if (origMeta.stage == ShaderStage::CS) {
    meta.tgX = origMeta.tgX; meta.tgY = origMeta.tgY; meta.tgZ = origMeta.tgZ;
  }
  meta.gsTopoType = origMeta.gsTopoType;
  meta.gsTopo = origMeta.gsTopo;
  meta.tessDomain = origMeta.tessDomain;
  meta.inControlPoints = origMeta.inControlPoints ? origMeta.inControlPoints : newMeta.inControlPoints;
  meta.outControlPoints = origMeta.outControlPoints ? origMeta.outControlPoints : newMeta.outControlPoints;
  if (!origMeta.patchConstants.empty()) meta.patchConstants = origMeta.patchConstants;
  MergeBindings(meta, origMeta);

  if (HasIfceChunk(origBc)) {
    return VerifyD3D11InterfacePair(origBc, newBc, meta, trials, maxUlp, refactorUlp, ctx.useHardware, verbose);
  }

  // Build Root Signature from union of bindings.
  // Root param 0: bounded CBV/SRV/UAV table (if any)
  // Root param 1: bounded Sampler table (if any)
  // Subsequent root params: one table per unbounded range (16 backing descriptors each)
  std::vector<BindingInfo> boundedCsu, boundedSamp, unboundedCsu, unboundedSamp;
  for (const auto& kv : meta.bindings) {
    const auto& bi = kv.second;
    if (bi.kind == BindingKind::Sampler) {
      if (bi.bindCount == 0) unboundedSamp.push_back(bi);
      else boundedSamp.push_back(bi);
    } else {
      if (bi.bindCount == 0) unboundedCsu.push_back(bi);
      else boundedCsu.push_back(bi);
    }
  }

  uint32_t totalCsuDesc = 0;
  for (const auto& b : boundedCsu) totalCsuDesc += b.bindCount;
  totalCsuDesc += static_cast<uint32_t>(unboundedCsu.size()) * 16u;
  uint32_t totalSampDesc = 0;
  for (const auto& b : boundedSamp) totalSampDesc += b.bindCount;
  totalSampDesc += static_cast<uint32_t>(unboundedSamp.size()) * 16u;

  std::vector<D3D12_DESCRIPTOR_RANGE1> boundedCsuRanges, boundedSampRanges;
  std::vector<std::vector<D3D12_DESCRIPTOR_RANGE1>> unboundedRanges;
  std::vector<D3D12_ROOT_PARAMETER1> rootParams;
  int rpBoundedCsu = -1, rpBoundedSamp = -1;
  std::vector<std::pair<int, uint32_t>> rpUnboundedCsu, rpUnboundedSamp;

  uint32_t csuCursor = 0;
  for (const auto& b : boundedCsu) {
    D3D12_DESCRIPTOR_RANGE1 r = {};
    r.RangeType = b.kind == BindingKind::CBV ? D3D12_DESCRIPTOR_RANGE_TYPE_CBV
                : b.kind == BindingKind::UAV ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                             : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    r.NumDescriptors = b.bindCount;
    r.BaseShaderRegister = b.bindPoint;
    r.RegisterSpace = b.space;
    r.Flags = b.kind == BindingKind::CBV ? D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
                                         : D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
    r.OffsetInDescriptorsFromTableStart = csuCursor;
    boundedCsuRanges.push_back(r);
    csuCursor += b.bindCount;
  }
  uint32_t sampCursor = 0;
  for (const auto& b : boundedSamp) {
    D3D12_DESCRIPTOR_RANGE1 r = {};
    r.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    r.NumDescriptors = b.bindCount;
    r.BaseShaderRegister = b.bindPoint;
    r.RegisterSpace = b.space;
    r.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_NONE;
    r.OffsetInDescriptorsFromTableStart = sampCursor;
    boundedSampRanges.push_back(r);
    sampCursor += b.bindCount;
  }

  if (!boundedCsuRanges.empty()) {
    D3D12_ROOT_PARAMETER1 rp = {};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = static_cast<UINT>(boundedCsuRanges.size());
    rp.DescriptorTable.pDescriptorRanges = boundedCsuRanges.data();
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rpBoundedCsu = static_cast<int>(rootParams.size());
    rootParams.push_back(rp);
  }
  if (!boundedSampRanges.empty()) {
    D3D12_ROOT_PARAMETER1 rp = {};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = static_cast<UINT>(boundedSampRanges.size());
    rp.DescriptorTable.pDescriptorRanges = boundedSampRanges.data();
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rpBoundedSamp = static_cast<int>(rootParams.size());
    rootParams.push_back(rp);
  }

  unboundedRanges.reserve(unboundedCsu.size() + unboundedSamp.size());
  for (const auto& b : unboundedCsu) {
    D3D12_DESCRIPTOR_RANGE1 r = {};
    r.RangeType = b.kind == BindingKind::CBV ? D3D12_DESCRIPTOR_RANGE_TYPE_CBV
                : b.kind == BindingKind::UAV ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                                             : D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    r.NumDescriptors = UINT_MAX;
    r.BaseShaderRegister = b.bindPoint;
    r.RegisterSpace = b.space;
    r.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE;
    r.OffsetInDescriptorsFromTableStart = 0;
    unboundedRanges.push_back({r});
    D3D12_ROOT_PARAMETER1 rp = {};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = 1;
    rp.DescriptorTable.pDescriptorRanges = unboundedRanges.back().data();
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rpUnboundedCsu.push_back({static_cast<int>(rootParams.size()), csuCursor});
    csuCursor += 16u;
    rootParams.push_back(rp);
  }
  for (const auto& b : unboundedSamp) {
    D3D12_DESCRIPTOR_RANGE1 r = {};
    r.RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    r.NumDescriptors = UINT_MAX;
    r.BaseShaderRegister = b.bindPoint;
    r.RegisterSpace = b.space;
    r.Flags = D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE;
    r.OffsetInDescriptorsFromTableStart = 0;
    unboundedRanges.push_back({r});
    D3D12_ROOT_PARAMETER1 rp = {};
    rp.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    rp.DescriptorTable.NumDescriptorRanges = 1;
    rp.DescriptorTable.pDescriptorRanges = unboundedRanges.back().data();
    rp.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    rpUnboundedSamp.push_back({static_cast<int>(rootParams.size()), sampCursor});
    sampCursor += 16u;
    rootParams.push_back(rp);
  }

  D3D12_VERSIONED_ROOT_SIGNATURE_DESC vrsd = {};
  vrsd.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
  vrsd.Desc_1_1.NumParameters = static_cast<UINT>(rootParams.size());
  vrsd.Desc_1_1.pParameters = rootParams.empty() ? nullptr : rootParams.data();
  vrsd.Desc_1_1.Flags = (meta.stage == ShaderStage::CS)
      ? D3D12_ROOT_SIGNATURE_FLAG_NONE
      : (D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT |
         D3D12_ROOT_SIGNATURE_FLAG_ALLOW_STREAM_OUTPUT);

  ComPtr<ID3DBlob> rsBlob, rsErr;
  HRESULT hr = S_OK;
  {
    std::lock_guard<std::mutex> lk(gCompilerMtx);
    hr = D3D12SerializeVersionedRootSignature(&vrsd, &rsBlob, &rsErr);
  }
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "root sig serialize " + FormatHR(hr);
    return overall;
  }
  ComPtr<ID3D12RootSignature> rs;
  {
    std::lock_guard<std::mutex> lk(gCompilerMtx);
    hr = ctx.device->CreateRootSignature(0, rsBlob->GetBufferPointer(), rsBlob->GetBufferSize(), IID_PPV_ARGS(&rs));
  }
  if (FAILED(hr)) {
    overall.status = CompareResult::SKIP;
    overall.detail = "CreateRootSignature " + FormatHR(hr);
    return overall;
  }

  // Create descriptor heaps
  ComPtr<ID3D12DescriptorHeap> csuHeap, sampHeap;
  if (totalCsuDesc > 0) {
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = totalCsuDesc;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&csuHeap)))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateDescriptorHeap CSU failed";
      return overall;
    }
  }
  if (totalSampDesc > 0) {
    D3D12_DESCRIPTOR_HEAP_DESC hd = {};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
    hd.NumDescriptors = totalSampDesc;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&sampHeap)))) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateDescriptorHeap Sampler failed";
      return overall;
    }
  }

  // Build PSOs
  ComPtr<ID3D12PipelineState> psoOrig, psoNew;
  ComPtr<ID3DBlob> helperVsBlob, helperHsBlob, helperDsBlob;
  std::vector<DXGI_FORMAT> rtvFormats;
  std::vector<D3D12_INPUT_ELEMENT_DESC> inputElems;
  std::vector<D3D12_SO_DECLARATION_ENTRY> soEntries;
  std::vector<UINT> soStrides;
  std::map<uint32_t, std::vector<bool>> streamFloatMap;
  bool useDsv = false;

  if (meta.stage == ShaderStage::CS) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.CS = {origBc.data(), origBc.size()};
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateComputePipelineState(&psd, IID_PPV_ARGS(&psoOrig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateComputePSO orig " + FormatHR(hr);
      return overall;
    }
    psd.CS = {newBc.data(), newBc.size()};
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateComputePipelineState(&psd, IID_PPV_ARGS(&psoNew));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateComputePSO new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::PS) {
    std::string vsSrc = GeneratePassthroughVS(meta.inputs, false);
    ComPtr<ID3DBlob> err;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = D3DCompile(vsSrc.c_str(), vsSrc.size(), "ptvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &helperVsBlob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile passthrough VS failed";
      return overall;
    }
    int maxRt = -1;
    for (const auto& o : meta.outputs) {
      if (ToUpper(o.semanticName) == "SV_TARGET") maxRt = std::max(maxRt, static_cast<int>(o.semanticIndex));
    }
    if (maxRt >= 0) {
      rtvFormats.assign(static_cast<size_t>(maxRt + 1), DXGI_FORMAT_R32G32B32A32_FLOAT);
      for (const auto& o : meta.outputs) {
        if (ToUpper(o.semanticName) == "SV_TARGET") {
          rtvFormats[o.semanticIndex] = FormatForComponents(o.componentType, 4);
        }
      }
    }
    useDsv = meta.hasDepthOut || meta.hasStencilRef;

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {helperVsBlob->GetBufferPointer(), helperVsBlob->GetBufferSize()};
    psd.PS = {origBc.data(), origBc.size()};
    for (UINT i = 0; i < 8; ++i) psd.BlendState.RenderTarget[i].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    if (meta.hasInnerCoverage && ctx.opts.ConservativeRasterizationTier != D3D12_CONSERVATIVE_RASTERIZATION_TIER_NOT_SUPPORTED)
      psd.RasterizerState.ConservativeRaster = D3D12_CONSERVATIVE_RASTERIZATION_MODE_ON;
    psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    psd.NumRenderTargets = static_cast<UINT>(rtvFormats.size());
    for (size_t i = 0; i < rtvFormats.size(); ++i) psd.RTVFormats[i] = rtvFormats[i];
    if (useDsv) {
      psd.DSVFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
      psd.DepthStencilState.DepthEnable = TRUE;
      psd.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
      psd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
      psd.DepthStencilState.StencilEnable = meta.hasStencilRef ? TRUE : FALSE;
      psd.DepthStencilState.StencilWriteMask = 0xFF;
      psd.DepthStencilState.FrontFace = {D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_REPLACE, D3D12_STENCIL_OP_REPLACE, D3D12_COMPARISON_FUNC_ALWAYS};
      psd.DepthStencilState.BackFace = psd.DepthStencilState.FrontFace;
    }
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoOrig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(PS) orig " + FormatHR(hr);
      return overall;
    }
    psd.PS = {newBc.data(), newBc.size()};
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoNew));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(PS) new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::VS) {
    UINT offset = 0;
    for (const auto& p : meta.inputs) {
      const std::string up = ToUpper(p.semanticName);
      if (up == "SV_VERTEXID" || up == "SV_INSTANCEID" || up == "SV_PRIMITIVEID") continue;
      D3D12_INPUT_ELEMENT_DESC ie = {};
      ie.SemanticName = p.semanticName.c_str();
      ie.SemanticIndex = p.semanticIndex;
      ie.Format = DXGI_FORMAT_R32G32B32A32_FLOAT;
      if (p.componentType == D3D_REGISTER_COMPONENT_UINT32) ie.Format = DXGI_FORMAT_R32G32B32A32_UINT;
      else if (p.componentType == D3D_REGISTER_COMPONENT_SINT32) ie.Format = DXGI_FORMAT_R32G32B32A32_SINT;
      ie.AlignedByteOffset = offset;
      ie.InputSlotClass = D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA;
      inputElems.push_back(ie);
      offset += 16;
    }
    if (!BuildSoEntries(meta.outputs, soEntries, soStrides, streamFloatMap)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "VS has no stream-out outputs";
      return overall;
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {origBc.data(), origBc.size()};
    psd.InputLayout = {inputElems.empty() ? nullptr : inputElems.data(), static_cast<UINT>(inputElems.size())};
    psd.StreamOutput.pSODeclaration = soEntries.data();
    psd.StreamOutput.NumEntries = static_cast<UINT>(soEntries.size());
    psd.StreamOutput.pBufferStrides = soStrides.data();
    psd.StreamOutput.NumStrides = 4;
    psd.StreamOutput.RasterizedStream = D3D12_SO_NO_RASTERIZED_STREAM;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoOrig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(VS) orig " + FormatHR(hr);
      return overall;
    }
    psd.VS = {newBc.data(), newBc.size()};
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoNew));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(VS) new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::GS) {
    std::string vsSrc = GeneratePassthroughVS(meta.inputs, true);
    ComPtr<ID3DBlob> err;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = D3DCompile(vsSrc.c_str(), vsSrc.size(), "gsvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &helperVsBlob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile GS passthrough VS failed";
      return overall;
    }
    if (!BuildSoEntries(meta.outputs, soEntries, soStrides, streamFloatMap)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "GS has no stream-out outputs";
      return overall;
    }

    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {helperVsBlob->GetBufferPointer(), helperVsBlob->GetBufferSize()};
    psd.GS = {origBc.data(), origBc.size()};
    psd.StreamOutput.pSODeclaration = soEntries.data();
    psd.StreamOutput.NumEntries = static_cast<UINT>(soEntries.size());
    psd.StreamOutput.pBufferStrides = soStrides.data();
    psd.StreamOutput.NumStrides = 4;
    psd.StreamOutput.RasterizedStream = D3D12_SO_NO_RASTERIZED_STREAM;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psd.PrimitiveTopologyType = meta.gsTopoType;
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoOrig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(GS) orig " + FormatHR(hr);
      return overall;
    }
    psd.GS = {newBc.data(), newBc.size()};
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoNew));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(GS) new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::DS) {
    std::string vsSrc = GeneratePassthroughVS(meta.inputs, true);
    std::string hsSrc = GeneratePassthroughHS(meta);
    ComPtr<ID3DBlob> err;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = D3DCompile(vsSrc.c_str(), vsSrc.size(), "dsvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &helperVsBlob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile DS passthrough VS failed";
      return overall;
    }
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = D3DCompile(hsSrc.c_str(), hsSrc.size(), "dshs", nullptr, nullptr, "main", "hs_5_0", 0, 0, &helperHsBlob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile DS passthrough HS failed: " +
          (err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : FormatHR(hr));
      return overall;
    }
    if (!BuildSoEntries(meta.outputs, soEntries, soStrides, streamFloatMap)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "DS has no stream-out outputs";
      return overall;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {helperVsBlob->GetBufferPointer(), helperVsBlob->GetBufferSize()};
    psd.HS = {helperHsBlob->GetBufferPointer(), helperHsBlob->GetBufferSize()};
    psd.DS = {origBc.data(), origBc.size()};
    psd.StreamOutput.pSODeclaration = soEntries.data();
    psd.StreamOutput.NumEntries = static_cast<UINT>(soEntries.size());
    psd.StreamOutput.pBufferStrides = soStrides.data();
    psd.StreamOutput.NumStrides = 4;
    psd.StreamOutput.RasterizedStream = D3D12_SO_NO_RASTERIZED_STREAM;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoOrig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(DS) orig " + FormatHR(hr);
      return overall;
    }
    psd.DS = {newBc.data(), newBc.size()};
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoNew));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(DS) new " + FormatHR(hr);
      return overall;
    }
  } else if (meta.stage == ShaderStage::HS) {
    std::string vsSrc = GeneratePassthroughVS(meta.inputs, true);
    std::string dsSrc = GenerateCompanionDS(meta);
    ComPtr<ID3DBlob> err;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = D3DCompile(vsSrc.c_str(), vsSrc.size(), "hsvs", nullptr, nullptr, "main", "vs_5_0", 0, 0, &helperVsBlob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile HS passthrough VS failed";
      return overall;
    }
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = D3DCompile(dsSrc.c_str(), dsSrc.size(), "hsds", nullptr, nullptr, "main", "ds_5_0", 0, 0, &helperDsBlob, &err);
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "compile HS companion DS failed: " +
          (err ? std::string(static_cast<const char*>(err->GetBufferPointer()), err->GetBufferSize()) : FormatHR(hr));
      return overall;
    }
    std::vector<uint8_t> dsBc(
        static_cast<const uint8_t*>(helperDsBlob->GetBufferPointer()),
        static_cast<const uint8_t*>(helperDsBlob->GetBufferPointer()) + helperDsBlob->GetBufferSize());
    ShaderMeta dsMeta;
    ParseReflection(dsBc, dsMeta, true);
    if (!BuildSoEntries(dsMeta.outputs, soEntries, soStrides, streamFloatMap)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "HS companion DS has no stream-out outputs";
      return overall;
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC psd = {};
    psd.pRootSignature = rs.Get();
    psd.VS = {helperVsBlob->GetBufferPointer(), helperVsBlob->GetBufferSize()};
    psd.HS = {origBc.data(), origBc.size()};
    psd.DS = {helperDsBlob->GetBufferPointer(), helperDsBlob->GetBufferSize()};
    psd.StreamOutput.pSODeclaration = soEntries.data();
    psd.StreamOutput.NumEntries = static_cast<UINT>(soEntries.size());
    psd.StreamOutput.pBufferStrides = soStrides.data();
    psd.StreamOutput.NumStrides = 4;
    psd.StreamOutput.RasterizedStream = D3D12_SO_NO_RASTERIZED_STREAM;
    psd.SampleMask = UINT_MAX;
    psd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    psd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    psd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_PATCH;
    psd.SampleDesc.Count = 1;
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoOrig));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::SKIP;
      overall.detail = "CreateGraphicsPSO(HS) orig " + FormatHR(hr);
      return overall;
    }
    psd.HS = {newBc.data(), newBc.size()};
    {
      std::lock_guard<std::mutex> lk(gCompilerMtx);
      hr = ctx.device->CreateGraphicsPipelineState(&psd, IID_PPV_ARGS(&psoNew));
    }
    if (FAILED(hr)) {
      overall.status = CompareResult::FAIL;
      overall.detail = "CreateGraphicsPSO(HS) new " + FormatHR(hr);
      return overall;
    }
  }

  // Allocate & populate resources for all bindings
  std::vector<ComPtr<ID3D12Resource>> keepAlive;
  std::vector<std::pair<BindingInfo, ComPtr<ID3D12Resource>>> cbResources;
  std::vector<UavTrack> uavTracks;

  if (!ctx.ResetCmd()) {
    overall.status = CompareResult::SKIP;
    overall.detail = "ResetCmd failed";
    return overall;
  }

  auto makeSrv = [&](const BindingInfo& bi, uint32_t arrIdx, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    const uint64_t seed = 0x51A00000ULL ^ (uint64_t(bi.space) << 24) ^ (uint64_t(bi.bindPoint) << 12) ^ (arrIdx * 131ULL);
    DXGI_FORMAT fmt = PickResourceFormat(bi, false);
    if (bi.shape == SrvUavShape::Raw) {
      std::vector<uint8_t> data(4096);
      uint64_t s = seed;
      for (size_t i = 0; i < 1024; ++i) {
        uint32_t v = (i % 3 == 0) ? uint32_t(SplitMix64(s) % 32u) : [&]{ float f = MakeSafeFloat(s, 0); uint32_t u; std::memcpy(&u, &f, 4); return u; }();
        std::memcpy(data.data() + i * 4, &v, 4);
      }
      auto buf = ctx.CreateUploadFilled(data.data(), data.size());
      keepAlive.push_back(buf);
      D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
      sd.Format = DXGI_FORMAT_R32_TYPELESS;
      sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      sd.Buffer.NumElements = 1024;
      sd.Buffer.Flags = D3D12_BUFFER_SRV_FLAG_RAW;
      ctx.device->CreateShaderResourceView(buf.Get(), &sd, dst);
      return;
    }
    if (bi.shape == SrvUavShape::Structured) {
      const uint32_t stride = std::max(4u, bi.structStride);
      const uint32_t elems = 64;
      std::vector<uint8_t> data(stride * elems);
      uint64_t s = seed;
      for (size_t off = 0; off + 4 <= data.size(); off += 4) {
        uint32_t u = (off % 8 == 0) ? uint32_t(SplitMix64(s) % 16u) : [&]{ float f = MakeSafeFloat(s, 0); uint32_t w; std::memcpy(&w, &f, 4); return w; }();
        std::memcpy(data.data() + off, &u, 4);
      }
      auto buf = ctx.CreateUploadFilled(data.data(), data.size());
      keepAlive.push_back(buf);
      D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
      sd.Format = DXGI_FORMAT_UNKNOWN;
      sd.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      sd.Buffer.NumElements = elems;
      sd.Buffer.StructureByteStride = stride;
      ctx.device->CreateShaderResourceView(buf.Get(), &sd, dst);
      return;
    }
    if (bi.shape == SrvUavShape::Buffer) {
      std::vector<uint8_t> data;
      if (bi.bufferAsUintHint && fmt == DXGI_FORMAT_R32G32B32A32_FLOAT) {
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
      keepAlive.push_back(buf);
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
    bool isMs = false;
    D3D12_SHADER_RESOURCE_VIEW_DESC sd = {};
    sd.Format = fmt;
    sd.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;

    switch (bi.shape) {
      case SrvUavShape::Tex1D:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D; w = 16; h = 1; d = 1; td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1D; sd.Texture1D.MipLevels = 2; break;
      case SrvUavShape::Tex1DArray:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D; w = 16; h = 1; d = 4; td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE1DARRAY; sd.Texture1DArray.MipLevels = 2; sd.Texture1DArray.ArraySize = 4; break;
      case SrvUavShape::Tex2DArray:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; w = 16; h = 16; d = 4; td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY; sd.Texture2DArray.MipLevels = 2; sd.Texture2DArray.ArraySize = 4; break;
      case SrvUavShape::Tex2DMS:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; w = 16; h = 16; d = 1; td.SampleDesc.Count = 4;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET; isMs = true;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMS; break;
      case SrvUavShape::Tex2DMSArray:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; w = 16; h = 16; d = 4; td.SampleDesc.Count = 4;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET; isMs = true;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY; sd.Texture2DMSArray.ArraySize = 4; break;
      case SrvUavShape::Tex3D:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D; w = 8; h = 8; d = 8; td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D; sd.Texture3D.MipLevels = 2; break;
      case SrvUavShape::TexCube:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; w = 8; h = 8; d = 6; td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE; sd.TextureCube.MipLevels = 2; break;
      case SrvUavShape::TexCubeArray:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; w = 8; h = 8; d = 12; td.MipLevels = 1;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBEARRAY; sd.TextureCubeArray.MipLevels = 1; sd.TextureCubeArray.NumCubes = 2; break;
      default:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; w = 16; h = 16; d = 1; td.MipLevels = 2;
        sd.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; sd.Texture2D.MipLevels = 2; break;
    }
    td.Width = w; td.Height = h; td.DepthOrArraySize = static_cast<UINT16>(d);

    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    ComPtr<ID3D12Resource> tex;
    D3D12_RESOURCE_STATES initState = isMs ? D3D12_RESOURCE_STATE_COMMON : D3D12_RESOURCE_STATE_COPY_DEST;
    if (FAILED(ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, initState, nullptr, IID_PPV_ARGS(&tex))))
      return;
    keepAlive.push_back(tex);

    if (isMs) {
      ctx.InitMsTexture(tex.Get(), fmt, d, static_cast<uint32_t>(seed), keepAlive);
    } else {
      const UINT subCount = static_cast<UINT>(td.MipLevels) * (td.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? 1u : d);
      std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fps(subCount);
      std::vector<UINT> rows(subCount);
      std::vector<UINT64> rsz(subCount);
      UINT64 total = 0;
      ctx.device->GetCopyableFootprints(&td, 0, subCount, 0, fps.data(), rows.data(), rsz.data(), &total);
      std::vector<uint8_t> staging(static_cast<size_t>(total), 0);
      for (UINT sIdx = 0; sIdx < subCount; ++sIdx) {
        const auto& f = fps[sIdx];
        const uint32_t bpp = FormatBytesPerPixel(fmt);
        std::vector<uint8_t> texels;
        FillTexelData(texels, fmt, f.Footprint.Width * f.Footprint.Height * f.Footprint.Depth, seed + sIdx * 97ULL);
        for (uint32_t z = 0; z < f.Footprint.Depth; ++z) {
          for (uint32_t y = 0; y < f.Footprint.Height; ++y) {
            std::memcpy(staging.data() + f.Offset + (uint64_t(z) * f.Footprint.Height + y) * f.Footprint.RowPitch,
                        texels.data() + (uint64_t(z) * f.Footprint.Height + y) * f.Footprint.Width * bpp,
                        static_cast<size_t>(f.Footprint.Width) * bpp);
          }
        }
      }
      auto up = ctx.CreateUploadFilled(staging.data(), staging.size());
      keepAlive.push_back(up);
      for (UINT sIdx = 0; sIdx < subCount; ++sIdx) {
        D3D12_TEXTURE_COPY_LOCATION srcLoc = {}; srcLoc.pResource = up.Get(); srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; srcLoc.PlacedFootprint = fps[sIdx];
        D3D12_TEXTURE_COPY_LOCATION dstLoc = {}; dstLoc.pResource = tex.Get(); dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dstLoc.SubresourceIndex = sIdx;
        ctx.cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
      }
      ctx.Barrier(tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
    }
    ctx.device->CreateShaderResourceView(tex.Get(), &sd, dst);
  };

  auto makeUav = [&](const BindingInfo& bi, uint32_t arrIdx, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    const uint64_t seed = 0x77B00000ULL ^ (uint64_t(bi.space) << 24) ^ (uint64_t(bi.bindPoint) << 12) ^ (arrIdx * 179ULL);
    UavTrack tr;
    tr.info = bi;
    tr.fmt = PickResourceFormat(bi, true);

    if (bi.shape == SrvUavShape::Raw || bi.shape == SrvUavShape::Structured || bi.shape == SrvUavShape::Buffer) {
      tr.isBuffer = true;
      uint64_t dataBytes = 4096;
      uint32_t elems = 1024;
      uint32_t stride = 0;
      if (bi.shape == SrvUavShape::Structured) {
        stride = std::max(4u, bi.structStride);
        elems = 64;
        dataBytes = uint64_t(stride) * elems;
      } else if (bi.shape == SrvUavShape::Buffer) {
        elems = 64;
        dataBytes = uint64_t(FormatBytesPerPixel(tr.fmt)) * elems;
      }
      tr.counterOffset = bi.isCounterUav ? AlignUp(dataBytes, 4096) : 0;
      tr.bufSize = bi.isCounterUav ? (tr.counterOffset + 4096) : AlignUp(dataBytes, 256);

      std::vector<uint8_t> init(static_cast<size_t>(tr.bufSize), 0);
      if (bi.shape == SrvUavShape::Buffer) {
        std::vector<uint8_t> td;
        FillTexelData(td, tr.fmt, elems, seed);
        std::memcpy(init.data(), td.data(), td.size());
      } else {
        uint64_t s = seed;
        for (size_t off = 0; off + 4 <= dataBytes; off += 4) {
          uint32_t v = uint32_t(SplitMix64(s) % 16u);
          std::memcpy(init.data() + off, &v, 4);
        }
      }
      if (bi.isCounterUav) {
        const uint32_t initCnt = 16;
        std::memcpy(init.data() + tr.counterOffset, &initCnt, 4);
      }
      auto up = ctx.CreateUploadFilled(init.data(), init.size());
      keepAlive.push_back(up);
      tr.snapshot = ctx.CreateBuffer(tr.bufSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      tr.work = ctx.CreateBuffer(tr.bufSize, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      tr.readbackOrig = ctx.CreateBuffer(tr.bufSize, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      tr.readbackNew = ctx.CreateBuffer(tr.bufSize, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      ctx.cmd->CopyBufferRegion(tr.snapshot.Get(), 0, up.Get(), 0, tr.bufSize);
      ctx.Barrier(tr.snapshot.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);

      D3D12_UNORDERED_ACCESS_VIEW_DESC ud = {};
      ud.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      ud.Format = tr.fmt;
      ud.Buffer.NumElements = elems;
      if (bi.shape == SrvUavShape::Raw) {
        ud.Buffer.Flags = D3D12_BUFFER_UAV_FLAG_RAW;
      } else if (bi.shape == SrvUavShape::Structured) {
        ud.Buffer.StructureByteStride = stride;
        ud.Buffer.CounterOffsetInBytes = tr.counterOffset;
      }
      ctx.device->CreateUnorderedAccessView(tr.work.Get(), bi.isCounterUav ? tr.work.Get() : nullptr, &ud, dst);
      uavTracks.push_back(std::move(tr));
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
      case SrvUavShape::Tex1D:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D; tr.width = 16; tr.height = 1; tr.depthOrArray = 1;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1D; break;
      case SrvUavShape::Tex1DArray:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D; tr.width = 16; tr.height = 1; tr.depthOrArray = 4;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE1DARRAY; ud.Texture1DArray.ArraySize = 4; break;
      case SrvUavShape::Tex2DArray:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; tr.width = 16; tr.height = 16; tr.depthOrArray = 4;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2DARRAY; ud.Texture2DArray.ArraySize = 4; break;
      case SrvUavShape::Tex3D:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D; tr.width = 8; tr.height = 8; tr.depthOrArray = 8;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE3D; ud.Texture3D.WSize = 8; break;
      default:
        td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; tr.width = 16; tr.height = 16; tr.depthOrArray = 1;
        ud.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D; break;
    }
    td.Width = tr.width; td.Height = tr.height; td.DepthOrArraySize = static_cast<UINT16>(tr.depthOrArray);
    D3D12_RESOURCE_DESC snapDesc = td;
    snapDesc.Flags = D3D12_RESOURCE_FLAG_NONE;
    D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
    ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &snapDesc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&tr.snapshot));
    ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr, IID_PPV_ARGS(&tr.work));

    tr.numSubresources = (bi.shape == SrvUavShape::Tex3D) ? 1u : tr.depthOrArray;
    tr.fps.resize(tr.numSubresources);
    std::vector<UINT> numRowsVec(tr.numSubresources);
    std::vector<UINT64> rowSizeVec(tr.numSubresources);
    ctx.device->GetCopyableFootprints(&td, 0, tr.numSubresources, 0, tr.fps.data(), numRowsVec.data(), rowSizeVec.data(), &tr.totalCopyBytes);
    const uint32_t bpp = FormatBytesPerPixel(tr.fmt);
    std::vector<uint8_t> staging(static_cast<size_t>(tr.totalCopyBytes), 0);
    for (uint32_t s = 0; s < tr.numSubresources; ++s) {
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
    keepAlive.push_back(up);
    for (uint32_t s = 0; s < tr.numSubresources; ++s) {
      D3D12_TEXTURE_COPY_LOCATION srcLoc = {}; srcLoc.pResource = up.Get(); srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; srcLoc.PlacedFootprint = tr.fps[s];
      D3D12_TEXTURE_COPY_LOCATION dstLoc = {}; dstLoc.pResource = tr.snapshot.Get(); dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; dstLoc.SubresourceIndex = s;
      ctx.cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
    }
    ctx.Barrier(tr.snapshot.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);

    tr.readbackOrig = ctx.CreateBuffer(tr.totalCopyBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    tr.readbackNew = ctx.CreateBuffer(tr.totalCopyBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    ctx.device->CreateUnorderedAccessView(tr.work.Get(), nullptr, &ud, dst);
    uavTracks.push_back(std::move(tr));
  };

  auto makeCbv = [&](const BindingInfo& bi, uint32_t arrIdx, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    (void)arrIdx;
    auto buf = ctx.CreateBuffer(bi.cbByteSize, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    D3D12_CONSTANT_BUFFER_VIEW_DESC cd = {};
    cd.BufferLocation = buf->GetGPUVirtualAddress();
    cd.SizeInBytes = bi.cbByteSize;
    ctx.device->CreateConstantBufferView(&cd, dst);
    cbResources.push_back({bi, buf});
  };

  auto makeSampler = [&](const BindingInfo& bi, D3D12_CPU_DESCRIPTOR_HANDLE dst) {
    D3D12_SAMPLER_DESC sd = {};
    sd.Filter = bi.isComparisonSampler ? D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_LINEAR;
    sd.AddressU = sd.AddressV = sd.AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    sd.ComparisonFunc = bi.isComparisonSampler ? D3D12_COMPARISON_FUNC_LESS_EQUAL : D3D12_COMPARISON_FUNC_NEVER;
    sd.MaxLOD = D3D12_FLOAT32_MAX;
    ctx.device->CreateSampler(&sd, dst);
  };

  if (csuHeap) {
    auto start = csuHeap->GetCPUDescriptorHandleForHeapStart();
    uint32_t cur = 0;
    for (const auto& b : boundedCsu) {
      for (uint32_t i = 0; i < b.bindCount; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = {start.ptr + SIZE_T(cur++) * ctx.cbvSrvUavInc};
        if (b.kind == BindingKind::CBV) makeCbv(b, i, h);
        else if (b.kind == BindingKind::UAV) makeUav(b, i, h);
        else makeSrv(b, i, h);
      }
    }
    for (const auto& b : unboundedCsu) {
      for (uint32_t i = 0; i < 16u; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = {start.ptr + SIZE_T(cur++) * ctx.cbvSrvUavInc};
        if (b.kind == BindingKind::CBV) makeCbv(b, i, h);
        else if (b.kind == BindingKind::UAV) makeUav(b, i, h);
        else makeSrv(b, i, h);
      }
    }
  }
  if (sampHeap) {
    auto start = sampHeap->GetCPUDescriptorHandleForHeapStart();
    uint32_t cur = 0;
    for (const auto& b : boundedSamp) {
      for (uint32_t i = 0; i < b.bindCount; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = {start.ptr + SIZE_T(cur++) * ctx.samplerInc};
        makeSampler(b, h);
      }
    }
    for (const auto& b : unboundedSamp) {
      for (uint32_t i = 0; i < 16u; ++i) {
        D3D12_CPU_DESCRIPTOR_HANDLE h = {start.ptr + SIZE_T(cur++) * ctx.samplerInc};
        makeSampler(b, h);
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
  std::vector<ComPtr<ID3D12Resource>> rtvTexs, rtvRbOrig, rtvRbNew;
  ComPtr<ID3D12DescriptorHeap> rtvHeap, dsvHeap;
  ComPtr<ID3D12Resource> dsvTex, dsvRbOrig, dsvRbNew;
  std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> rtvFps;
  std::vector<UINT64> rtvCopyBytes;
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT dsvFp = {};
  UINT64 dsvCopyBytes = 0;
  constexpr uint32_t RT_W = 16, RT_H = 16;

  if (meta.stage == ShaderStage::PS) {
    if (!rtvFormats.empty()) {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
      hd.NumDescriptors = static_cast<UINT>(rtvFormats.size());
      ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvHeap));
      auto h = rtvHeap->GetCPUDescriptorHandleForHeapStart();
      for (size_t i = 0; i < rtvFormats.size(); ++i) {
        D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC rd = {};
        rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        rd.Width = RT_W; rd.Height = RT_H; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
        rd.Format = rtvFormats[i]; rd.SampleDesc.Count = 1;
        rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        ComPtr<ID3D12Resource> rt;
        ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_RENDER_TARGET, nullptr, IID_PPV_ARGS(&rt));
        ctx.device->CreateRenderTargetView(rt.Get(), nullptr, h);
        h.ptr += ctx.rtvInc;
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp = {}; UINT nr = 0; UINT64 rsSz = 0, tot = 0;
        ctx.device->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &nr, &rsSz, &tot);
        rtvTexs.push_back(rt);
        rtvFps.push_back(fp);
        rtvCopyBytes.push_back(tot);
        rtvRbOrig.push_back(ctx.CreateBuffer(tot, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
        rtvRbNew.push_back(ctx.CreateBuffer(tot, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
      }
    }
    if (useDsv) {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {}; hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_DSV; hd.NumDescriptors = 1;
      ctx.device->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&dsvHeap));
      D3D12_HEAP_PROPERTIES hp = {}; hp.Type = D3D12_HEAP_TYPE_DEFAULT;
      D3D12_RESOURCE_DESC rd = {};
      rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
      rd.Width = RT_W; rd.Height = RT_H; rd.DepthOrArraySize = 1; rd.MipLevels = 1;
      rd.Format = DXGI_FORMAT_D32_FLOAT_S8X24_UINT; rd.SampleDesc.Count = 1;
      rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
      ctx.device->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_DEPTH_WRITE, nullptr, IID_PPV_ARGS(&dsvTex));
      ctx.device->CreateDepthStencilView(dsvTex.Get(), nullptr, dsvHeap->GetCPUDescriptorHandleForHeapStart());
      // Read back plane 0 (depth) only cleanly or copy depth+stencil via separate planes.
      D3D12_RESOURCE_DESC depthPlaneDesc = rd;
      depthPlaneDesc.Format = DXGI_FORMAT_R32_FLOAT;
      UINT nr = 0; UINT64 rsSz = 0;
      ctx.device->GetCopyableFootprints(&rd, 0, 1, 0, &dsvFp, &nr, &rsSz, &dsvCopyBytes);
      dsvRbOrig = ctx.CreateBuffer(dsvCopyBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
      dsvRbNew = ctx.CreateBuffer(dsvCopyBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    }
  }

  // VS vertex buffer
  ComPtr<ID3D12Resource> vb;
  D3D12_VERTEX_BUFFER_VIEW vbv = {};
  if (meta.stage == ShaderStage::VS && !inputElems.empty()) {
    const uint32_t stride = static_cast<uint32_t>(inputElems.size() * 16);
    const uint32_t numVerts = 64;
    std::vector<uint8_t> vdata(static_cast<size_t>(stride) * numVerts);
    uint64_t s = 0xBEEF1234ULL;
    for (uint32_t v = 0; v < numVerts; ++v) {
      for (size_t e = 0; e < inputElems.size(); ++e) {
        uint8_t* p = vdata.data() + v * stride + e * 16;
        if (inputElems[e].Format == DXGI_FORMAT_R32G32B32A32_UINT) {
          uint32_t vals[4] = {uint32_t(SplitMix64(s) % 16u), uint32_t(SplitMix64(s) % 16u), uint32_t(SplitMix64(s) % 16u), uint32_t(SplitMix64(s) % 16u)};
          std::memcpy(p, vals, 16);
        } else if (inputElems[e].Format == DXGI_FORMAT_R32G32B32A32_SINT) {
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
  constexpr uint64_t SO_CAP = 65536;
  constexpr uint64_t SO_FILLED_BYTES = 256;
  std::vector<ComPtr<ID3D12Resource>> soBufs, soRbOrig, soRbNew;
  std::vector<ComPtr<ID3D12Resource>> soFilledBufs, soFilledRbOrig, soFilledRbNew;
  ComPtr<ID3D12Resource> zeroFill;
  if (meta.stage == ShaderStage::VS || meta.stage == ShaderStage::GS ||
      meta.stage == ShaderStage::DS || meta.stage == ShaderStage::HS) {
    std::vector<uint8_t> zeros(SO_CAP, 0);
    zeroFill = ctx.CreateUploadFilled(zeros.data(), zeros.size());
    for (int i = 0; i < 4; ++i) {
      if (soStrides[i] == 0) {
        soBufs.push_back(nullptr);
        soRbOrig.push_back(nullptr);
        soRbNew.push_back(nullptr);
        soFilledBufs.push_back(nullptr);
        soFilledRbOrig.push_back(nullptr);
        soFilledRbNew.push_back(nullptr);
        continue;
      }
      soBufs.push_back(ctx.CreateBuffer(SO_CAP, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON));
      soRbOrig.push_back(ctx.CreateBuffer(SO_CAP, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
      soRbNew.push_back(ctx.CreateBuffer(SO_CAP, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
      soFilledBufs.push_back(ctx.CreateBuffer(SO_FILLED_BYTES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COMMON));
      soFilledRbOrig.push_back(ctx.CreateBuffer(SO_FILLED_BYTES, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
      soFilledRbNew.push_back(ctx.CreateBuffer(SO_FILLED_BYTES, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
    }
  }

  // Run trials
  for (int trial = 0; trial < trials; ++trial) {
    // Fill CBs for this trial
    for (auto& kv : cbResources) {
      const auto& bi = kv.first;
      std::vector<uint8_t> data(bi.cbByteSize, 0);
      uint64_t s = 0xC0B00000ULL ^ (uint64_t(bi.space) << 24) ^ (uint64_t(bi.bindPoint) << 12) ^ (uint64_t(trial) * 997ULL);
      for (size_t off = 0; off + 4 <= data.size(); off += 4) {
        float f = MakeSafeFloat(s, trial);
        std::memcpy(data.data() + off, &f, 4);
      }
      for (const auto& lane : bi.intCbLanes) {
        const size_t off = (static_cast<size_t>(lane.first) * 4 + lane.second) * 4;
        if (off + 4 <= data.size()) {
          uint32_t v = static_cast<uint32_t>((trial == 0 ? 2 : 3) + (SplitMix64(s) % 3u));
          std::memcpy(data.data() + off, &v, 4);
        }
      }
      for (const auto& st : bi.cbScalarTypes) {
        if (st.second == D3D_SVT_DOUBLE) {
          if (st.first + 8 <= data.size()) {
            static const double kDbls[] = {1.375, -2.625, 0.1875, 3.25, -0.75, 2.5};
            double dv = kDbls[(SplitMix64(s) + trial) % 6];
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

    auto recordRun = [&](bool isOrig) {
      // Reset UAVs from snapshot
      for (auto& tr : uavTracks) {
        ctx.Barrier(tr.work.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST);
        if (tr.isBuffer) {
          ctx.cmd->CopyBufferRegion(tr.work.Get(), 0, tr.snapshot.Get(), 0, tr.bufSize);
        } else {
          ctx.cmd->CopyResource(tr.work.Get(), tr.snapshot.Get());
        }
        ctx.Barrier(tr.work.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }

      ID3D12DescriptorHeap* heaps[2] = {};
      UINT nHeaps = 0;
      if (csuHeap) heaps[nHeaps++] = csuHeap.Get();
      if (sampHeap) heaps[nHeaps++] = sampHeap.Get();
      if (nHeaps > 0) ctx.cmd->SetDescriptorHeaps(nHeaps, heaps);

      if (meta.stage == ShaderStage::CS) {
        ctx.cmd->SetComputeRootSignature(rs.Get());
        ctx.cmd->SetPipelineState(isOrig ? psoOrig.Get() : psoNew.Get());
        if (rpBoundedCsu >= 0) ctx.cmd->SetComputeRootDescriptorTable(rpBoundedCsu, csuHeap->GetGPUDescriptorHandleForHeapStart());
        if (rpBoundedSamp >= 0) ctx.cmd->SetComputeRootDescriptorTable(rpBoundedSamp, sampHeap->GetGPUDescriptorHandleForHeapStart());
        for (const auto& u : rpUnboundedCsu) {
          D3D12_GPU_DESCRIPTOR_HANDLE gh = {csuHeap->GetGPUDescriptorHandleForHeapStart().ptr + SIZE_T(u.second) * ctx.cbvSrvUavInc};
          ctx.cmd->SetComputeRootDescriptorTable(u.first, gh);
        }
        for (const auto& u : rpUnboundedSamp) {
          D3D12_GPU_DESCRIPTOR_HANDLE gh = {sampHeap->GetGPUDescriptorHandleForHeapStart().ptr + SIZE_T(u.second) * ctx.samplerInc};
          ctx.cmd->SetComputeRootDescriptorTable(u.first, gh);
        }
        const bool singleGroupOnly = (meta.tgX == 1 && meta.tgY == 1 && meta.tgZ == 1 && !meta.usesThreadOrGroupId);
        const uint32_t dx = (meta.tgX >= 32 || singleGroupOnly) ? 1u : 2u;
        const uint32_t dy = (meta.tgY >= 32 || meta.tgY == 1) ? 1u : 2u;
        ctx.cmd->Dispatch(dx, dy, 1);
      } else {
        ctx.cmd->SetGraphicsRootSignature(rs.Get());
        ctx.cmd->SetPipelineState(isOrig ? psoOrig.Get() : psoNew.Get());
        if (rpBoundedCsu >= 0) ctx.cmd->SetGraphicsRootDescriptorTable(rpBoundedCsu, csuHeap->GetGPUDescriptorHandleForHeapStart());
        if (rpBoundedSamp >= 0) ctx.cmd->SetGraphicsRootDescriptorTable(rpBoundedSamp, sampHeap->GetGPUDescriptorHandleForHeapStart());
        for (const auto& u : rpUnboundedCsu) {
          D3D12_GPU_DESCRIPTOR_HANDLE gh = {csuHeap->GetGPUDescriptorHandleForHeapStart().ptr + SIZE_T(u.second) * ctx.cbvSrvUavInc};
          ctx.cmd->SetGraphicsRootDescriptorTable(u.first, gh);
        }
        for (const auto& u : rpUnboundedSamp) {
          D3D12_GPU_DESCRIPTOR_HANDLE gh = {sampHeap->GetGPUDescriptorHandleForHeapStart().ptr + SIZE_T(u.second) * ctx.samplerInc};
          ctx.cmd->SetGraphicsRootDescriptorTable(u.first, gh);
        }

        if (meta.stage == ShaderStage::PS) {
          D3D12_VIEWPORT vp = {0, 0, float(RT_W), float(RT_H), 0, 1};
          D3D12_RECT sc = {0, 0, static_cast<LONG>(RT_W), static_cast<LONG>(RT_H)};
          ctx.cmd->RSSetViewports(1, &vp);
          ctx.cmd->RSSetScissorRects(1, &sc);
          ctx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
          D3D12_CPU_DESCRIPTOR_HANDLE rtvStart = rtvHeap ? rtvHeap->GetCPUDescriptorHandleForHeapStart() : D3D12_CPU_DESCRIPTOR_HANDLE{0};
          D3D12_CPU_DESCRIPTOR_HANDLE dsvStart = dsvHeap ? dsvHeap->GetCPUDescriptorHandleForHeapStart() : D3D12_CPU_DESCRIPTOR_HANDLE{0};
          ctx.cmd->OMSetRenderTargets(static_cast<UINT>(rtvFormats.size()), rtvHeap ? &rtvStart : nullptr, TRUE, useDsv ? &dsvStart : nullptr);
          for (size_t i = 0; i < rtvFormats.size(); ++i) {
            D3D12_CPU_DESCRIPTOR_HANDLE rh = {rtvStart.ptr + i * ctx.rtvInc};
            if (rtvFormats[i] == DXGI_FORMAT_R32G32B32A32_FLOAT) {
              const float clr[4] = {-7.25f, 3.5f, -1.75f, 9.125f};
              ctx.cmd->ClearRenderTargetView(rh, clr, 0, nullptr);
            } else {
              // Note: ClearRenderTargetView takes float bits for UINT/SINT in D3D12? Better leave cleared via sentinel float.
              const float clr[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              ctx.cmd->ClearRenderTargetView(rh, clr, 0, nullptr);
            }
          }
          if (useDsv) ctx.cmd->ClearDepthStencilView(dsvStart, D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, 0.375f, 0x5Au, 0, nullptr);
          ctx.cmd->DrawInstanced(6, 1, 0, 0);
        } else {
          // VS or GS with Stream Output
          D3D12_STREAM_OUTPUT_BUFFER_VIEW sobv[4] = {};
          for (int i = 0; i < 4; ++i) {
            if (!soBufs[i]) continue;
            ctx.Barrier(soBufs[i].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.Barrier(soFilledBufs[i].Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
            ctx.cmd->CopyBufferRegion(soBufs[i].Get(), 0, zeroFill.Get(), 0, SO_CAP);
            ctx.cmd->CopyBufferRegion(soFilledBufs[i].Get(), 0, zeroFill.Get(), 0, SO_FILLED_BYTES);
            ctx.Barrier(soBufs[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_STREAM_OUT);
            ctx.Barrier(soFilledBufs[i].Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_STREAM_OUT);
            sobv[i].BufferLocation = soBufs[i]->GetGPUVirtualAddress();
            sobv[i].SizeInBytes = SO_CAP;
            sobv[i].BufferFilledSizeLocation = soFilledBufs[i]->GetGPUVirtualAddress();
          }
          ctx.cmd->SOSetTargets(0, 4, sobv);
          if (meta.stage == ShaderStage::VS) {
            ctx.cmd->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            if (vb) ctx.cmd->IASetVertexBuffers(0, 1, &vbv);
            ctx.cmd->DrawInstanced(64, 2, 0, 0);
          } else if (meta.stage == ShaderStage::DS || meta.stage == ShaderStage::HS) {
            const uint32_t cp = std::max(1u, meta.inControlPoints);
            ctx.cmd->IASetPrimitiveTopology(
                static_cast<D3D_PRIMITIVE_TOPOLOGY>(D3D_PRIMITIVE_TOPOLOGY_1_CONTROL_POINT_PATCHLIST + cp - 1));
            ctx.cmd->DrawInstanced(cp * 2, 1, 0, 0);
          } else {
            ctx.cmd->IASetPrimitiveTopology(meta.gsTopo);
            ctx.cmd->DrawInstanced(6, 1, 0, 0);
          }
          D3D12_STREAM_OUTPUT_BUFFER_VIEW nullSobv[4] = {};
          ctx.cmd->SOSetTargets(0, 4, nullSobv);
          for (int i = 0; i < 4; ++i) {
            if (!soBufs[i]) continue;
            ctx.Barrier(soBufs[i].Get(), D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_SOURCE);
            ctx.Barrier(soFilledBufs[i].Get(), D3D12_RESOURCE_STATE_STREAM_OUT, D3D12_RESOURCE_STATE_COPY_SOURCE);
            ctx.cmd->CopyBufferRegion((isOrig ? soRbOrig[i] : soRbNew[i]).Get(), 0, soBufs[i].Get(), 0, SO_CAP);
            ctx.cmd->CopyBufferRegion((isOrig ? soFilledRbOrig[i] : soFilledRbNew[i]).Get(), 0, soFilledBufs[i].Get(), 0, SO_FILLED_BYTES);
            ctx.Barrier(soBufs[i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
            ctx.Barrier(soFilledBufs[i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
          }
        }
      }

      // Copy UAVs to readback
      for (auto& tr : uavTracks) {
        ctx.UavBarrier(tr.work.Get());
        ctx.Barrier(tr.work.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        ID3D12Resource* rb = (isOrig ? tr.readbackOrig : tr.readbackNew).Get();
        if (tr.isBuffer) {
          ctx.cmd->CopyBufferRegion(rb, 0, tr.work.Get(), 0, tr.bufSize);
        } else {
          for (uint32_t s = 0; s < tr.numSubresources; ++s) {
            D3D12_TEXTURE_COPY_LOCATION srcLoc = {}; srcLoc.pResource = tr.work.Get(); srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; srcLoc.SubresourceIndex = s;
            D3D12_TEXTURE_COPY_LOCATION dstLoc = {}; dstLoc.pResource = rb; dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; dstLoc.PlacedFootprint = tr.fps[s];
            ctx.cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
          }
        }
        ctx.Barrier(tr.work.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      }

      // Copy RTVs / DSV to readback
      if (meta.stage == ShaderStage::PS) {
        for (size_t i = 0; i < rtvTexs.size(); ++i) {
          ctx.Barrier(rtvTexs[i].Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);
          D3D12_TEXTURE_COPY_LOCATION srcLoc = {}; srcLoc.pResource = rtvTexs[i].Get(); srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; srcLoc.SubresourceIndex = 0;
          D3D12_TEXTURE_COPY_LOCATION dstLoc = {}; dstLoc.pResource = (isOrig ? rtvRbOrig[i] : rtvRbNew[i]).Get(); dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; dstLoc.PlacedFootprint = rtvFps[i];
          ctx.cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
          ctx.Barrier(rtvTexs[i].Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        }
        if (useDsv) {
          ctx.Barrier(dsvTex.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_COPY_SOURCE);
          D3D12_TEXTURE_COPY_LOCATION srcLoc = {}; srcLoc.pResource = dsvTex.Get(); srcLoc.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX; srcLoc.SubresourceIndex = 0;
          D3D12_TEXTURE_COPY_LOCATION dstLoc = {}; dstLoc.pResource = (isOrig ? dsvRbOrig : dsvRbNew).Get(); dstLoc.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; dstLoc.PlacedFootprint = dsvFp;
          ctx.cmd->CopyTextureRegion(&dstLoc, 0, 0, 0, &srcLoc, nullptr);
          ctx.Barrier(dsvTex.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        }
      }
    };

    if (!ctx.ResetCmd()) { overall.status = CompareResult::SKIP; overall.detail = "ResetCmd trial orig failed"; return overall; }
    recordRun(true);
    if (!ctx.ExecuteAndWait()) { overall.status = CompareResult::SKIP; overall.detail = "ExecuteAndWait trial orig failed"; return overall; }
    if (!ctx.ResetCmd()) { overall.status = CompareResult::SKIP; overall.detail = "ResetCmd trial new failed"; return overall; }
    recordRun(false);
    if (!ctx.ExecuteAndWait()) { overall.status = CompareResult::SKIP; overall.detail = "ExecuteAndWait trial new failed"; return overall; }

    const uint32_t effMaxUlp = meta.refactoringAllowed ? std::max(maxUlp, refactorUlp) : maxUlp;
    // Compare UAVs
    for (auto& tr : uavTracks) {
      CompareResult part;
      void* pa = nullptr; void* pb = nullptr;
      const uint64_t bytes = tr.isBuffer ? tr.bufSize : tr.totalCopyBytes;
      D3D12_RANGE rr = {0, static_cast<SIZE_T>(bytes)};
      tr.readbackOrig->Map(0, &rr, &pa);
      tr.readbackNew->Map(0, &rr, &pb);
      std::string lbl = "u" + std::to_string(tr.info.bindPoint) + "(t" + std::to_string(trial) + ")";
      if (tr.isBuffer) {
        const bool isFloat = ((tr.info.shape == SrvUavShape::Buffer) && IsResourceFormatFloat(tr.fmt)) ||
                             ((tr.info.shape == SrvUavShape::Structured) && tr.info.structIsFloat);
        const size_t dataDwords = tr.info.isCounterUav ? static_cast<size_t>(tr.counterOffset / 4) : static_cast<size_t>(bytes / 4);
        CompareDwords(static_cast<const uint32_t*>(pa), static_cast<const uint32_t*>(pb),
                      dataDwords, isFloat, effMaxUlp, meta.hasMin16Float, lbl, part);
        if (tr.info.isCounterUav) {
          uint32_t ca = 0, cb = 0;
          std::memcpy(&ca, static_cast<const uint8_t*>(pa) + tr.counterOffset, 4);
          std::memcpy(&cb, static_cast<const uint8_t*>(pb) + tr.counterOffset, 4);
          CompareDwords(&ca, &cb, 1, false, 0, false, lbl + ".counter", part);
        }
      } else {
        for (uint32_t s = 0; s < tr.numSubresources; ++s) {
          const auto& f = tr.fps[s];
          CompareTextureBytes(static_cast<const uint8_t*>(pa) + f.Offset, static_cast<const uint8_t*>(pb) + f.Offset,
                              f.Footprint.Width, f.Footprint.Height, f.Footprint.Depth, f.Footprint.RowPitch,
                              tr.fmt, effMaxUlp, meta.hasMin16Float, lbl + ".s" + std::to_string(s), part);
        }
      }
      D3D12_RANGE wr = {0, 0};
      tr.readbackOrig->Unmap(0, &wr);
      tr.readbackNew->Unmap(0, &wr);
      MergeCompare(overall, part);
    }

    // Compare RTVs / DSV
    if (meta.stage == ShaderStage::PS) {
      for (size_t i = 0; i < rtvTexs.size(); ++i) {
        CompareResult part;
        void* pa = nullptr; void* pb = nullptr;
        D3D12_RANGE rr = {0, static_cast<SIZE_T>(rtvCopyBytes[i])};
        rtvRbOrig[i]->Map(0, &rr, &pa);
        rtvRbNew[i]->Map(0, &rr, &pb);
        CompareTextureBytes(static_cast<const uint8_t*>(pa), static_cast<const uint8_t*>(pb),
                            RT_W, RT_H, 1, rtvFps[i].Footprint.RowPitch, rtvFormats[i],
                            effMaxUlp, meta.hasMin16Float, "rt" + std::to_string(i) + "(t" + std::to_string(trial) + ")", part);
        D3D12_RANGE wr = {0, 0};
        rtvRbOrig[i]->Unmap(0, &wr);
        rtvRbNew[i]->Unmap(0, &wr);
        MergeCompare(overall, part);
      }
      if (useDsv) {
        CompareResult part;
        void* pa = nullptr; void* pb = nullptr;
        D3D12_RANGE rr = {0, static_cast<SIZE_T>(dsvCopyBytes)};
        dsvRbOrig->Map(0, &rr, &pa);
        dsvRbNew->Map(0, &rr, &pb);
        CompareTextureBytes(static_cast<const uint8_t*>(pa), static_cast<const uint8_t*>(pb),
                            RT_W, RT_H, 1, dsvFp.Footprint.RowPitch, DXGI_FORMAT_R32_FLOAT,
                            effMaxUlp, meta.hasMin16Float, "depth(t" + std::to_string(trial) + ")", part);
        D3D12_RANGE wr = {0, 0};
        dsvRbOrig->Unmap(0, &wr);
        dsvRbNew->Unmap(0, &wr);
        MergeCompare(overall, part);
      }
    }

    // Compare SO buffers
    if (meta.stage == ShaderStage::VS || meta.stage == ShaderStage::GS ||
        meta.stage == ShaderStage::DS || meta.stage == ShaderStage::HS) {
      for (int i = 0; i < 4; ++i) {
        if (!soBufs[i]) continue;
        CompareResult part;
        void* pfa = nullptr; void* pfb = nullptr;
        D3D12_RANGE rrf = {0, 4};
        soFilledRbOrig[i]->Map(0, &rrf, &pfa);
        soFilledRbNew[i]->Map(0, &rrf, &pfb);
        uint32_t fa = 0, fb = 0;
        std::memcpy(&fa, pfa, 4);
        std::memcpy(&fb, pfb, 4);
        D3D12_RANGE wr = {0, 0};
        soFilledRbOrig[i]->Unmap(0, &wr);
        soFilledRbNew[i]->Unmap(0, &wr);
        void* pa = nullptr; void* pb = nullptr;
        D3D12_RANGE rr = {0, static_cast<SIZE_T>(SO_CAP)};
        soRbOrig[i]->Map(0, &rr, &pa);
        soRbNew[i]->Map(0, &rr, &pb);
        std::string lbl = "so" + std::to_string(i) + "(t" + std::to_string(trial) + ")";
        if (fa != fb) {
          part.status = CompareResult::FAIL;
          part.mismatches = 1;
          part.detail = lbl + ".filledSize orig=" + std::to_string(fa) + " new=" + std::to_string(fb);
        } else {
          const uint32_t* da = static_cast<const uint32_t*>(pa);
          const uint32_t* db = static_cast<const uint32_t*>(pb);
          const auto& fm = streamFloatMap[static_cast<uint32_t>(i)];
          const size_t strideDwords = soStrides[i] / 4;
          const size_t totalDwords = std::min<size_t>(SO_CAP / 4, fa / 4);
          for (size_t d = 0; d < totalDwords; ++d) {
            bool isF = (!fm.empty() && strideDwords > 0) ? fm[d % strideDwords] : true;
            CompareDwords(&da[d], &db[d], 1, isF, effMaxUlp, meta.hasMin16Float, lbl + "[" + std::to_string(d) + "]", part);
          }
        }
        soRbOrig[i]->Unmap(0, &wr);
        soRbNew[i]->Unmap(0, &wr);
        MergeCompare(overall, part);
      }
    }
  }

  if (verbose && overall.status != CompareResult::FAIL && overall.status != CompareResult::SKIP) {
    const char* tag = overall.status == CompareResult::EXACT ? "EXACT"
                    : overall.status == CompareResult::EXACT_NAN ? "EXACT_NAN"
                    : overall.status == CompareResult::EXACT_MIN16 ? "EXACT_MIN16"
                    : "ULP_OK";
    std::printf("%s  elems=%llu  nan=%llu  max_ulp=%u  max_abs=%.3e  %s  %s\n",
                tag,
                static_cast<unsigned long long>(overall.totalElements),
                static_cast<unsigned long long>(overall.nanInfMatches),
                overall.maxUlp, overall.maxAbs,
                meta.refactoringAllowed ? "[refactor]" : "[strict]",
                origPath.c_str());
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
    case CompareResult::EXACT: return "EXACT";
    case CompareResult::EXACT_NAN: return "EXACT_NAN";
    case CompareResult::EXACT_MIN16: return "EXACT_MIN16";
    case CompareResult::ULP_OK: return "ULP_OK";
    case CompareResult::FAIL: return "FAIL";
    case CompareResult::SKIP: return "SKIP";
  }
  return "UNKNOWN";
}

} // namespace

int main(int argc, char** argv) {
  std::string batchFile, logPath;
  std::vector<std::string> positional;
  int jobs = 4;
  int trials = 2;
  uint32_t maxUlp = 0;
  uint32_t refactorUlp = 0;
  bool verbose = false;
  bool debugLayer = false;
  bool lowPriority = false;
  bool useHardware = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--batch" && i + 1 < argc) batchFile = argv[++i];
    else if (a == "--jobs" && i + 1 < argc) jobs = std::max(1, std::min(4, std::atoi(argv[++i])));
    else if (a == "--trials" && i + 1 < argc) trials = std::max(1, std::atoi(argv[++i]));
    else if (a == "--max-ulp" && i + 1 < argc) maxUlp = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
    else if (a == "--refactor-ulp" && i + 1 < argc) refactorUlp = static_cast<uint32_t>(std::max(0, std::atoi(argv[++i])));
    else if (a == "--log" && i + 1 < argc) logPath = argv[++i];
    else if (a == "--verbose") verbose = true;
    else if (a == "--debug-layer") debugLayer = true;
    else if (a == "--low-priority") lowPriority = true;
    else if (a == "--hardware") useHardware = true;
    else positional.push_back(a);
  }

  if (lowPriority) {
    SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
  }

  if (batchFile.empty()) {
    if (positional.size() != 2) {
      std::fprintf(stderr, "Usage:\n"
                           "  warp_verify <orig.cso> <new.cso> [--trials N] [--max-ulp U] [--refactor-ulp R] [--verbose] [--debug-layer] [--hardware]\n"
                           "  warp_verify --batch <pairs.tsv> [--jobs 1..4] [--trials N] [--max-ulp U] [--refactor-ulp R] [--low-priority] [--hardware] [--log path]\n");
      return 2;
    }
    auto sharedDev = CreateD3D12Device(debugLayer, useHardware, verbose);
    WorkerCtx ctx;
    ctx.useHardware = useHardware;
    if (!sharedDev || !ctx.Init(sharedDev.Get())) {
      std::fprintf(stderr, "Failed to initialize D3D12 %s device\n", useHardware ? "hardware" : "WARP");
      return 1;
    }
    auto r = VerifyPair(ctx, positional[0], positional[1], trials, maxUlp, refactorUlp, verbose);
    if (debugLayer) DumpInfoQueue(ctx.device.Get());
    if (!verbose || r.status == CompareResult::FAIL || r.status == CompareResult::SKIP) {
      std::printf("%s  elems=%llu  mismatches=%llu  nan=%llu  max_ulp=%u  max_abs=%.3e  %s  %s\n",
                  StatusName(r.status),
                  static_cast<unsigned long long>(r.totalElements),
                  static_cast<unsigned long long>(r.mismatches),
                  static_cast<unsigned long long>(r.nanInfMatches),
                  r.maxUlp, r.maxAbs,
                  r.detail.c_str(), positional[0].c_str());
    }
    return (r.status == CompareResult::FAIL || r.status == CompareResult::SKIP) ? 1 : 0;
  }

  std::ifstream in(batchFile);
  if (!in) {
    std::fprintf(stderr, "Failed to open batch file: %s\n", batchFile.c_str());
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

  std::ofstream logFile;
  if (!logPath.empty()) logFile.open(logPath, std::ios::out | std::ios::trunc);

  auto sharedDev = CreateD3D12Device(false, useHardware, verbose);
  if (!sharedDev) {
    std::fprintf(stderr, "Failed to initialize shared D3D12 %s device\n", useHardware ? "hardware" : "WARP");
    return 1;
  }

  std::atomic<size_t> nextIdx{0};
  std::atomic<uint64_t> cExact{0}, cExactNan{0}, cExactMin16{0}, cUlp{0}, cFail{0}, cSkip{0};
  std::mutex logMtx;

  const int numWorkers = std::min<int>(jobs, std::max<int>(1, static_cast<int>(pairs.size())));
  std::vector<std::thread> workers;
  for (int w = 0; w < numWorkers; ++w) {
    workers.emplace_back([&]() {
      WorkerCtx ctx;
      ctx.useHardware = useHardware;
      if (!ctx.Init(sharedDev.Get())) {
        std::lock_guard<std::mutex> lk(logMtx);
        std::fprintf(stderr, "Worker D3D12 WARP init failed\n");
        std::fflush(stderr);
        return;
      }
      while (true) {
        size_t i = nextIdx.fetch_add(1);
        if (i >= pairs.size()) break;
        const auto& p = pairs[i];
        auto r = VerifyPair(ctx, p.first, p.second, trials, maxUlp, refactorUlp, false);
        switch (r.status) {
          case CompareResult::EXACT: cExact++; break;
          case CompareResult::EXACT_NAN: cExactNan++; break;
          case CompareResult::EXACT_MIN16: cExactMin16++; break;
          case CompareResult::ULP_OK: cUlp++; break;
          case CompareResult::FAIL: cFail++; break;
          case CompareResult::SKIP: cSkip++; break;
        }
        if (r.status == CompareResult::FAIL || r.status == CompareResult::SKIP || verbose) {
          std::lock_guard<std::mutex> lk(logMtx);
          char buf[1024];
          std::snprintf(buf, sizeof(buf), "%s\t%s\telems=%llu\tmismatches=%llu\tmax_ulp=%u\tmax_abs=%.3e\t%s\n",
                        StatusName(r.status), p.first.c_str(),
                        static_cast<unsigned long long>(r.totalElements),
                        static_cast<unsigned long long>(r.mismatches),
                        r.maxUlp, r.maxAbs, r.detail.c_str());
          if (logFile.is_open()) { logFile << buf; logFile.flush(); }
          if (r.status == CompareResult::FAIL || verbose) { std::fputs(buf, stdout); std::fflush(stdout); }
        }
      }
    });
  }
  for (auto& t : workers) t.join();

  std::printf("SUMMARY: total=%zu EXACT=%llu EXACT_NAN=%llu EXACT_MIN16=%llu ULP_OK=%llu FAIL=%llu SKIP=%llu\n",
              pairs.size(),
              static_cast<unsigned long long>(cExact.load()),
              static_cast<unsigned long long>(cExactNan.load()),
              static_cast<unsigned long long>(cExactMin16.load()),
              static_cast<unsigned long long>(cUlp.load()),
              static_cast<unsigned long long>(cFail.load()),
              static_cast<unsigned long long>(cSkip.load()));
  std::fflush(stdout);
  if (logFile.is_open()) {
    logFile << "SUMMARY: total=" << pairs.size()
            << " EXACT=" << cExact.load()
            << " EXACT_NAN=" << cExactNan.load()
            << " EXACT_MIN16=" << cExactMin16.load()
            << " ULP_OK=" << cUlp.load()
            << " FAIL=" << cFail.load()
            << " SKIP=" << cSkip.load() << "\n";
  }
  return cFail.load() == 0 ? 0 : 1;
}
