// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#pragma once

#ifndef NOMINMAX
#define NOMINMAX
#endif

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

namespace warp_verify {

using Microsoft::WRL::ComPtr;

// Small helpers
uint64_t AlignUp(uint64_t v, uint64_t a);
uint64_t SplitMix64(uint64_t& x);
float RandFloat(uint64_t& s, float lo, float hi);
float MakeSafeFloat(uint64_t& s, int trial);
std::vector<uint8_t> LoadFile(const std::string& path);
uint16_t FloatToHalf(float value);
int16_t FloatToSnorm16(float v);
uint16_t FloatToUnorm16(float v);
int32_t OrderedFloatBits(float f);
uint32_t FloatUlpDiff(float a, float b);
int MaskComponentCount(uint8_t mask);
DXGI_FORMAT FormatForComponents(D3D_REGISTER_COMPONENT_TYPE ct, int count);
bool IsResourceFormatFloat(DXGI_FORMAT fmt);
uint32_t FormatBytesPerPixel(DXGI_FORMAT fmt);
std::string ToUpper(std::string s);
std::string ToLower(std::string s);
bool StartsWith(const std::string& s, const char* pfx);
std::string Trim(const std::string& s);
int ParseIntAfter(const std::string& s, size_t& pos);
std::string FormatHR(HRESULT hr);

// Shader Info / Binding Metadata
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

void ParseDisassembly(const std::vector<uint8_t>& bc, ShaderMeta& meta);
void ParseReflection(const std::vector<uint8_t>& bc, ShaderMeta& meta, bool capture_sigs);
void MergeBindings(ShaderMeta& dst, const ShaderMeta& src);

// IFCE metadata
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

bool FindDxbcChunk(const std::vector<uint8_t>& dxbc, const char tag[4], size_t& out_offset, size_t& out_size);
bool HasIfceChunk(const std::vector<uint8_t>& dxbc);
IfceInfo ParseIfceChunk(const std::vector<uint8_t>& dxbc);

// D3D12 Device & Worker Context
struct GpuBuf {
  ComPtr<ID3D12Resource> res;
  uint64_t size = 0;
};

ComPtr<ID3D12Device> CreateD3D12Device(bool debug_layer, bool use_hardware, bool verbose = false);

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

// Resource Builders & Comparison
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

DXGI_FORMAT PickResourceFormat(const BindingInfo& bi, bool is_uav);
void FillTexelData(std::vector<uint8_t>& out, DXGI_FORMAT fmt, uint32_t count, uint64_t seed);
void MergeCompare(CompareResult& acc, const CompareResult& part);
void CompareDwords(const uint32_t* a, const uint32_t* b, size_t count, bool is_float,
                   uint32_t max_ulp_allowed, bool allow_min16, const std::string& label, CompareResult& res);
void CompareTextureBytes(const uint8_t* a, const uint8_t* b, uint32_t width, uint32_t height,
                         uint32_t depth, uint64_t row_pitch, DXGI_FORMAT fmt,
                         uint32_t max_ulp_allowed, bool allow_min16, const std::string& label, CompareResult& res);
bool BuildSoEntries(const std::vector<SigParam>& outputs,
                    std::vector<D3D12_SO_DECLARATION_ENTRY>& entries,
                    std::vector<UINT>& strides,
                    std::map<uint32_t, std::vector<bool>>& stream_float_map);
std::string GeneratePassthroughVS(const std::vector<SigParam>& ps_or_gs_inputs, bool for_gs);
std::string GeneratePassthroughHS(const ShaderMeta& meta);
std::string GenerateCompanionDS(const ShaderMeta& meta);

// Verification runners
CompareResult VerifyD3D11InterfacePair(const std::vector<uint8_t>& orig_bc, const std::vector<uint8_t>& new_bc,
                                       const ShaderMeta& meta, int trials, uint32_t max_ulp,
                                       uint32_t refactor_ulp, bool use_hardware, bool verbose);
CompareResult VerifyPair(WorkerCtx& ctx, const std::string& orig_path, const std::string& new_path,
                         int trials, uint32_t max_ulp, uint32_t refactor_ulp, bool verbose);
void DumpInfoQueue(ID3D12Device* dev);
const char* StatusName(CompareResult::Status s);

}  // namespace warp_verify
