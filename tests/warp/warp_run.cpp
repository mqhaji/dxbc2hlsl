// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Musa Haji

#include "warp_common.h"

namespace warp_verify {

CompareResult VerifyD3D11InterfacePair(const std::vector<uint8_t>& orig_bc, const std::vector<uint8_t>& new_bc,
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
      const std::string fallback_name = "CFt" + std::to_string(orig_table_id);
      hr = orig_linkage->CreateClassInstance(orig_name.c_str(), cb_slot, cb_off, 0, 0, &orig_insts[slot]);
      if (FAILED(hr)) {
        overall.status = CompareResult::SKIP;
        overall.detail = "orig CreateClassInstance(" + orig_name + ") " + FormatHR(hr);
        return overall;
      }
      hr = new_linkage->CreateClassInstance(orig_name.c_str(), cb_slot, cb_off, 0, 0, &new_insts[slot]);
      if (FAILED(hr)) {
        hr = new_linkage->CreateClassInstance(fallback_name.c_str(), cb_slot, cb_off, 0, 0, &new_insts[slot]);
      }
      if (FAILED(hr)) {
        overall.status = CompareResult::FAIL;
        overall.detail = "new CreateClassInstance(" + orig_name + "/" + fallback_name + ") " + FormatHR(hr);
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

CompareResult VerifyPair(WorkerCtx& ctx, const std::string& orig_path, const std::string& new_path,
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

void DumpInfoQueue(ID3D12Device* dev) {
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

const char* StatusName(CompareResult::Status s) {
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

}  // namespace warp_verify
