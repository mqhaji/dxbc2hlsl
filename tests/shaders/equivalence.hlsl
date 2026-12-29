// Comprehensive SM 4.0 / 5.0 / 5.1 1:1 runtime equivalence test suite.
// Each entry point is compiled with FXC (full + stripped), decompiled,
// recompiled, and executed side-by-side against the original bytecode on D3D12 WARP.

#if defined(EQ_FLOAT_MATH)
cbuffer FloatParams : register(b0)
{
    float4 fa;
    float4 fb;
};

float4 eq_float_math(float4 p : SV_Position, float4 v : TEXCOORD0) : SV_Target0
{
    float4 a = v + fa * 0.5;
    float4 b = fb - v * 0.25;
    float4 t = 0;
    t.x = sin(a.x) + cos(b.x) + exp2(clamp(a.y, -4.0, 4.0));
    t.y = log2(max(abs(a.z), 0.001)) + rsqrt(max(abs(b.y), 0.001)) + sqrt(max(b.z, 0.0));
    t.z = rcp(max(abs(b.w), 0.1)) + frac(a.w) + floor(a.x) + ceil(b.x) + trunc(a.y) + round(b.y);
    t.w = saturate(dot(a.xyz, b.xyz)) + f16tof32(f32tof16(a.x * 1.5)) + abs(-b.z);

    // Precise math to verify precise scoping doesn't alter semantics
    precise float px = (a.x * b.x) + (a.y * b.y);
    t.x += px * 0.125;

    // Deliberate NaN / comparison / movc / fused-cmp checks
    float maybeNan = (p.x < 4.0) ? sqrt(-1.0) : (a.x - b.x);
    float c1 = (maybeNan == 0.0) ? 1.0 : -1.0;
    float c2 = (maybeNan != 0.0) ? 2.0 : -2.0;
    float c3 = (maybeNan < 0.5) ? 3.0 : -3.0;
    float c4 = (maybeNan >= 0.5) ? 4.0 : -4.0;
    float c5 = 0.0;
    [branch] if (!(maybeNan < 1.0)) c5 = 5.0;
    [branch] if (a.x < b.x) c5 += 0.5;
    else c5 -= 0.25;

    return t + float4(c1, c2, c3, c4) * 0.1 + c5;
}

#elif defined(EQ_INT_BITOPS)
cbuffer IntParams : register(b0)
{
    int4 ia;
    uint4 ua;
    int shiftAmt;
    uint msadRef;
};
RWStructuredBuffer<uint4> intOut : register(u0);

[numthreads(8, 1, 1)]
void eq_int_bitops(uint3 tid : SV_DispatchThreadID)
{
    int idx = (int)tid.x;
    int sA = ia.x - idx * 3 - 5; // includes negatives
    int sB = ia.y + (idx & 3) + 1;
    uint uA = ua.x ^ (tid.x * 0x01030507u);
    uint uB = (ua.y | 1u) + tid.x;
    uint sh = (uint)((shiftAmt + idx) & 15);

    // 32x32->64 signed and unsigned multiply (hi + lo)
    int2 imulHiLo;
    imulHiLo.x = sA * sB;
    // Signed & unsigned div/rem (guard nonzero divisor)
    int dS = (sB == 0) ? 3 : sB;
    uint dU = (uB == 0u) ? 5u : uB;
    int qS = sA / dS;
    int rS = sA % dS;
    uint qU = uA / dU;
    uint rU = uA % dU;

    // Signed arithmetic shift (negative) vs unsigned logical shift
    int negVal = -1234567 - idx * 997;
    int sar = negVal >> sh;
    uint shr = asuint(negVal) >> sh;
    uint shl = uA << sh;

    // Bitfield insert / extract (signed sign-extend & unsigned)
    uint width = 5u + (tid.x & 7u);
    uint offset = 2u + (tid.x & 3u);
    // Use bitfield emulation via HLSL intrinsics / masks -> FXC lowers to bfi/ubfe/ibfe
    uint mask = ((1u << width) - 1u) << offset;
    uint bfiVal = (uA & ~mask) | ((uB << offset) & mask);
    uint ubfeVal = (bfiVal >> offset) & ((1u << width) - 1u);
    int ibfeVal = ((int)(bfiVal << (32u - width - offset))) >> (32u - width);

    // Bit scan intrinsics (including 0 and ~0 edge cases)
    uint testBits = (tid.x == 0u) ? 0u : ((tid.x == 1u) ? ~0u : (uA ^ (1u << (tid.x + 3u))));
    int fbhU = firstbithigh(testBits);
    int fbl = firstbitlow(testBits);
    int fbhS = firstbithigh((tid.x == 2u) ? -1 : negVal);
    uint rev = reversebits(testBits);
    uint cnt = countbits(testBits);

    // msad4
    uint4 m = msad4(msadRef ^ tid.x, uint2(uA, uB), uint4(tid.x, 1u, 2u, 3u));

    // Float <-> int <-> uint conversions
    float f = (float)sA * 0.375 - (float)uB * 0.125;
    int f2i = (int)f;
    uint f2u = (uint)max(f, 0.0);

    uint base = tid.x * 4u;
    intOut[base + 0u] = uint4(asuint(imulHiLo.x), asuint(qS ^ rS), qU ^ rU, asuint(sar) ^ shr);
    intOut[base + 1u] = uint4(shl, bfiVal, ubfeVal, asuint(ibfeVal));
    intOut[base + 2u] = uint4(asuint(fbhU), asuint(fbl), asuint(fbhS), rev ^ cnt);
    intOut[base + 3u] = m ^ uint4(asuint(f2i), f2u, asuint(f), uA + uB);
}

#elif defined(EQ_FLOW_AND_SPLITS)
cbuffer FlowParams : register(b0)
{
    uint loopCount;
    uint switchKey;
    float4 bias;
    int4 selFlags;
};
RWByteAddressBuffer flowOut : register(u0);
groupshared uint gWords[16];

[numthreads(8, 1, 1)]
void eq_flow_and_splits(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    uint n = min(loopCount, 8u);

    // Early return on odd thread group edge? Keep deterministic output per thread
    uint accU = gi * 3u;
    float3 accF = bias.xyz * (float)(gi + 1u);

    // Switch with fallthrough and default
    uint key = (switchKey + gi) & 7u;
    [branch] switch (key)
    {
        case 0u:
            accU += 11u;
            accF.x += 1.5;
            break;
        case 1u:
        case 2u:
            accU ^= 0x55u;
            accF.y *= 1.25;
            break;
        case 3u:
            accU += 7u;
            break;
        case 4u:
            accU += 13u;
            accF.z -= 0.75;
            break;
        default:
            accU += key * 2u;
            break;
    }

    // CB-bounded loop + GroupMemoryBarrierWithGroupSync (tests X4026 safety too)
    uint initSlot = (gi == 0u) ? 1u : 0u;
    if (gi == 0u)
    {
        [loop] for (uint i = 0u; i < n; ++i)
            gWords[i] = i * 5u + initSlot;
    }
    GroupMemoryBarrierWithGroupSync();

    // Indexed temp array + break/continue + mixed float/uint live lanes
    float4 arr[4] = (float4[4])0;
    [loop] for (uint k = 0u; k < 4u; ++k)
    {
        if (k == 2u && (gi & 1u) != 0u) continue;
        arr[k] = float4(accF, (float)(accU + k)) * 0.25;
        if (k == 3u && n == 0u) break;
    }

    // movc selecting small raw integers across branches
    uint rawFlag = (selFlags.x != 0) ? 1u : 0u;
    [branch] if ((gi & 2u) != 0u)
        rawFlag = (selFlags.y != 0) ? 2u : 3u;
    else
        rawFlag = (accU > 20u) ? 1u : 0u;

    // Combine float and raw int results into byte address buffer
    float3 blended = accF + arr[rawFlag & 3u].xyz;
    uint outWord = rawFlag ^ accU ^ (n > 0u ? gWords[gi % n] : 0u);
    uint addr = tid.x * 16u;
    flowOut.Store4(addr, uint4(asuint(blended.x), asuint(blended.y), asuint(blended.z), outWord));
}

#elif defined(EQ_DOUBLE_OPS)
cbuffer DoubleParams : register(b0)
{
    double da;
    double db;
    double2 dc;
    double dHalf;
    double dMinusEighth;
    double dEps;
    double dFallback;
    uint2 dBits;
    int dInt;
    uint dUint;
};
RWStructuredBuffer<double2> dOut : register(u0);
RWStructuredBuffer<uint4> dMeta : register(u1);

[numthreads(4, 1, 1)]
void eq_double_ops(uint3 tid : SV_DispatchThreadID)
{
    double k = (double)(tid.x + 1u) * dHalf;
    double x = (da + k) + db;
    double y = x * (da + dMinusEighth);
    double z = fma(x, db, y);
    double w = x / ((abs(db) < dEps) ? dFallback : db);
    double r = rcp((abs(da) < dEps) ? (dFallback + dHalf) : da);
    double mn = min(x, y);
    double mx = max(x, y);
    double dfromf = (double)asfloat(dUint ^ (tid.x * 1024u));
    double dfromi = (double)(dInt - (int)tid.x);
    double dfromu = (double)(dUint + tid.x);
    double dfromb = asdouble(dBits.x ^ tid.x, dBits.y);
    double sel = (x < y) ? z : ((x >= w) ? mn : ((x == mx) ? r : ((x != dfromb) ? dfromf : (dfromi + dfromu))));
    double2 pair = double2(sel, dfromb + dc.x - dc.y);
    dOut[tid.x] = pair;
    dMeta[tid.x] = uint4((uint)(int)sel, (uint)w, asuint((float)sel), asuint((float)r));
}

#elif defined(EQ_TEXTURES_ALL)
Texture1D<float4> t1d : register(t0);
Texture1DArray<float4> t1da : register(t1);
Texture2D<float4> t2d : register(t2);
Texture2DArray<float4> t2da : register(t3);
Texture3D<float4> t3d : register(t4);
TextureCube<float4> tcube : register(t5);
Texture2D<uint4> t2du : register(t6);
Texture2D<int4> t2di : register(t7);
Buffer<float4> tbuf : register(t8);
SamplerState sLin : register(s0);
SamplerComparisonState sCmp : register(s1);

float4 eq_textures_all(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0
{
    int2 ip = int2(pos.xy) & 15;
    float4 acc = 0;
    acc += t1d.Sample(sLin, uv.x);
    acc += t1da.Sample(sLin, float2(uv.x, 1.0));
    acc += t2d.Sample(sLin, uv, int2(1, -1));
    acc += t2d.SampleBias(sLin, uv, 0.5);
    acc += t2d.SampleLevel(sLin, uv, 1.0);
    acc += t2d.SampleGrad(sLin, uv, ddx(uv), ddy(uv));
    acc += t2d.SampleCmp(sCmp, uv, 0.5);
    acc += t2d.SampleCmpLevelZero(sCmp, uv, 0.4);
    acc += t2d.GatherRed(sLin, uv);
    acc += t2d.GatherGreen(sLin, uv);
    acc += t2d.GatherBlue(sLin, uv);
    acc += t2d.GatherAlpha(sLin, uv);
    acc += t2d.GatherCmpRed(sCmp, uv, 0.5);
    acc += t2da.Sample(sLin, float3(uv, 2.0));
    acc += t3d.Sample(sLin, float3(uv, uv.x));
    acc += tcube.Sample(sLin, float3(uv * 2.0 - 1.0, 1.0));
    acc += t2d.Load(int3(ip, 0), int2(0, 0));
    acc += float4(t2du.Load(int3(ip, 0))) * 0.01;
    acc += float4(t2di.Load(int3(ip, 0))) * 0.01;
    acc += tbuf.Load(ip.x);

    uint w, h, mips;
    t2d.GetDimensions(0, w, h, mips);
    float lod = t2d.CalculateLevelOfDetail(sLin, uv);
    acc += float4((float)w, (float)h, (float)mips, lod) * 0.01;

    clip(uv.x + uv.y - 0.1);
    return acc;
}

#elif defined(EQ_UAV_TGSM_ATOMICS)
RWTexture2D<uint> uTex2D : register(u0);
RWTexture3D<float4> uTex3D : register(u1);
RWBuffer<uint> uBuf : register(u2);
RWByteAddressBuffer uRaw : register(u3);
struct Elem { uint a; uint b; };
RWStructuredBuffer<Elem> uStruct : register(u4);
AppendStructuredBuffer<uint> uAppend : register(u5);
ConsumeStructuredBuffer<uint> uConsume : register(u6);
groupshared uint gsRaw[64];

[numthreads(8, 1, 1)]
void eq_uav_tgsm_atomics(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex)
{
    uint x = tid.x & 15u;
    uint y = (tid.y & 7u) * 2u;

    // Deterministic per-thread writes + TGSM reduction
    gsRaw[gi] = (tid.x + 1u) * 7u;
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0u)
    {
        uint sum = 0u;
        for (uint i = 0u; i < 8u; ++i) sum += gsRaw[i];
        InterlockedAdd(uBuf[0], sum);
        InterlockedMin(uBuf[1], sum);
        InterlockedMax(uBuf[2], sum);
        InterlockedAnd(uBuf[3], sum | 0xF0F0u);
        InterlockedOr(uBuf[4], sum);
        InterlockedXor(uBuf[5], sum);
    }

    // Per-thread non-racy InterlockedExchange / CompareExchange
    uint prev = 0u;
    InterlockedExchange(uTex2D[uint2(x, y)], tid.x * 3u + 1u, prev);
    uint orig = 0u;
    InterlockedCompareExchange(uTex2D[uint2(x, y + 1u)], prev, 99u, orig);

    // Raw byte address Load/Store 1..4 (disjoint per thread)
    uint slot = tid.y * 16u + tid.x;
    uint addr = (slot & 7u) * 16u;
    uint4 rv = uRaw.Load4(addr);
    uRaw.Store(256u + slot * 4u, rv.x ^ prev ^ orig);
    uRaw.Store2(512u + slot * 8u, uint2(rv.y, prev));
    uRaw.Store3(1024u + slot * 16u, uint3(rv.z, orig, tid.x));
    uRaw.Store4(2048u + slot * 16u, rv + uint4(1u, 2u, 3u, 4u));

    // RWStructuredBuffer & RWTexture3D (disjoint per thread)
    Elem e;
    e.a = prev + tid.x;
    e.b = orig ^ (tid.x * 5u);
    uStruct[slot] = e;
    uTex3D[uint3(x & 7u, (y + ((tid.x >> 3) & 1u)) & 7u, tid.x & 7u)] = float4(e.a, e.b, prev, orig) * 0.125;

    // Single-thread Consume + Append keeps counter updates 100% deterministic
    if (tid.x == 0u && tid.y == 0u)
    {
        uint v = uConsume.Consume();
        uAppend.Append(v ^ 0xA5A5u);
    }
}

#elif defined(EQ_VS_PACKED)
cbuffer VSParams : register(b0)
{
    row_major float3x4 xform[3] : packoffset(c0);
    column_major float4x4 proj : packoffset(c12);
    bool useAlt : packoffset(c16.x);
    float3 tint : packoffset(c16.y);
    uint matIdx : packoffset(c17.x);
};

struct VSIn
{
    float4 pos : POSITION;
    float3 nrm : NORMAL;
    uint4 ids : BLENDINDICES;
    uint vid : SV_VertexID;
    uint iid : SV_InstanceID;
};

struct VSOut
{
    float4 pos : SV_Position;
    float clip0 : SV_ClipDistance0;
    nointerpolation uint packedId : TEXCOORD0;
    nointerpolation int signedId : TEXCOORD1;
    float3 col : COLOR0;
    float2 uv : TEXCOORD2;
};

VSOut eq_vs_packed(VSIn i)
{
    VSOut o;
    uint mi = (matIdx + i.iid) % 3u;
    float3 w = mul(xform[mi], float4(i.pos.xyz, 1.0));
    o.pos = mul(proj, float4(w, 1.0));
    o.clip0 = dot(w, tint);
    o.packedId = i.vid ^ (i.iid << 8) ^ i.ids.x;
    o.signedId = (int)i.vid - (int)i.ids.y;
    o.col = useAlt ? (i.nrm * tint) : (w * 0.25);
    o.uv = i.pos.xy + float2(i.iid, i.vid) * 0.01;
    return o;
}

#elif defined(EQ_PS_MRT_DEPTH)
struct PSOut
{
    float4 c0 : SV_Target0;
    uint4 c1 : SV_Target1;
    int4 c2 : SV_Target2;
    float depth : SV_Depth;
    uint cov : SV_Coverage;
};

PSOut eq_ps_mrt_depth(float4 pos : SV_Position, float2 uv : TEXCOORD0, bool front : SV_IsFrontFace)
{
    clip(uv.x - 0.05);
    PSOut o;
    o.c0 = float4(uv, pos.z, front ? 1.0 : 0.0);
    uint ix = (uint)pos.x;
    uint iy = (uint)pos.y;
    o.c1 = uint4(ix, iy, ix ^ iy, front ? 7u : 3u);
    o.c2 = int4((int)ix - 8, (int)iy - 8, front ? 5 : -5, (int)(ix + iy) - 16);
    o.depth = saturate(uv.x * 0.5 + 0.25);
    o.cov = front ? 1u : 0u;
    return o;
}

#elif defined(EQ_GS_MULTISTREAM)
struct GSIn { float4 pos : SV_Position; uint id : TEXCOORD0; };
struct Stream0 { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct Stream1 { uint id : TEXCOORD0; int tag : TEXCOORD1; };

[maxvertexcount(6)]
void eq_gs_multistream(point GSIn inp[1], inout PointStream<Stream0> s0, inout PointStream<Stream1> s1)
{
    Stream0 a;
    a.pos = inp[0].pos;
    a.uv = inp[0].pos.xy * 0.5 + 0.5;
    s0.Append(a);
    a.pos.x += 0.25;
    s0.Append(a);
    s0.RestartStrip();

    Stream1 b;
    b.id = inp[0].id ^ 0x13u;
    b.tag = (int)inp[0].id - 4;
    s1.Append(b);
    s1.RestartStrip();
}

#elif defined(EQ_SM51_SPACES)
struct SpaceParam { float4 tint; };
ConstantBuffer<SpaceParam> cbArr[4] : register(b0, space1);
Texture2D<float4> texArr[4] : register(t2, space2);
SamplerState sampArr[2] : register(s1, space3);

float4 eq_sm51_spaces(float2 uv : TEXCOORD0, uint idx : TEXCOORD1) : SV_Target0
{
    uint i = idx & 3u;
    uint s = idx & 1u;
    return texArr[NonUniformResourceIndex(i)].Sample(sampArr[NonUniformResourceIndex(s)], uv)
         * cbArr[NonUniformResourceIndex(i)].tint;
}

#elif defined(EQ_SM51_UNBOUNDED)
struct UnbC { float4 scale; };
ConstantBuffer<UnbC> uCbs[] : register(b0, space2);
Texture2D<float4> uTexs[] : register(t0, space2);
SamplerState uSamps[] : register(s0, space2);

float4 eq_sm51_unbounded(float2 uv : TEXCOORD0, uint idx : TEXCOORD1) : SV_Target0
{
    uint i = idx & 7u;
    return uTexs[NonUniformResourceIndex(i)].Sample(uSamps[NonUniformResourceIndex(i)], uv)
         * uCbs[NonUniformResourceIndex(i)].scale;
}

#elif defined(EQ_SM51_ROV)
RasterizerOrderedTexture2D<float4> rTex : register(u0);
RasterizerOrderedBuffer<uint> rBuf : register(u1);
RasterizerOrderedByteAddressBuffer rRaw : register(u2);
struct RElem { uint v; };
RasterizerOrderedStructuredBuffer<RElem> rStruct : register(u3);

void eq_sm51_rov(float4 pos : SV_Position, uint inner : SV_InnerCoverage, out float4 o : SV_Target0, out uint sref : SV_StencilRef)
{
    int2 p = int2(pos.xy) & 15;
    float4 cur = rTex[p];
    rTex[p] = cur + float4(0.25, 0.5, 0.75, 1.0);
    if (p.y < 4)
    {
        uint idx = (uint)p.y * 16u + (uint)p.x;
        rBuf[idx] = inner + (uint)p.y;
        rRaw.Store(idx * 4u, inner ^ (uint)p.y);
        rStruct[idx].v = inner * 3u + (uint)p.y;
    }
    o = cur;
    sref = (inner & 1u) ? 0x33u : 0x55u;
}

#elif defined(EQ_SM51_MINPREC)
cbuffer MinParams : register(b0)
{
    float4 mfIn;
    int4 miIn;
    uint4 muIn;
};
RWStructuredBuffer<float4> mpFloatOut : register(u0);
RWStructuredBuffer<uint4> mpIntOut : register(u1);

[numthreads(4, 1, 1)]
void eq_sm51_minprec(uint3 tid : SV_DispatchThreadID)
{
    min16float4 f = (min16float4)mfIn + (min16float4)0.5;
    min16float4 fm = max(abs(f.zwxy), abs(-f));
    min16float4 fr = mad(fm, (min16float4)0.25, rcp(fm + (min16float4)1.0));
    min16float4 fc = (fm.x > (min16float)1.0) ? fr : fm;
    min16int4 si = (min16int4)miIn - (min16int4)tid.x;
    min16int4 sres = (si >> 1) + abs(si);
    min16int neg = (min16int)(-7 - (int)tid.x);
    min16uint negToU = (min16uint)neg;
    min16uint4 ui = (min16uint4)muIn + (min16uint4)tid.x;
    min16uint4 ures = (ui << 1) ^ (ui >> 1);
    mpFloatOut[tid.x] = (float4)fc;
    mpIntOut[tid.x] = uint4((uint)sres.x, (uint)negToU, (uint)ures.x, (uint)ures.y);
}

#elif defined(EQ_SM51_TILED)
Texture2D<float4> tt : register(t0);
Texture2DMS<float4, 4> tms : register(t1);
ByteAddressBuffer traw : register(t2);
struct TEnt { uint val; };
StructuredBuffer<TEnt> tstr : register(t3);
RWTexture2D<float4> trwt : register(u1);
SamplerState ts : register(s0);
SamplerComparisonState tcs : register(s1);

float4 eq_sm51_tiled(float2 uv : TEXCOORD0, int2 off : TEXCOORD1) : SV_Target0
{
    uint s = 0, t = 0;
    float4 acc = tt.Sample(ts, uv, int2(0, 0), 0.5, s); t = s;
    acc += tt.SampleBias(ts, uv, 0.5, int2(0, 0), 0.5, s); t &= s;
    acc += tt.SampleGrad(ts, uv, float2(1, 0), float2(0, 1), int2(0, 0), 0.5, s); t &= s;
    acc += tt.SampleLevel(ts, uv, 0.0, int2(0, 0), s); t &= s;
    acc += tt.SampleCmp(tcs, uv, 0.5, int2(0, 0), 0.5, s); t &= s;
    acc += tt.SampleCmpLevelZero(tcs, uv, 0.5, int2(0, 0), s); t &= s;
    acc += tt.GatherRed(ts, uv, int2(0, 0), s); t &= s;
    acc += tt.GatherCmpRed(tcs, uv, 0.5, int2(0, 0), s); t &= s;
    acc += tt.GatherRed(ts, uv, off, s); t &= s;
    acc += tt.GatherCmpRed(tcs, uv, 0.5, off, s); t &= s;
    acc += tt.Load(int3(0, 0, 0), int2(0, 0), s); t &= s;
    acc += tms.Load(int2(0, 0), 0, int2(0, 0), s); t &= s;
    acc += trwt.Load(int2(0, 0), s); t &= s;
    uint e = traw.Load(0, s); t &= s;
    uint f = tstr.Load(0, s).val; t &= s;
    return CheckAccessFullyMapped(t) ? (acc + (float)(e + f)) : 0;
}

#elif defined(EQ_DISCARD_LIVE_CMP)
cbuffer DiscardParams : register(b0)
{
    float4 thresh;
};

float4 eq_discard_live_cmp(float4 pos : SV_Position, float4 uv : TEXCOORD0) : SV_Target0
{
    bool c = (uv.x > thresh.x);
    float mask = c ? 1.0 : 0.0;
    clip(uv.y - thresh.y);
    float outR = c ? (uv.z + 0.25) : (uv.w - 0.5);
    float outG = c ? 2.0 : 0.5;
    return float4(outR, outG, mask, uv.x);
}

#elif defined(EQ_WORD_TO_FLOAT_INDEX)
cbuffer WordIdxParams : register(b0)
{
    float4 table[8];
    uint4 idxMask;
};
RWStructuredBuffer<float4> idxOut : register(u0);

[numthreads(8, 1, 1)]
void eq_word_to_float_index(uint3 tid : SV_DispatchThreadID)
{
    uint idx = (tid.x ^ idxMask.x) & 7u;
    float carried = asfloat(idx);
    uint recovered = asuint(carried);
    float4 v = table[recovered] + (float)idx;
    if (tid.x > 0u)
    {
        float carried2 = asfloat((idx + 3u) & 7u);
        v += table[asuint(carried2)];
    }
    idxOut[tid.x] = v;
}

#elif defined(EQ_EVAL_AND_FMA)
Texture2D<float4> evTex : register(t0);
SamplerState evSamp : register(s0);

float4 eq_eval_and_fma(float4 pos : SV_Position, float4 uv : TEXCOORD0) : SV_Target0
{
    float2 cUv = EvaluateAttributeCentroid(uv.xy);
    float2 sUv = EvaluateAttributeAtSample(uv.xy, 0);
    float2 snUv = EvaluateAttributeSnapped(uv.xy, int2(1, -1));
    precise float f = mad(cUv.x, sUv.y, snUv.x);
    float d = ddx_coarse(f) + ddx_fine(f) + ddy_coarse(f) + ddy_fine(f);
    uint h = f32tof16(f + 0.5);
    float hf = f16tof32(h);
    float sc = (float)GetRenderTargetSampleCount();
    float2 sp = GetRenderTargetSamplePosition(0);
    float lod = evTex.CalculateLevelOfDetail(evSamp, cUv);
    return float4(f + hf, d + lod, sc + sp.x, sp.y + cUv.y);
}

#elif defined(EQ_SWAPC_AND_INT_UAV)
cbuffer SwapParams : register(b0)
{
    float4 fa;
    float4 fb;
    uint4 ia;
    uint4 ib;
};
RWBuffer<int> intBuf : register(u0);
RWTexture2D<int4> intTex : register(u1);
RWStructuredBuffer<float4> swapFloatOut : register(u2);
RWStructuredBuffer<uint4> swapIntOut : register(u3);

[numthreads(8, 1, 1)]
void eq_swapc_and_int_uav(uint3 tid : SV_DispatchThreadID)
{
    float4 a = fa + (float)tid.x;
    float4 b = fb - (float)tid.x;
    [flatten]
    if ((tid.x & 1u) != 0u)
    {
        float4 tmp = a;
        a = b;
        b = tmp;
    }
    uint4 x = (ia + tid.x) & 7u;
    uint4 y = (ib + tid.x * 2u) & 7u;
    [flatten]
    if ((tid.x & 2u) != 0u)
    {
        uint4 ut = x;
        x = y;
        y = ut;
    }
    int2 p = int2(tid.x, 0);
    intBuf[tid.x] = (int)(x.x - y.x);
    int prev = intBuf[tid.x];
    intTex[p] = int4(prev, (int)x.y, -(int)y.z, (int)tid.x);
    int4 loaded = intTex[p];
    swapFloatOut[tid.x] = a + b * 0.5;
    swapIntOut[tid.x] = x ^ y ^ (uint4)loaded;
}

#elif defined(EQ_SIGNED_ATOMICS)
struct SignedStats
{
    int maxVal;
    int minVal;
    int sumVal;
    uint uminVal;
};
cbuffer SignedAtomicParams : register(b0)
{
    int4 sVals;
    uint4 uVals;
};
groupshared int gSigned[2];
groupshared uint gUnsigned[1];
RWStructuredBuffer<SignedStats> statsOut : register(u0);

[numthreads(4, 1, 1)]
void eq_signed_atomics(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    if (gtid.x == 0u)
    {
        gSigned[0] = -2147483648;
        gSigned[1] = 2147483647;
        gUnsigned[0] = 0x7fffffffu;
    }
    GroupMemoryBarrierWithGroupSync();
    int v = sVals[gtid.x] - 10;
    InterlockedMax(gSigned[0], v);
    InterlockedMin(gSigned[1], -v);
    InterlockedMin(gUnsigned[0], uVals[gtid.x]);
    GroupMemoryBarrierWithGroupSync();
    if (gtid.x == 0u)
    {
        statsOut[gid.x].maxVal = -100;
        statsOut[gid.x].minVal = 100;
        statsOut[gid.x].sumVal = 0;
        InterlockedMax(statsOut[gid.x].maxVal, gSigned[0]);
        InterlockedMin(statsOut[gid.x].minVal, gSigned[1]);
        InterlockedAdd(statsOut[gid.x].sumVal, gSigned[0] + gSigned[1]);
        statsOut[gid.x].uminVal = gUnsigned[0];
    }
}

#elif defined(EQ_MIXED_ATOMIC)
struct MixedStats
{
    int smax;
    uint umin;
    int smin;
    uint umax;
};
RWStructuredBuffer<MixedStats> mixedBuf : register(u0);

[numthreads(4, 1, 1)]
void eq_mixed_atomic(uint3 tid : SV_DispatchThreadID)
{
    int s = (int)tid.x - 2;
    uint u = (tid.x == 0u) ? 0x80000001u : (tid.x * 3u);
    InterlockedMax(mixedBuf[0].smax, s);
    InterlockedMin(mixedBuf[0].umin, u);
    InterlockedMin(mixedBuf[0].smin, s);
    InterlockedMax(mixedBuf[0].umax, u);
}

#elif defined(EQ_DS_TRI)
struct DsTriCP { float4 pos : POSITION; float2 uv : TEXCOORD0; };
struct DsTriPatch { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; float extra : EXTRA; };
struct DsTriOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

[domain("tri")]
DsTriOut eq_ds_tri(DsTriPatch p, float3 uvw : SV_DomainLocation, const OutputPatch<DsTriCP, 3> op)
{
    DsTriOut o;
    o.pos = op[0].pos * uvw.x + op[1].pos * uvw.y + op[2].pos * uvw.z;
    o.uv = op[0].uv * uvw.x + op[1].uv * uvw.y + op[2].uv * uvw.z + p.extra;
    return o;
}

#elif defined(EQ_DS_QUAD)
struct DsQuadCP { float4 pos : POSITION; float2 uv : TEXCOORD0; };
struct DsQuadPatch { float edges[4] : SV_TessFactor; float inside[2] : SV_InsideTessFactor; float2 extra : EXTRA; };
struct DsQuadOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };

[domain("quad")]
DsQuadOut eq_ds_quad(DsQuadPatch p, float2 uv : SV_DomainLocation, const OutputPatch<DsQuadCP, 4> op)
{
    DsQuadOut o;
    float4 a = lerp(op[0].pos, op[1].pos, uv.x);
    float4 b = lerp(op[2].pos, op[3].pos, uv.x);
    o.pos = lerp(a, b, uv.y);
    o.uv = uv + p.extra;
    return o;
}

#elif defined(EQ_HS_TRI)
struct HsTriCP { float4 pos : POSITION; float2 uv : TEXCOORD0; };
struct HsTriPatch { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; float extra : EXTRA; };
HsTriPatch HsTriPC(InputPatch<HsTriCP, 3> ip, uint pid : SV_PrimitiveID)
{
    HsTriPatch o;
    o.edges[0] = 2.0; o.edges[1] = 3.0; o.edges[2] = 4.0;
    o.inside = 2.5;
    o.extra = ip[0].uv.x + ip[1].uv.y;
    return o;
}
[domain("tri")]
[partitioning("fractional_odd")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("HsTriPC")]
[maxtessfactor(16.0)]
HsTriCP eq_hs_tri(InputPatch<HsTriCP, 3> ip, uint id : SV_OutputControlPointID)
{
    HsTriCP o;
    o.pos = ip[id].pos * 2.0;
    o.uv = ip[id].uv + 0.5;
    return o;
}

#elif defined(EQ_HS_QUAD)
struct HsQuadCP { float4 pos : POSITION; float2 uv : TEXCOORD0; };
struct HsQuadPatch { float edges[4] : SV_TessFactor; float inside[2] : SV_InsideTessFactor; float2 extra : EXTRA; };
HsQuadPatch HsQuadPC(InputPatch<HsQuadCP, 4> ip, OutputPatch<HsQuadCP, 4> op, uint pid : SV_PrimitiveID)
{
    HsQuadPatch o;
    o.edges[0] = 2.0; o.edges[1] = 3.0; o.edges[2] = 4.0; o.edges[3] = 5.0;
    o.inside[0] = 2.5; o.inside[1] = 3.5;
    o.extra = op[0].uv + op[2].uv + (float)pid;
    return o;
}
[domain("quad")]
[partitioning("integer")]
[outputtopology("triangle_ccw")]
[outputcontrolpoints(4)]
[patchconstantfunc("HsQuadPC")]
HsQuadCP eq_hs_quad(InputPatch<HsQuadCP, 4> ip, uint id : SV_OutputControlPointID)
{
    HsQuadCP o;
    o.pos = ip[id].pos + float4(0.0, 1.0, 0.0, 0.0);
    o.uv = ip[id].uv * 0.5;
    return o;
}

#elif defined(EQ_HS_PASSTHROUGH)
struct HsPassCP { float4 pos : POSITION; float2 uv : TEXCOORD0; };
struct HsPassPatch { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
HsPassPatch HsPassPC(InputPatch<HsPassCP, 3> ip, uint pid : SV_PrimitiveID)
{
    HsPassPatch o;
    float d = length(ip[0].pos.xyz) + 1.0;
    o.edges[0] = d; o.edges[1] = d + 1.0; o.edges[2] = d + 2.0;
    o.inside = d * 0.5;
    return o;
}
[domain("tri")]
[partitioning("pow2")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("HsPassPC")]
HsPassCP eq_hs_passthrough(InputPatch<HsPassCP, 3> ip, uint id : SV_OutputControlPointID)
{
    return ip[id];
}
#elif defined(EQ_MIXED_TGSM_ATOMIC)
struct MixedTgsmEntry
{
    int smin;
    uint umin;
    int smax;
    uint umax;
};
groupshared MixedTgsmEntry shMixed[2];
RWStructuredBuffer<MixedTgsmEntry> mixedTgsmOut : register(u0);

[numthreads(4, 1, 1)]
void eq_mixed_tgsm_atomic(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint s = gid.x & 1u;
    if (tid.x == 0u)
    {
        shMixed[s].smin = 100;
        shMixed[s].umin = 0x80000005u;
        shMixed[s].smax = -100;
        shMixed[s].umax = 0u;
    }
    GroupMemoryBarrierWithGroupSync();
    int sv = (int)tid.x - 2;
    uint uv = tid.x == 0u ? 0x80000001u : (tid.x * 3u);
    InterlockedMin(shMixed[s].smin, sv);
    InterlockedMin(shMixed[s].umin, uv);
    InterlockedMax(shMixed[s].smax, sv);
    InterlockedMax(shMixed[s].umax, uv);
    GroupMemoryBarrierWithGroupSync();
    if (tid.x == 0u)
    {
        mixedTgsmOut[gid.x].smin = 100;
        mixedTgsmOut[gid.x].umin = 0x80000005u;
        mixedTgsmOut[gid.x].smax = -100;
        mixedTgsmOut[gid.x].umax = 0u;
        InterlockedMin(mixedTgsmOut[gid.x].smin, shMixed[s].smin);
        InterlockedMin(mixedTgsmOut[gid.x].umin, shMixed[s].umin);
        InterlockedMax(mixedTgsmOut[gid.x].smax, shMixed[s].smax);
        InterlockedMax(mixedTgsmOut[gid.x].umax, shMixed[s].umax);
    }
}
#elif defined(EQ_SUBROUTINE_CALL)
cbuffer SubParams : register(b0)
{
    uint4 subSel;
    float4 subIn;
};
RWStructuredBuffer<float4> subOut : register(u0);

float4 SubHelper(uint k, float4 v)
{
    float4 a = v + (float)(k + 1u) * 0.25;
    a = sin(a) * 1.5 + cos(a * 0.5);
    a = a * a + float4(0.1, 0.2, 0.3, 0.4);
    a = sqrt(abs(a) + 0.01);
    return a * (float)(k + 2u) * 0.5;
}

[numthreads(8, 1, 1)]
void eq_subroutine_call(uint3 tid : SV_DispatchThreadID)
{
    uint sel = (tid.x + subSel.x) & 3u;
    float4 v = subIn + (float)tid.x * 0.125;
    float4 r = 0;
    [call] switch (sel)
    {
        case 0: r = SubHelper(0u, v); break;
        case 1: r = SubHelper(1u, v * 1.25); break;
        case 2: r = SubHelper(2u, v - 0.5); break;
        default: r = SubHelper(3u, v * 0.75 + 0.25); break;
    }
    subOut[tid.x] = r;
}
#elif defined(EQ_DOUBLE_LANES)
// Avoids .zw IMMEDIATE64 literals in dadd/dmul because d3d10warp.dll mis-executes them.
cbuffer DblLaneParams : register(b0)
{
    double da;
    double db;
    double2 dc;
    double2 dd;
    double2 de;
};
RWStructuredBuffer<double2> dlOut : register(u0);
RWStructuredBuffer<uint4> dlFlags : register(u1);

[numthreads(4, 1, 1)]
void eq_double_lanes(uint3 tid : SV_DispatchThreadID)
{
    double t = (double)tid.x;
    double2 v = double2(t, t) * dd;
    double x = da + v.x;
    double y = db - v.y;
    double z = dc.x * x + de.x;
    double w = dc.y - y * dd.x;
    double c0 = (x >= y) ? z : w;
    double c1 = (z < w) ? (x + de.y) : (y - de.x);
    bool eq0 = (c0 == (z + 0.0));
    bool ne0 = (c1 != 0.0);
    dlOut[tid.x] = double2(c0, c1);
    dlFlags[tid.x] = uint4(eq0 ? 1u : 0u, ne0 ? 1u : 0u, (uint)max(0.0, c0), (uint)asuint((float)c1));
}

#elif defined(EQ_VS_CLIP_CULL)
cbuffer ClipParams : register(b0)
{
    float4 clipPlane;
    uint4 clipTag;
};
struct ClipVSIn
{
    float4 pos : POSITION0;
    float2 uv0 : TEXCOORD0;
    float3 nrm : NORMAL1;
};
struct ClipVSOut
{
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    nointerpolation uint tag : TEXCOORD1;
    float clipDist : SV_ClipDistance0;
    float cullDist : SV_CullDistance0;
};
ClipVSOut eq_vs_clip_cull(ClipVSIn i)
{
    ClipVSOut o;
    o.pos = i.pos + float4(0.1, -0.2, 0.0, 0.0);
    o.uv = i.uv0 + i.nrm.xy * 0.25;
    o.tag = clipTag.x ^ (uint)abs(i.nrm.z * 7.0);
    o.clipDist = dot(i.pos, clipPlane) + 2.0;
    o.cullDist = dot(i.pos.xyz, i.nrm) + 3.0;
    return o;
}

#elif defined(EQ_PS_PACKED_SYSVAL)
struct SysPSOut
{
    float4 col : SV_Target0;
    uint covOut : SV_Coverage;
};
SysPSOut eq_ps_packed_sysval(
    float2 uv : TEXCOORD0,
    float4 pos : SV_Position,
    uint prim : SV_PrimitiveID,
    bool front : SV_IsFrontFace,
    uint samp : SV_SampleIndex,
    uint covIn : SV_Coverage)
{
    SysPSOut o;
    float f = front ? 1.0 : 0.25;
    o.col = float4(uv.x + f, uv.y + (float)prim * 0.125, (float)samp, (float)(covIn & 15u));
    o.covOut = covIn;
    return o;
}

#elif defined(EQ_GS_51)
cbuffer Gs51Params : register(b0, space1)
{
    float4 gsScale;
};
struct Gs51In { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
struct Gs51Out
{
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    uint vp : SV_ViewportArrayIndex;
    uint rt : SV_RenderTargetArrayIndex;
};
[maxvertexcount(3)]
void eq_gs_51(triangle Gs51In v[3], uint pid : SV_PrimitiveID, inout TriangleStream<Gs51Out> stream)
{
    [unroll] for (uint i = 0; i < 3; ++i)
    {
        Gs51Out o;
        o.pos = v[i].pos * gsScale;
        o.uv = v[i].uv + (float)i * 0.125;
        o.vp = pid & 1u;
        o.rt = (pid + i) & 1u;
        stream.Append(o);
    }
    stream.RestartStrip();
}

#elif defined(EQ_DS_51)
cbuffer Ds51Params : register(b0, space1)
{
    float4 dsBias;
};
struct Ds51CP { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
struct Ds51Patch { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; float extra : EXTRA0; };
struct Ds51Out { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
[domain("tri")]
Ds51Out eq_ds_51(Ds51Patch patch, float3 b : SV_DomainLocation, const OutputPatch<Ds51CP, 3> op)
{
    Ds51Out o;
    o.pos = op[0].pos * b.x + op[1].pos * b.y + op[2].pos * b.z + dsBias;
    o.uv = op[0].uv * b.x + op[1].uv * b.y + op[2].uv * b.z + patch.extra;
    return o;
}

#elif defined(EQ_HS_51)
cbuffer Hs51Params : register(b0, space1)
{
    float4 hsTess;
};
struct Hs51CP { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
struct Hs51Patch { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
Hs51Patch Hs51PC(InputPatch<Hs51CP, 3> ip)
{
    Hs51Patch o;
    o.edges[0] = clamp(abs(hsTess.x) + 1.5, 1.0, 4.0);
    o.edges[1] = clamp(abs(hsTess.y) + 1.5, 1.0, 4.0);
    o.edges[2] = clamp(abs(hsTess.z) + 1.5, 1.0, 4.0);
    o.inside = clamp(abs(hsTess.w) + 1.5, 1.0, 4.0);
    return o;
}
[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("Hs51PC")]
Hs51CP eq_hs_51(InputPatch<Hs51CP, 3> ip, uint id : SV_OutputControlPointID)
{
    Hs51CP o;
    o.pos = ip[id].pos + hsTess * 0.1;
    o.uv = ip[id].uv + 0.25;
    return o;
}
#elif defined(EQ_IMM_ATOMICS_AND_RAW_TGSM)
struct ImmAtomEntry { uint uval; int sval; };
globallycoherent RWStructuredBuffer<ImmAtomEntry> immAtomBuf : register(u0);
RWStructuredBuffer<uint4> immAtomOut : register(u1);
groupshared uint rawSh[8];
groupshared struct { int s; uint u; } rawMixed;

[numthreads(4, 1, 1)]
void eq_imm_atomics_and_raw_tgsm(uint3 tid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    uint idx = gid.x * 4u + tid.x;
    if (tid.x == 0u)
    {
        rawSh[0] = 0x55u;
        rawSh[1] = 10u;
        rawMixed.s = -5;
        rawMixed.u = 20u;
    }
    GroupMemoryBarrierWithGroupSync();
    uint o0, o1, o2, o3, o4, o5;
    int oi0, oi1, oi2;
    InterlockedAdd(immAtomBuf[gid.x].uval, tid.x + 1u, o0);
    InterlockedAnd(immAtomBuf[gid.x].uval, 0xFFu, o1);
    InterlockedOr(immAtomBuf[gid.x].uval, 1u << tid.x, o2);
    InterlockedXor(immAtomBuf[gid.x].uval, tid.x, o3);
    InterlockedMin(immAtomBuf[gid.x].uval, tid.x + 3u, o4);
    InterlockedMax(immAtomBuf[gid.x].uval, tid.x + 7u, o5);
    InterlockedAdd(immAtomBuf[gid.x].sval, (int)tid.x - 2, oi0);
    InterlockedMin(immAtomBuf[gid.x].sval, (int)tid.x - 5, oi1);
    InterlockedMax(immAtomBuf[gid.x].sval, (int)tid.x + 5, oi2);
    InterlockedCompareStore(immAtomBuf[gid.x].uval, 0u, 1u);
    uint rt;
    InterlockedAdd(rawSh[tid.x & 1u], 1u, rt);
    int rsm;
    uint rum;
    InterlockedMin(rawMixed.s, (int)tid.x - 10, rsm);
    InterlockedMax(rawMixed.u, tid.x + 30u, rum);
    GroupMemoryBarrierWithGroupSync();
    immAtomOut[idx] = uint4(o0 + o1 + o2 + o3, o4 + o5 + rt, (uint)(oi0 + oi1 + oi2 + rsm), rum + rawSh[0] + rawSh[1]);
}

#elif defined(EQ_BUFINFO_AND_TEXTURES_EXTRA)
struct BfItem { float4 a; uint4 b; };
Buffer<float4> bfTyped : register(t0);
StructuredBuffer<BfItem> bfStruct : register(t1);
ByteAddressBuffer bfRaw : register(t2);
Texture2DMSArray<float4, 4> texMsArr : register(t3);
TextureCubeArray<float4> texCubeArr : register(t4);
SamplerState exSamp : register(s0);
RWBuffer<uint> rwBfTyped : register(u0);
RWStructuredBuffer<BfItem> rwBfStruct : register(u1);
RWByteAddressBuffer rwBfRaw : register(u2);
RWTexture1D<float4> rwTex1D : register(u3);
RWTexture1DArray<uint4> rwTex1DArr : register(u4);
RWTexture2DArray<int4> rwTex2DArr : register(u5);
RWStructuredBuffer<float4> exOut : register(u6);

[numthreads(4, 1, 1)]
void eq_bufinfo_and_textures_extra(uint3 tid : SV_DispatchThreadID)
{
    uint d0, d1, d2, d3, d4, d5, ds0, ds1, dsw0, dsw1;
    bfTyped.GetDimensions(d0);
    bfStruct.GetDimensions(ds0, ds1);
    bfRaw.GetDimensions(d1);
    rwBfTyped.GetDimensions(d2);
    rwBfStruct.GetDimensions(dsw0, dsw1);
    rwBfRaw.GetDimensions(d3);
    uint mw, mh, ma, ms;
    texMsArr.GetDimensions(mw, mh, ma, ms);
    float4 mv = texMsArr.Load(int3(tid.x, 0, tid.x & 1u), 0);
    uint cw, ch, ce;
    texCubeArr.GetDimensions(cw, ch, ce);
    float4 cv = texCubeArr.SampleLevel(exSamp, float4(0.5, 0.25, 1.0, (float)(tid.x & 1u)), 0.0);
    rwTex1D[tid.x] = mv + cv;
    rwTex1DArr[uint2(tid.x, 0)] = uint4(d0 + d1, ds0 + ds1, d2 + d3, dsw0 + dsw1);
    rwTex2DArr[uint3(tid.x, 0, 0)] = int4((int)mw, (int)mh, (int)ma, (int)(ms + cw + ch + ce));
    exOut[tid.x] = mv + cv + float4(d0, d1, d2, d3);
}

#elif defined(EQ_ALU_BIT_AND_CTRL)
cbuffer AluParams : register(b0)
{
    float4 aluA;
    float4 aluB;
    int4 aluI;
    uint4 aluU;
};
RWStructuredBuffer<float4> aluFOut : register(u0);
RWStructuredBuffer<uint4> aluUOut : register(u1);

[numthreads(4, 1, 1)]
void eq_alu_bit_and_ctrl(uint3 tid : SV_DispatchThreadID)
{
    if (tid.x == 3u && aluU.x == 0xFFFFFFFFu)
    {
        aluFOut[tid.x] = 0;
        return;
    }
    float4 q = aluA / max(abs(aluB), 0.25);
    float d2 = dot(aluA.xy, aluB.xy);
    uint n = ~(aluU.x + tid.x);
    int im = min(aluI.x, (int)tid.x - 2);
    uint um = max(aluU.y, tid.x * 3u);
    uint umd = mad(aluU.z, tid.x + 1u, aluU.w);
    int src = (int)(aluU.x ^ (tid.x * 0x1234567u));
    int ext = (src << 11) >> 19;
    float acc = 0.0;
    [loop] for (uint k = 0; k < 4u; ++k)
    {
        if (k == (tid.x & 3u)) continue;
        acc += aluA[k] * (float)(k + 1u);
    }
    aluFOut[tid.x] = float4(q.x + acc, q.y + d2, q.z, q.w);
    aluUOut[tid.x] = uint4(n, (uint)im, um ^ umd, (uint)ext);
}

#elif defined(EQ_GS_INSTANCED)
struct GsInstIn { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
struct GsInstOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; uint inst : TEXCOORD1; };

[instance(2)]
[maxvertexcount(3)]
void eq_gs_instanced(triangle GsInstIn v[3], uint inst : SV_GSInstanceID, inout TriangleStream<GsInstOut> stream)
{
    GsInstOut o;
    o.pos = v[0].pos + float4((float)inst * 0.25, 0.0, 0.0, 0.0);
    o.uv = v[0].uv + (float)inst * 0.5;
    o.inst = inst;
    stream.Append(o);
    stream.RestartStrip();
}

#elif defined(EQ_HS_ISOLINE)
Texture2D<float4> hsIsoTex : register(t0);
SamplerState hsIsoSamp : register(s0);
struct HsIsoCP { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
struct HsIsoPatch { float edges[2] : SV_TessFactor; float extra : EXTRA0; };
HsIsoPatch HsIsoPC(InputPatch<HsIsoCP, 2> ip)
{
    HsIsoPatch o;
    o.edges[0] = 2.0;
    o.edges[1] = 3.0;
    o.extra = ip[0].uv.x + ip[1].uv.y;
    return o;
}
[domain("isoline")]
[partitioning("integer")]
[outputtopology("line")]
[outputcontrolpoints(2)]
[patchconstantfunc("HsIsoPC")]
HsIsoCP eq_hs_isoline(InputPatch<HsIsoCP, 2> ip, uint id : SV_OutputControlPointID)
{
    HsIsoCP o;
    o.pos = ip[id].pos;
    o.uv = ip[id].uv;
    if (id == 1u)
    {
        o.pos.y += 1.0;
        return o;
    }
    o.uv += hsIsoTex.SampleLevel(hsIsoSamp, ip[id].uv, 0.0).xy;
    return o;
}

#elif defined(EQ_DS_ISOLINE)
struct DsIsoCP { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
struct DsIsoPatch { float edges[2] : SV_TessFactor; float extra : EXTRA0; };
struct DsIsoOut { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
[domain("isoline")]
DsIsoOut eq_ds_isoline(DsIsoPatch patch, float2 t : SV_DomainLocation, const OutputPatch<DsIsoCP, 2> op)
{
    DsIsoOut o;
    o.pos = lerp(op[0].pos, op[1].pos, t.x) + float4(0.0, t.y * 0.25, 0.0, 0.0);
    o.uv = lerp(op[0].uv, op[1].uv, t.x) + patch.extra;
    return o;
}

#elif defined(EQ_PS_EARLYZ)
RWTexture2D<float4> earlyzUav : register(u1);
[earlydepthstencil]
float4 eq_ps_earlyz(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target0
{
    float4 c = float4(uv, uv.x + uv.y, 1.0);
    earlyzUav[uint2(pos.xy) & 15u] = c;
    return c;
}

#elif defined(EQ_PS_DEPTH_GE)
struct DepthGeOut
{
    float4 col : SV_Target0;
    float depth : SV_DepthGreaterEqual;
};
DepthGeOut eq_ps_depth_ge(float4 pos : SV_Position, float2 uv : TEXCOORD0)
{
    DepthGeOut o;
    o.col = float4(uv, 0.5, 1.0);
    o.depth = saturate(uv.x * 0.5 + 0.25);
    return o;
}

#elif defined(EQ_ASM_EDGE_OPS_TEMPLATE)
cbuffer AsmEdgeParams : register(b0)
{
    uint4 ae0;
    uint4 ae1;
    uint4 ae2;
    double2 aeD0;
    double2 aeD1;
};
RWStructuredBuffer<uint4> aeOut : register(u0);

[numthreads(1, 1, 1)]
void eq_asm_edge_ops_template(uint3 tid : SV_DispatchThreadID)
{
    aeOut[0] = ae0 ^ ae1 ^ ae2 ^ uint4(tid.x, (uint)aeD0.x, (uint)aeD1.x, 0u);
}

#elif defined(EQ_PS_INTERFACE)
Texture2D<float4> ifaceTexA : register(t0);
Texture2D<float4> ifaceTexB : register(t1);
SamplerState ifaceSamp : register(s0);

interface ILight
{
    float4 Shade(float4 base, float2 uv);
    float Bias();
};

class CAdd : ILight
{
    float4 offset;
    float biasVal;
    float4 Shade(float4 base, float2 uv)
    {
        return base + offset + ifaceTexA.Sample(ifaceSamp, uv);
    }
    float Bias() { return biasVal; }
};

class CMul : ILight
{
    float4 scale;
    float4 Shade(float4 base, float2 uv)
    {
        return base * scale + ifaceTexB.Sample(ifaceSamp, uv);
    }
    float Bias() { return scale.w; }
};

ILight gLight;
ILight gLights[2];

cbuffer IfaceCB : register(b0)
{
    CAdd gAddInst;
    CMul gMulInst;
    uint gIfaceIdx;
};

float4 eq_ps_interface(float4 col : COLOR0, float2 uv : TEXCOORD0) : SV_Target0
{
    float4 a = gLight.Shade(col, uv);
    float b = gLight.Bias();
    float4 c = gLights[gIfaceIdx & 1u].Shade(a, uv);
    return c + b;
}

#elif defined(EQ_PS_40_DERIV)
float4 eq_ps_40_deriv(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target0
{
    float2 dx = ddx(uv * uv);
    float2 dy = ddy(uv.yx * 2.0);
    return float4(dx, dy);
}

#elif defined(EQ_GS_40_EMIT_CUT)
struct Gs40In { float4 p : POSITION0; float2 uv : TEXCOORD0; };
struct Gs40Out { float4 p : SV_Position; float2 uv : TEXCOORD0; };
[maxvertexcount(3)]
void eq_gs_40_emit_cut(triangle Gs40In v[3], inout TriangleStream<Gs40Out> stream)
{
    Gs40Out o;
    [unroll] for (uint i = 0; i < 3; ++i)
    {
        o.p = v[i].p + float4(0.1, -0.1, 0.0, 0.0);
        o.uv = v[i].uv * 1.5;
        stream.Append(o);
    }
    stream.RestartStrip();
}

#elif defined(EQ_PS_DERIV_SAT_AND_GATHER_PO)
Texture2D<float4> dpoTex2d : register(t0);
Texture2D<float> dpoTexDepth : register(t1);
SamplerState dpoSamp : register(s0);
SamplerComparisonState dpoSampCmp : register(s1);
cbuffer DpoCB : register(b0)
{
    int4 dpoIv;
    uint4 dpoUv;
    float4 dpoFv;
    double2 dpoD0;
    double2 dpoD1;
};

float4 eq_ps_deriv_sat_and_gather_po(float4 p : SV_Position, float2 tc : TEXCOORD0) : SV_Target0
{
    // _sat on derivatives and float conversions
    float s1 = saturate(ddx_coarse(tc.x)) + saturate(ddx_fine(tc.y)) + saturate(ddy_coarse(tc.x)) + saturate(ddy_fine(tc.y));
    float s2 = saturate((float)dpoIv.x) + saturate((float)dpoUv.x) + saturate(f16tof32(dpoUv.y)) + saturate((float)dpoD0.x);

    // gather4_po / gather4_po_c with dynamic int2 offsets
    float4 gpo = dpoTex2d.GatherRed(dpoSamp, tc, dpoIv.xy);
    float4 gpo4 = dpoTex2d.GatherGreen(dpoSamp, tc, dpoIv.xy, dpoIv.zw, dpoIv.xz, dpoIv.yw);
    float4 gpoc = dpoTexDepth.GatherCmpRed(dpoSampCmp, tc, dpoFv.x, dpoIv.xy);

    // minLodClamp (_cl_s) + tiled status on Sample/SampleBias/SampleGrad/SampleCmp/Gather4_po
    uint st0, st1, st2, st3, st4;
    float4 cl0 = dpoTex2d.Sample(dpoSamp, tc, int2(1, -1), dpoFv.y, st0);
    float4 cl1 = dpoTex2d.SampleBias(dpoSamp, tc, dpoFv.z, int2(0, 1), dpoFv.y, st1);
    float4 cl2 = dpoTex2d.SampleGrad(dpoSamp, tc, ddx(tc), ddy(tc), int2(-1, 0), dpoFv.y, st2);
    float  cl3 = dpoTexDepth.SampleCmp(dpoSampCmp, tc, dpoFv.x, int2(1, 1), dpoFv.y, st3);
    float4 cl4 = dpoTex2d.GatherRed(dpoSamp, tc, dpoIv.xy, st4);

    // precise double and double modifiers (-d, abs(d))
    precise double pd = (-dpoD0.x) * abs(dpoD1.x) + dpoD0.y;
    double2 d2 = (-dpoD0) + abs(dpoD1);

    float stSum = (CheckAccessFullyMapped(st0) ? 1.0 : 0.0) + (CheckAccessFullyMapped(st1) ? 2.0 : 0.0)
                + (CheckAccessFullyMapped(st2) ? 4.0 : 0.0) + (CheckAccessFullyMapped(st3) ? 8.0 : 0.0)
                + (CheckAccessFullyMapped(st4) ? 16.0 : 0.0);
    return gpo + gpo4 + gpoc + cl0 + cl1 + cl2 + cl3 + cl4 + float4(s1, s2, (float)pd + (float)d2.x, stSum + (float)d2.y);
}

#elif defined(EQ_PS_TILED_ALL_AND_DOUBLE_ABSNEG)
Texture2D<float4> taTex2d : register(t0);
Texture2D<float> taTexDepth : register(t1);
Texture2DMS<float4, 4> taTexMs : register(t2);
ByteAddressBuffer taRaw : register(t3);
struct TaItem { float4 a; uint4 b; };
StructuredBuffer<TaItem> taStruct : register(t4);
RWTexture2D<float4> taUavTex : register(u1);
SamplerState taSamp : register(s0);
SamplerComparisonState taSampCmp : register(s1);
cbuffer TaCB : register(b0)
{
    int4 taIv;
    float4 taFv;
    double2 taD0;
    double2 taD1;
};

float4 eq_ps_tiled_all_and_double_absneg(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target0
{
    uint st0, st1, st2, st3, st4, st5, st6, st7;
    float4 a = taTex2d.Load(int3(int2(p.xy) & 7, 0), int2(1, 0), st0);
    float4 b = taTexMs.Load(int2(p.xy) & 7, 0, int2(0, 1), st1);
    float4 c = taUavTex.Load(int2(p.xy) & 7, st2);
    uint4 raw = taRaw.Load4(0, st3);
    TaItem si = taStruct.Load(0, st4);
    float4 sl = taTex2d.SampleLevel(taSamp, uv, 0.0, int2(1, -1), st5);
    float sclz = taTexDepth.SampleCmpLevelZero(taSampCmp, uv, taFv.x, int2(-1, 1), st6);
    float4 gpoc = taTexDepth.GatherCmpRed(taSampCmp, uv, taFv.x, taIv.xy, st7);

    float lodC = taTex2d.CalculateLevelOfDetail(taSamp, uv);
    float lodU = taTex2d.CalculateLevelOfDetailUnclamped(taSamp, uv);

    // resinfo float
    float w, h, mips;
    taTex2d.GetDimensions(0, w, h, mips);
    float2 invWH = 1.0 / float2(w, h);

    // Double ABSNEG (-abs(d))
    double dnegabs = -abs(taD0.x) + (-abs(taD1.y));

    uint ok = (CheckAccessFullyMapped(st0) ? 1u : 0u) + (CheckAccessFullyMapped(st1) ? 2u : 0u)
            + (CheckAccessFullyMapped(st2) ? 4u : 0u) + (CheckAccessFullyMapped(st3) ? 8u : 0u)
            + (CheckAccessFullyMapped(st4) ? 16u : 0u) + (CheckAccessFullyMapped(st5) ? 32u : 0u)
            + (CheckAccessFullyMapped(st6) ? 64u : 0u) + (CheckAccessFullyMapped(st7) ? 128u : 0u);
    return a + b + c + asfloat(raw) * 0.0 + si.a + sl + sclz + gpoc + float4(lodC, lodU, invWH.x + (float)dnegabs, (float)ok + invWH.y);
}

#elif defined(EQ_CS_MATRICES_X0_NEG_SWITCH)
struct EqDynItem {
    float4 head;
    uint arr[4];
    float4 tail;
};
StructuredBuffer<EqDynItem> eqSbDyn : register(t0);
RWStructuredBuffer<float4> eqRwDyn : register(u0);
cbuffer EqMatCB : register(b0) {
    row_major float3x4 mRow34;
    column_major float3x4 mCol34;
    row_major float4x3 mRow43;
    float3x3 m33;
    float4x4 mArr[2];
    bool bFlag;
    uint idx;
    int sIdx;
};

[numthreads(4, 1, 1)]
void eq_cs_matrices_x0_neg_switch(uint3 tid : SV_DispatchThreadID) {
    uint k = (idx + tid.x) & 3u;
    uint dynVal = eqSbDyn[tid.x & 1u].arr[k];

    float4 v = float4(1.0 + tid.x, 2.0, 3.0, 1.0);
    float3 r1 = mul(mRow34, v);
    float3 r2 = mul(mCol34, v);
    float4 r3 = mul(mRow43, r1);
    float3 r4 = mul(m33, r2);
    float4 r5 = mul(mArr[k & 1u], v);

    uint localArr[4] = { 1u, 2u, 3u, 4u };
    localArr[k] = dynVal + 1u;
    uint readBack = localArr[(k + 1u) & 3u] + localArr[k];

    int sw = 0;
    [branch] switch (sIdx - 2) {
        case -2: sw = 11; break;
        case -1: sw = 22; break;
        case 0:  sw = 33; break;
        default: sw = 44; break;
    }

    float fFlag = bFlag ? 10.0 : -5.0;
    eqRwDyn[tid.x] = r3 + r5 + float4(r4, fFlag) + float4((float)readBack, (float)sw, (float)dynVal, 0.0);
}

#elif defined(EQ_HS_JOIN_PHASE)
struct EqHsJoinIn { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
struct EqHsJoinOut { float4 pos : POSITION0; float2 uv : TEXCOORD0; };
struct EqHsJoinPatch {
    float edges[4] : SV_TessFactor;
    float inside[2] : SV_InsideTessFactor;
    float extra[4] : EXTRA0;
};
EqHsJoinPatch EqHsJoinPC(InputPatch<EqHsJoinIn, 3> ip, OutputPatch<EqHsJoinOut, 4> op) {
    EqHsJoinPatch o;
    [unroll] for (uint i = 0; i < 4; ++i) {
        o.edges[i] = max(1.0, abs(op[i].pos.x) + (float)(i + 1));
        o.extra[i] = op[i].uv.x + ip[i % 3].uv.y;
    }
    o.inside[0] = (o.edges[0] + o.edges[2]) * 0.5;
    o.inside[1] = (o.edges[1] + o.edges[3]) * 0.5;
    return o;
}
[domain("quad")]
[partitioning("fractional_odd")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(4)]
[patchconstantfunc("EqHsJoinPC")]
EqHsJoinOut eq_hs_join_phase(InputPatch<EqHsJoinIn, 3> ip, uint id : SV_OutputControlPointID) {
    EqHsJoinOut o;
    uint k = id % 3u;
    o.pos = ip[k].pos + float4((float)id * 0.25, 0, 0, 0);
    o.uv = ip[k].uv + ip[(k + 1u) % 3u].uv * 0.5;
    return o;
}

#elif defined(EQ_CS_SM51_UAV_ARRAYS)
struct EqS51 { uint a; int b; float2 c; };
StructuredBuffer<EqS51> eqSbArr[2] : register(t0, space1);
ByteAddressBuffer eqRawArr[2] : register(t2, space1);
RWStructuredBuffer<EqS51> eqRwSbArr[2] : register(u0, space2);
RWByteAddressBuffer eqRwRawArr[2] : register(u2, space2);
RWTexture2D<uint> eqRwTexArr[2] : register(u4, space2);
cbuffer EqC51 : register(b0, space0) { uint sel; };

[numthreads(4, 1, 1)]
void eq_cs_sm51_uav_arrays(uint3 tid : SV_DispatchThreadID) {
    uint i = (sel + tid.x) & 1u;
    EqS51 v = eqSbArr[NonUniformResourceIndex(i)][tid.x];
    uint r = eqRawArr[NonUniformResourceIndex(i)].Load(tid.x * 4u);
    uint old1, old2;
    InterlockedAdd(eqRwSbArr[NonUniformResourceIndex(i)][tid.x].a, v.a + r, old1);
    InterlockedMin(eqRwSbArr[NonUniformResourceIndex(i)][tid.x].b, v.b);
    eqRwRawArr[NonUniformResourceIndex(i)].InterlockedXor(tid.x * 4u, old1, old2);
    InterlockedMax(eqRwTexArr[NonUniformResourceIndex(i)][uint2(tid.x, 0)], old2 ^ r);
}

#elif defined(EQ_PS_UINT_RT_DEPTH_LE)
struct EqPsIntOut {
    uint4 col : SV_Target0;
    float depth : SV_DepthLessEqual;
};
cbuffer EqC3 : register(b0) { uint4 mask; };
EqPsIntOut eq_ps_uint_rt_depth_le(noperspective centroid float4 p : SV_Position, float2 uv : TEXCOORD0) {
    EqPsIntOut o;
    o.col = uint4(uint2(p.xy), asuint(uv.x), asuint(uv.y)) ^ mask;
    o.depth = saturate(uv.y * 0.5 + 0.1);
    return o;
}

#elif defined(EQ_PS_INTERFACE_ARRAY)
interface EqIOp { float4 Eval(float4 x, uint k); };
class EqCArr : EqIOp {
    float4 table[4];
    float4 Eval(float4 x, uint k) { return x + table[k & 3u]; }
};
class EqCZero : EqIOp {
    float4 Eval(float4 x, uint k) { return x * 0.5 + (float)k; }
};
EqIOp eqGOp;
cbuffer EqCB4 : register(b0) { EqCArr eqGArrInst; uint eqGK; };
float4 EqHelperSub(float4 v) {
    float4 r = v;
    [loop] for (uint i = 0; i < 3; ++i) r = sin(r) + 0.25;
    return r;
}
float4 eq_ps_interface_array(float4 col : COLOR0) : SV_Target0 {
    float4 a = eqGOp.Eval(col, eqGK);
    [branch] switch (eqGK & 1u) {
        case 0: a = EqHelperSub(a); break;
        default: a = EqHelperSub(a * 2.0); break;
    }
    return a;
}

#elif defined(EQ_VS51_INT_AND_ARRAYS)
struct EqC1Cb { float4 scale; uint4 mask; };
ConstantBuffer<EqC1Cb> eqC1Cb[2] : register(b0, space1);
StructuredBuffer<float4> eqC1Sb[2] : register(t0, space2);
struct EqC1VsIn {
    float4 pos : POSITION0;
    int4 iv : TEXCOORD0;
    uint2 uv : TEXCOORD1;
};
struct EqC1VsOut {
    float4 pos : SV_Position;
    nointerpolation int4 iv : TEXCOORD0;
    nointerpolation uint2 uv : TEXCOORD1;
    float4 val : COLOR0;
};
EqC1VsOut eq_vs51_int_and_arrays(EqC1VsIn i, uint vid : SV_VertexID, uint iid : SV_InstanceID) {
    EqC1VsOut o;
    uint idx = (vid + iid) & 1u;
    float4 s = eqC1Cb[NonUniformResourceIndex(idx)].scale;
    float4 d = eqC1Sb[NonUniformResourceIndex(idx)][vid & 3u];
    o.pos = i.pos + d * s;
    o.iv = i.iv + int4((int)vid, -(int)iid, 1, -2);
    o.uv = i.uv ^ eqC1Cb[NonUniformResourceIndex(idx)].mask.xy;
    o.val = d + s;
    return o;
}

#elif defined(EQ_GS_LINEADJ_VP_RT)
struct EqGsAdjIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct EqGsLineOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    uint vp : SV_ViewportArrayIndex;
    uint rt : SV_RenderTargetArrayIndex;
};
[maxvertexcount(4)]
void eq_gs_lineadj_vp_rt(lineadj EqGsAdjIn input[4], inout LineStream<EqGsLineOut> ls) {
    EqGsLineOut o;
    o.pos = input[0].pos + input[1].pos * 0.25;
    o.uv = input[2].uv;
    o.vp = 0u;
    o.rt = 1u;
    ls.Append(o);
    o.pos = input[3].pos;
    o.uv = input[0].uv + input[1].uv;
    o.vp = 1u;
    o.rt = 0u;
    ls.Append(o);
    ls.RestartStrip();
    o.pos = input[2].pos;
    o.uv = input[3].uv;
    o.vp = 0u;
    o.rt = 0u;
    ls.Append(o);
    o.pos = input[1].pos;
    o.uv = input[2].uv * 0.5;
    o.vp = 1u;
    o.rt = 1u;
    ls.Append(o);
    ls.RestartStrip();
}

#elif defined(EQ_GS_TRIADJ_POINTS)
struct EqGsTriAdjIn { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
struct EqGsPtOut { float4 pos : SV_Position; float4 col : COLOR0; };
[maxvertexcount(3)]
void eq_gs_triadj_points(triangleadj EqGsTriAdjIn input[6], inout PointStream<EqGsPtOut> ps) {
    EqGsPtOut o;
    [unroll] for (uint i = 0; i < 3; ++i) {
        o.pos = input[i * 2].pos + input[i * 2 + 1].pos * 0.5;
        o.col = float4(input[i * 2].uv, input[i * 2 + 1].uv);
        ps.Append(o);
    }
}

#elif defined(EQ_PS_MINPREC_MIX)
Texture2D<float4> eqMpTex : register(t0);
SamplerState eqMpSamp : register(s0);
cbuffer EqMpCb : register(b0) {
    min16float4 mfA;
    min16float4 mfB;
    min16int4 miA;
    min16uint4 muA;
    float4 fScale;
};
float4 eq_ps_minprec_mix(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target0 {
    min16float4 s = (min16float4)eqMpTex.Sample(eqMpSamp, uv);
    min16float4 l = (min16float4)eqMpTex.Load(int3(int2(p.xy) & 7, 0));
    min16float4 m = mad(mfA, s, mfB) + l;
    min16float d = dot(m.xyz, mfB.xyz);
    min16float2 sc;
    sincos(m.x, sc.x, sc.y);
    min16float4 q = m / (mfB + (min16float4)2.0);
    min16float4 sel = (miA > (min16int4)0) ? q : (m + min16float4(sc, d, 0.0));
    min16int4 iv = (miA * (min16int4)3) + min16int4(muA & (min16uint4)7);
    min16float2 dv = ddx(sel.xy) + ddy(sel.zw);
    return (float4)sel * fScale + float4((float4)iv) * 0.0625 + float4(dv, 0.0, 0.0);
}

#elif defined(EQ_CS_DOUBLES_ADV)
// Uses cbuffer constants for 2.0/1000.0 to avoid FXC 10.1's .zw IMMEDIATE64 quirk.
cbuffer EqDblAdvCb : register(b0) {
    double3 d3;
    double4 d4;
    double dArr[4];
    double dTwo;
    double dLim;
    uint dIdx;
};
RWStructuredBuffer<double4> eqDOut : register(u0);
RWStructuredBuffer<uint4> eqDConv : register(u1);
[numthreads(4, 1, 1)]
void eq_cs_doubles_adv(uint3 tid : SV_DispatchThreadID) {
    uint k = (dIdx + tid.x) & 3u;
    double x = dArr[k] + d3.x;
    double y = d3.y * d3.z + (double)tid.x;
    double q = x / (abs(y) + 1.5);
    double r = rcp(abs(d4.w) + dTwo);
    double f = fma(q, d4.x, r);
    double sel = (d4.y >= d4.z) ? (f + d4.x) : (q - r);
    int si = (int)clamp(sel, -dLim, dLim);
    uint ui = (uint)clamp(abs(sel), 0.0, dLim);
    double rt = (double)si + (double)ui;
    eqDOut[tid.x] = double4(q, r, f, sel + rt);
    eqDConv[tid.x] = uint4((uint)si, ui, (uint)dIdx, k);
}

#elif defined(EQ_CS_APPEND_CONSUME)
struct EqAcItem { float4 v; uint tag; };
cbuffer EqAcCb : register(b0) { uint mode; };
AppendStructuredBuffer<EqAcItem> eqAppBuf : register(u0);
ConsumeStructuredBuffer<EqAcItem> eqConBuf : register(u1);
RWStructuredBuffer<EqAcItem> eqCntBuf : register(u2);
RWStructuredBuffer<EqAcItem> eqDecBuf : register(u3);
[numthreads(4, 1, 1)]
void eq_cs_append_consume(uint3 tid : SV_DispatchThreadID) {
    if (all(tid == 0u)) {
        EqAcItem it = eqConBuf.Consume();
        it.v += 1.0;
        it.tag ^= mode;
        eqAppBuf.Append(it);
        uint c0 = eqCntBuf.IncrementCounter();
        uint c1 = eqDecBuf.DecrementCounter();
        eqCntBuf[0].v = it.v + float4(c0, c1, 0, 0);
        eqCntBuf[0].tag = it.tag + c0;
        eqDecBuf[0].tag = c1;
    }
}

#elif defined(EQ_CS_SM51_COUNTER_ARR)
struct EqAc51Item { float4 v; uint tag; };
cbuffer EqAc51Cb : register(b0) { uint mode; };
RWStructuredBuffer<EqAc51Item> eqCntArr[2] : register(u0, space1);
[numthreads(4, 1, 1)]
void eq_cs_sm51_counter_arr(uint3 tid : SV_DispatchThreadID) {
    if (all(tid == 0u)) {
        uint idx = mode & 1u;
        uint c = eqCntArr[NonUniformResourceIndex(idx)].IncrementCounter();
        eqCntArr[NonUniformResourceIndex(idx)][0].tag = c;
        eqCntArr[NonUniformResourceIndex(idx)][0].v = float4(c, 1, idx, 2);
    }
}

#elif defined(EQ_CS_NESTED_SB)
struct EqInner {
    row_major float3x4 xform;
    bool enabled;
    double weight;
};
struct EqOuter {
    float4 p;
    EqInner inner;
    uint flags;
};
StructuredBuffer<EqOuter> eqNestedIn : register(t0);
RWStructuredBuffer<float4> eqNestedOut : register(u0);
cbuffer EqNestedCb : register(b0) { uint baseIdx; };
[numthreads(4, 1, 1)]
void eq_cs_nested_sb(uint3 tid : SV_DispatchThreadID) {
    EqOuter o = eqNestedIn[baseIdx + tid.x];
    float3 t = mul(o.inner.xform, o.p);
    float w = o.inner.enabled ? (float)o.inner.weight : -1.0;
    eqNestedOut[tid.x] = float4(t, w + (float)o.flags);
}

#elif defined(EQ_CS_MULTI_X_AND_SUB)
cbuffer EqMultiXCb : register(b0) { uint k0; uint k1; float bias; };
RWStructuredBuffer<float4> eqMxOut : register(u0);
float4 EqSubWithX(uint a, float b) {
    float fa[4] = { 1.5, 2.5, 3.5, 4.5 };
    uint ia[4] = { 1u, 2u, 3u, 4u };
    fa[a & 3u] += b;
    ia[(a + 1u) & 3u] = a + 5u;
    return float4(fa[(a + 2u) & 3u], (float)ia[a & 3u], (float)ia[(a + 1u) & 3u], fa[a & 3u]);
}
[numthreads(4, 1, 1)]
void eq_cs_multi_x_and_sub(uint3 tid : SV_DispatchThreadID) {
    float fa[4] = { 0.5, 1.5, 2.5, 3.5 };
    uint ia[4] = { 2u, 3u, 4u, 5u };
    uint i0 = (k0 + tid.x) & 3u;
    uint i1 = (k1 + tid.x) & 3u;
    fa[i0] = bias + (float)tid.x;
    ia[i1] = i0 + 7u;
    float4 s;
    [call] switch (i0 & 1u) {
        case 0: s = EqSubWithX(i0, fa[i1]); break;
        default: s = EqSubWithX(i1, fa[i0]); break;
    }
    eqMxOut[tid.x] = s + float4(fa[(i0 + 1u) & 3u], (float)ia[(i1 + 2u) & 3u], (float)ia[i1], fa[i0]);
}

#elif defined(EQ_HS_INT_X0)
struct EqHsXIn { float4 pos : POSITION0; uint id : TEXCOORD0; };
struct EqHsXOut { float4 pos : POSITION0; uint id : TEXCOORD0; };
struct EqHsXPatch { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; uint tag : TAG0; };
EqHsXPatch EqHsXPC(InputPatch<EqHsXIn, 3> ip, OutputPatch<EqHsXOut, 3> op) {
    EqHsXPatch o;
    uint arr[3] = { 1u, 2u, 3u };
    arr[op[0].id % 3u] = op[1].id + 4u;
    [unroll] for (uint i = 0; i < 3; ++i) o.edges[i] = max(1.0, (float)arr[i]);
    o.inside = max(1.0, (float)arr[op[2].id % 3u]);
    o.tag = arr[0] ^ arr[1] ^ arr[2];
    return o;
}
[domain("tri")]
[partitioning("integer")]
[outputtopology("triangle_cw")]
[outputcontrolpoints(3)]
[patchconstantfunc("EqHsXPC")]
EqHsXOut eq_hs_int_x0(InputPatch<EqHsXIn, 3> ip, uint id : SV_OutputControlPointID) {
    EqHsXOut o;
    uint arr[3] = { 1u, 2u, 3u };
    arr[id] = ip[id].id + 1u;
    o.pos = ip[id].pos + float4((float)arr[(id + 1u) % 3u], 0, 0, 0);
    o.id = arr[id];
    return o;
}

#elif defined(EQ_PS_UINT_F16_TARGET)
void eq_ps_uint_f16_target(float4 pos : SV_Position, float2 uv : TEXCOORD0,
                           out float4 c0 : SV_Target0, out uint2 c1 : SV_Target1, out int2 c2 : SV_Target2)
{
    c0 = float4(uv.x, uv.y, pos.z, 1.0);
    uint h0 = f32tof16(uv.x * 0.5 + 0.125);
    uint h1 = f32tof16(uv.y * 0.25);
    c1 = uint2(h0, h1 | (asuint(pos.x) & 0xFFFF0000u));
    c2 = int2((int)h0, -(int)h1);
}

#elif defined(EQ_PS_40_TEX_MRT_DEPTH)
Texture2D<float4> eq40Tex : register(t0);
SamplerState eq40Samp : register(s0);
SamplerComparisonState eq40Cmp : register(s1);
cbuffer Eq40PsCb : register(b0) {
    float4 eq40Params;
    float eq40CmpRef;
};
struct Eq40PsOut {
    float4 c0 : SV_Target0;
    float4 c1 : SV_Target1;
    float depth : SV_Depth;
};
Eq40PsOut eq_ps_40_tex_mrt_depth(float4 pos : SV_Position, float2 uv : TEXCOORD0, bool isFront : SV_IsFrontFace) {
    Eq40PsOut o;
    if (uv.x < 0.02) discard;
    uint w, h, levels;
    eq40Tex.GetDimensions(0, w, h, levels);
    float4 s0 = eq40Tex.Sample(eq40Samp, uv);
    float4 s1 = eq40Tex.SampleBias(eq40Samp, uv, eq40Params.x);
    float4 s2 = eq40Tex.SampleLevel(eq40Samp, uv, 0.0);
    float4 s3 = eq40Tex.SampleGrad(eq40Samp, uv, ddx(uv), ddy(uv));
    float cmp = eq40Tex.SampleCmpLevelZero(eq40Cmp, uv, eq40CmpRef);
    float4 ld = eq40Tex.Load(int3(int2(pos.xy) & 7, 0));
    float3 d = ddx(s0.xyz) + ddy(s1.xyz);
    o.c0 = (s0 + s2) * 0.5 + ld * (isFront ? 1.0 : 0.5);
    o.c1 = float4(d, cmp + (float)w * 0.001 + (float)h * 0.001) + s3 * 0.25;
    o.depth = saturate(uv.y * 0.5 + 0.25);
    return o;
}

#elif defined(EQ_VS_40_INT_SKIN_CLIP)
cbuffer Eq40VsCb : register(b0) {
    float4 eq40Rows[4];
    float4 eq40Plane;
    uint eq40Mask;
};
struct Eq40VsIn {
    float3 pos : POSITION0;
    uint4 idx : BLENDINDICES0;
    float2 uv : TEXCOORD0;
    uint vid : SV_VertexID;
    uint iid : SV_InstanceID;
};
struct Eq40VsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    uint tag : TEXCOORD1;
    float clip : SV_ClipDistance0;
    float cull : SV_CullDistance0;
};
Eq40VsOut eq_vs_40_int_skin_clip(Eq40VsIn i) {
    Eq40VsOut o;
    uint k = (i.idx.x + i.vid + i.iid) & 3u;
    float4 row = eq40Rows[k];
    float4 wp = float4(i.pos, 1.0) + row * 0.25;
    o.pos = wp;
    o.uv = i.uv + float2((float)(i.vid & 3u), (float)(i.iid & 3u)) * 0.125;
    o.tag = ((i.idx.y << 2u) | (i.idx.z & 3u)) ^ eq40Mask ^ (i.vid + i.iid * 7u);
    o.clip = dot(wp, eq40Plane);
    o.cull = dot(wp, -eq40Plane) + 2.0;
    return o;
}

#elif defined(EQ_PS_41_MSAA_GATHER_COV)
Texture2DMS<float4, 4> eq41Ms : register(t0);
Texture2D<float4> eq41Tex : register(t1);
SamplerState eq41Samp : register(s0);
struct Eq41PsOut {
    float4 col : SV_Target0;
    uint cov : SV_Coverage;
};
Eq41PsOut eq_ps_41_msaa_gather_cov(float4 pos : SV_Position, float2 uv : TEXCOORD0, uint si : SV_SampleIndex) {
    Eq41PsOut o;
    int2 px = int2(pos.xy) & 7;
    float4 ms = eq41Ms.Load(px, si & 3u);
    float2 sp = eq41Ms.GetSamplePosition(si & 3u);
    float4 gt = eq41Tex.Gather(eq41Samp, uv);
    float lod = eq41Tex.CalculateLevelOfDetail(eq41Samp, uv);
    o.col = ms + gt * 0.25 + float4(sp, lod, 0.0);
    o.cov = (1u << (si & 3u)) | 0x2u;
    return o;
}

#elif defined(EQ_VS_41_PACKED_FLOW)
cbuffer Eq41VsCb : register(b0) {
    float4 eq41A;
    float4 eq41B;
    uint eq41Sel;
};
struct Eq41VsOut {
    float4 pos : SV_Position;
    float4 val : TEXCOORD0;
    int code : TEXCOORD1;
};
Eq41VsOut eq_vs_41_packed_flow(float3 p : POSITION0, float2 uv : TEXCOORD0, int k : TEXCOORD1) {
    Eq41VsOut o;
    float3 acc = normalize(p + float3(0.0, 0.0, 1.0));
    [loop] for (uint i = 0; i < (eq41Sel & 3u) + 1u; ++i) {
        acc = lerp(acc, eq41A.xyz, 0.25) + float3(abs(uv.x), 0.0, (float)i * 0.125);
    }
    int code = k;
    [call] switch (eq41Sel & 3u) {
        case 0: code = (k + 3) * 2; break;
        case 1: code = (k - 1) ^ 5; break;
        case 2: code = (k << 1) + 7; break;
        default: code = -k; break;
    }
    o.pos = float4(acc + eq41B.xyz * 0.1, 1.0);
    o.val = float4(acc, eq41A.w);
    o.code = code;
    return o;
}

#elif defined(EQ_GS_41_ADJ_RT)
struct Eq41GsIn {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
};
struct Eq41GsOut {
    float4 pos : SV_Position;
    float2 uv : TEXCOORD0;
    uint rt : SV_RenderTargetArrayIndex;
    uint vp : SV_ViewportArrayIndex;
};
[maxvertexcount(4)]
void eq_gs_41_adj_rt(lineadj Eq41GsIn inp[4], uint primId : SV_PrimitiveID, inout TriangleStream<Eq41GsOut> stream) {
    uint baseRt = primId & 1u;
    uint baseVp = (primId >> 1u) & 1u;
    [unroll] for (uint i = 0; i < 3; ++i) {
        Eq41GsOut o;
        o.pos = (inp[i].pos + inp[3].pos * 0.125);
        o.uv = inp[i].uv + float2((float)i * 0.1, 0.0);
        o.rt = baseRt;
        o.vp = baseVp;
        stream.Append(o);
    }
    stream.RestartStrip();
    if ((primId & 1u) != 0u) {
        Eq41GsOut o;
        o.pos = inp[1].pos;
        o.uv = inp[2].uv;
        o.rt = baseRt;
        o.vp = baseVp;
        stream.Append(o);
        stream.RestartStrip();
    }
}

#elif defined(EQ_CS_40_RAW_TGSM)
ByteAddressBuffer eq40RawIn : register(t0);
RWByteAddressBuffer eq40RawOut : register(u0);
groupshared uint eq40Shared[4];
[numthreads(4, 1, 1)]
void eq_cs_40_raw_tgsm(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint v = eq40RawIn.Load(tid.x * 4u);
    eq40Shared[gi] = v ^ (tid.x * 17u + 3u);
    GroupMemoryBarrierWithGroupSync();
    uint partner = eq40Shared[(gi + 1u) & 3u];
    eq40RawOut.Store(tid.x * 4u, eq40Shared[gi] + partner);
}

#elif defined(EQ_CS_41_STRUCT_TGSM)
struct Eq41Item { float4 v; uint k; };
StructuredBuffer<Eq41Item> eq41SbIn : register(t0);
RWStructuredBuffer<Eq41Item> eq41SbOut : register(u0);
groupshared Eq41Item eq41Shared[4];
[numthreads(4, 1, 1)]
void eq_cs_41_struct_tgsm(uint3 tid : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    Eq41Item it = eq41SbIn[tid.x];
    it.v = it.v * 1.5 + float4((float)tid.x, (float)gi, 0.25, 0.0);
    it.k = it.k + (gi * 3u + 1u);
    eq41Shared[gi] = it;
    GroupMemoryBarrierWithGroupSync();
    Eq41Item nb = eq41Shared[(gi + 2u) & 3u];
    Eq41Item res;
    res.v = eq41Shared[gi].v + nb.v * 0.5;
    res.k = eq41Shared[gi].k ^ nb.k;
    eq41SbOut[tid.x] = res;
}

#elif defined(EQ_CS_UAV_RESINFO)
RWTexture1D<float4> eqRiTex1D : register(u0);
RWTexture2D<float4> eqRiTex2D : register(u1);
RWTexture2DArray<float4> eqRiTex2DArr : register(u2);
RWTexture3D<float4> eqRiTex3D : register(u3);
RWStructuredBuffer<uint4> eqRiOutU : register(u4);
RWStructuredBuffer<float4> eqRiOutF : register(u5);
[numthreads(4, 1, 1)]
void eq_cs_uav_resinfo(uint3 tid : SV_DispatchThreadID) {
    uint w1 = 0u, w2 = 0u, h2 = 0u, w2a = 0u, h2a = 0u, e2a = 0u, w3 = 0u, h3 = 0u, d3 = 0u;
    eqRiTex1D.GetDimensions(w1);
    eqRiTex2D.GetDimensions(w2, h2);
    eqRiTex2DArr.GetDimensions(w2a, h2a, e2a);
    eqRiTex3D.GetDimensions(w3, h3, d3);
    float fw1 = 0.0, fw2 = 0.0, fh2 = 0.0, fw2a = 0.0, fh2a = 0.0, fe2a = 0.0, fw3 = 0.0, fh3 = 0.0, fd3 = 0.0;
    eqRiTex1D.GetDimensions(fw1);
    eqRiTex2D.GetDimensions(fw2, fh2);
    eqRiTex2DArr.GetDimensions(fw2a, fh2a, fe2a);
    eqRiTex3D.GetDimensions(fw3, fh3, fd3);
    eqRiOutU[tid.x] = uint4(w1 + w2, h2 + w2a, h2a + e2a, w3 + h3 + d3);
    eqRiOutF[tid.x] = float4(fw1 + fw2, fh2 + fw2a, fh2a + fe2a, fw3 + fh3 + fd3);
}

#elif defined(EQ_CS_DOUBLE2_DMOVC)
cbuffer EqD2Cb : register(b0) {
    double2 d2a;
    double2 d2b;
    uint2 d2cond;
    float2 d2f;
    int2 d2si;
    uint2 d2ui;
};
RWStructuredBuffer<double2> eqD2OutD : register(u0);
RWStructuredBuffer<uint2> eqD2OutU : register(u1);
[numthreads(4, 1, 1)]
void eq_cs_double2_dmovc(uint3 tid : SV_DispatchThreadID) {
    uint2 c0 = uint2(0u, 1u) ^ ((d2cond + tid.x) & 1u);
    uint2 c1 = uint2(1u, 0u) ^ ((d2cond + tid.x) & 1u);
    double2 r0 = (c0 != 0u) ? d2a : d2b;
    double2 r1 = (c1 != 0u) ? d2a : d2b;
    double2 fd = (double2)d2f;
    double2 sd = (double2)d2si;
    double2 ud = (double2)d2ui;
    bool2 cmp = (r0 == r1);
    eqD2OutD[tid.x] = r0 + r1 + fd + sd + ud;
    eqD2OutU[tid.x] = uint2(cmp.x ? 1u : 0u, cmp.y ? 2u : 0u);
}

#elif defined(EQ_CS_BITFIELD_AND_VEC_SHIFT)
cbuffer EqBfCb : register(b0) {
    int4 bfS;
    uint4 bfU;
};
RWStructuredBuffer<uint4> eqBfOut : register(u0);
[numthreads(8, 1, 1)]
void eq_cs_bitfield_and_vec_shift(uint3 tid : SV_DispatchThreadID) {
    int2 sVec = int2(bfS.x - (int)tid.x * 1021 - 50000,
                     bfS.y - (int)tid.x * 773 - 100000);
    uint2 shVec = uint2((bfU.x + tid.x) & 15u,
                        (bfU.y + tid.x * 3u) & 15u);
    int2 sar2 = sVec >> shVec;

    uint3 uVec = uint3(bfU.x ^ tid.x,
                       bfU.y + tid.x * 7u,
                       bfU.z ^ (tid.x * 0x10101u));
    uint3 ushr3 = uVec >> uint3(4u, 11u, 23u);

    uint u0 = bfU.x ^ (tid.x * 0x04030201u);
    uint u1 = bfU.y + (tid.x * 0x0105090du);
    uint ub0 = u0 & 0xffu;
    uint ub1 = (u0 >> 6u) & 0xffu;
    uint ub2 = u0 >> 20u;
    int ib0 = ((int)(u0 << 20u)) >> 24u;
    int ib1 = ((int)u0) >> 22u;
    uint b0 = (u0 & ~0xffu) | (u1 & 0xffu);
    uint b1 = (u0 & ~0xff00u) | ((u1 << 8u) & 0xff00u);
    uint b2 = (u0 & 0x00ffffffu) | (u1 << 24u);

    uint2 fbuIn = uint2((tid.x == 0u) ? 0u : ((tid.x == 1u) ? 1u : u0),
                        (tid.x == 2u) ? 0x80000000u : u1);
    int2 fbsIn = int2((tid.x == 0u) ? 0 : ((tid.x == 1u) ? -1 : sVec.x),
                      (tid.x == 2u) ? -2147483647 : sVec.y);
    int2 fbu = firstbithigh(fbuIn);
    int2 fbs = firstbithigh(fbsIn);

    uint base = tid.x * 2u;
    eqBfOut[base + 0u] = uint4(asuint(sar2.x) ^ ushr3.x,
                               asuint(sar2.y) ^ ushr3.y,
                               ushr3.z ^ ub0 ^ ub1 ^ ub2,
                               asuint(ib0 ^ ib1));
    eqBfOut[base + 1u] = uint4(b0, b1 ^ b2,
                               asuint(fbu.x ^ fbu.y),
                               asuint(fbs.x ^ fbs.y));
}

#elif defined(EQ_PS_SDBG_DEBUG_INFO)
cbuffer EqDbgCb : register(b0) {
    float4 dbgScale;
    float4 dbgBias;
};

float3 HelperScale(float3 v, float3 s) {
    float3 r = v * s;
    return r / (1.0 + abs(r) * 0.25);
}

float3 HelperTint(float3 v, float3 t) {
    float luma = dot(v, float3(0.2126, 0.7152, 0.0722));
    return lerp(float3(luma, luma, luma), v, t.x) + t * 0.125;
}

float4 eq_ps_sdbg_debug_info(float4 pos : SV_Position, float4 uv : TEXCOORD0) : SV_Target0 {
    float3 base = uv.xyz + pos.xyz * 0.01;
    float3 scaled = HelperScale(base, dbgScale.xyz);
    float3 tinted = HelperTint(scaled, dbgBias.xyz);
    return float4(tinted, saturate(dbgScale.w + uv.w * 0.5));
}

#elif defined(EQ_CS_BARRIERS)
RWStructuredBuffer<uint> eqBarOut : register(u0);
groupshared uint eqBarShared[4];
[numthreads(4, 1, 1)]
void eq_cs_barriers(uint gi : SV_GroupIndex) {
    eqBarShared[gi] = gi + 1u;
    GroupMemoryBarrier();
    eqBarOut[gi] = eqBarShared[(gi + 1u) & 3u];
    GroupMemoryBarrierWithGroupSync();
    eqBarShared[gi] = eqBarOut[(gi + 2u) & 3u];
    DeviceMemoryBarrier();
    eqBarOut[gi + 4u] = eqBarShared[gi];
    DeviceMemoryBarrierWithGroupSync();
    eqBarShared[gi] = eqBarOut[(gi + 3u) & 3u];
    AllMemoryBarrier();
    eqBarOut[gi + 8u] = eqBarShared[(gi + 1u) & 3u];
    AllMemoryBarrierWithGroupSync();
    eqBarOut[gi + 12u] = eqBarShared[(gi + 2u) & 3u];
}
#endif
