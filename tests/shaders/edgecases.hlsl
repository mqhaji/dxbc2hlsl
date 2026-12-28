#if defined(MULTISTREAM_GS)
struct MSVSOut { float4 pos : SV_Position; uint id : TEXCOORD0; };
struct MSStream0 { float4 pos : SV_Position; };
struct MSStream1 { float val : TEXCOORD0; };
[maxvertexcount(4)]
void multiStreamGS(point MSVSOut input[1], inout PointStream<MSStream0> s0, inout PointStream<MSStream1> s1)
{
    MSStream0 v0; v0.pos = input[0].pos;
    s0.Append(v0);
    s0.RestartStrip();
    MSStream1 v1; v1.val = (float)input[0].id;
    s1.Append(v1);
    s1.RestartStrip();
}
#elif defined(ROV_TEST)
RasterizerOrderedTexture2D<float4> roTex : register(u0);
RasterizerOrderedBuffer<uint> roBuf : register(u1);
RasterizerOrderedByteAddressBuffer roRaw : register(u2);
struct RovElem { uint x; };
RasterizerOrderedStructuredBuffer<RovElem> roStruct : register(u3);
void rovTest(float4 pos : SV_Position, uint inner : SV_InnerCoverage, out float4 o : SV_Target0, out uint sref : SV_StencilRef)
{
    int2 p = (int2)pos.xy;
    float4 v = roTex[p];
    roTex[p] = v + 1.0;
    roBuf[0] = inner;
    roRaw.Store(0, inner);
    roStruct[0].x = inner;
    o = v;
    sref = inner;
}
#elif defined(UNBOUNDED_TABLE)
struct UnbParam { float4 color; };
Texture2D<float4> unbTex[] : register(t0, space2);
SamplerState unbSamp[] : register(s0, space2);
ConstantBuffer<UnbParam> unbCbs[] : register(b0, space2);
float4 unboundedTable(float2 uv : TEXCOORD0, uint idx : TEXCOORD1) : SV_Target0
{
    return unbTex[NonUniformResourceIndex(idx)].Sample(unbSamp[NonUniformResourceIndex(idx)], uv) * unbCbs[NonUniformResourceIndex(idx)].color;
}
#elif defined(MODEL51)
struct Params
{
    float4 tint;
};

ConstantBuffer<Params> param[3] : register(b2, space1);
Texture2D tex[8] : register(t5, space2);
SamplerState samp : register(s2, space3);

float4 table(float2 uv : TEXCOORD0) : SV_Target
{
    return param[1].tint * tex[NonUniformResourceIndex((uint)uv.x)].Sample(samp, uv);
}

RWBuffer<float2> magnitudes : register(u0);
cbuffer MagnitudeInputs : register(b0)
{
    float4 values;
};

[numthreads(1, 1, 1)]
void minPrecisionAbs()
{
    min16float4 v = (min16float4)values + 1;
    magnitudes[0] = max(abs(v.zw), abs(v.xy));
}
#else
cbuffer Camera : register(b2)
{
    float fovy : packoffset(c12.w);
};

cbuffer GFD_VSCONST_TOON_OUTLINE : register(b7)
{
    float outlineThickness;
    float outlineThinMax;
    float2 outlineThinFade;
};

float2 outline(float4 v : TEXCOORD0) : SV_Target
{
    return mad(v.ww, fovy, -float2(outlineThinFade.x, outlineThinMax));
}

float2 mask(float4 v : TEXCOORD0) : SV_Target
{
    return v.x > v.y ? float2(0.5, 0.25) : 0;
}

float4 packed(float4 position : POSITION, out float fog : TEXCOORD1, out centroid float3 rgb : COLOR0,
              out float2 uv : TEXCOORD2, out float2 uv2 : TEXCOORD3) : SV_Position
{
    fog = position.w;
    rgb = position.xyz;
    uv = position.xy;
    uv2 = position.zw;
    return position;
}

float4 split(float4 position : POSITION, out float3 uv : TEXCOORD0, out nointerpolation float a : TEXCOORD1,
             out nointerpolation uint b : TEXCOORD2, out float4 color : COLOR0) : SV_Position
{
    uv = position.xyz;
    a = position.w;
    b = asuint(position.x);
    color = position.wxyz;
    return position;
}

cbuffer View : register(b0)
{
    float4x4 ScreenToWorldMatrix : packoffset(c0);
    bool bDecompressSceneColor : packoffset(c4);
    float3 ColorScale : packoffset(c4.y);
    float4 OverlayColor : packoffset(c5);
    float InverseGamma : packoffset(c6);
};

float4 colorScalePS(float4 pos : TEXCOORD0) : SV_Target
{
    float4 color = mul(ScreenToWorldMatrix, pos) * OverlayColor;
    if (bDecompressSceneColor)
        color.rgb = pow(abs(color.rgb), InverseGamma);
    return float4(color.rgb * ColorScale, color.a);
}

float4 packedPS(float2 a : TEXCOORD0, float2 b : TEXCOORD1, float scale : TEXCOORD2, float3 rgb : TEXCOORD3) : SV_Target
{
    return float4(a.yx, b.xy) * float4(rgb, scale);
}

#ifdef LEGACY_SAMPLER
sampler2D legacy : register(s1);
Texture2D shadowMap : register(t2);
SamplerComparisonState legacy_s : register(s3);

float4 combinedSampler(float2 uv : TEXCOORD0) : SV_Target
{
    return tex2D(legacy, uv) + shadowMap.SampleCmpLevelZero(legacy_s, uv, 0.3);
}
#endif

float indexedMin(float4 value : TEXCOORD0) : SV_Target
{
    float distances[4];
    [loop] for (int i = 0; i < 4; ++i)
        distances[i] = abs(value[i] - value.w);
    return min(min(distances[0], distances[1]), min(distances[2], distances[3]));
}

uint4 bits(nointerpolation int4 v : TEXCOORD0, float2 uv : TEXCOORD1) : SV_Target
{
    int4 high = v >> 3;
    uint4 low = (asuint(v) & 31u) | (asuint(v.wzyx) << 5);
    return uv.x < uv.y ? 0u : low ^ asuint(high);
}

RWByteAddressBuffer flags : register(u0);
cbuffer Counts : register(b1)
{
    uint count;
};
groupshared uint words[64];

[numthreads(64, 1, 1)]
void wordcopy(uint index : SV_GroupIndex)
{
    uint word = 0;
    [branch] if (index < count)
        word = flags.Load(index * 4) ^ 3;
    words[index] = word;
    GroupMemoryBarrierWithGroupSync();
    uint sum = (words[0] & 4) ? 1 : 0;
    [loop] for (uint i = 1; i < count; ++i)
        sum += countbits(words[i]);
    flags.Store(256 + index * 4, sum);
}

RWTexture3D<float4> lutOut : register(u1);
cbuffer CleanParams : register(b2)
{
    uint cleanFlags;
    float3 cleanTint;
};

float4 cleanBranch(float4 v : TEXCOORD0) : SV_Target
{
    float3 c = v.xyz * 0.03125;
    [branch] if (cleanFlags & 1u)
    {
        float3 lo = c * 12.92;
        float3 hi = 1.055 * pow(abs(c), 0.41666666) - 0.055;
        c = c <= 0.0031308 ? lo : hi;
    }
    return float4(c * cleanTint, 1.0);
}

[numthreads(4, 4, 1)]
void cleanThreadId(uint3 tid : SV_DispatchThreadID)
{
    float3 val = tid * 0.03125;
    [branch] if (cleanFlags != 0u)
    {
        int idx = (int)(val.x * 3.0);
        static const float kTable[4] = { 0.1, 0.25, 0.5, 0.9 };
        val.x = kTable[idx];
    }
    lutOut[tid] = float4(val, 1.0);
}

cbuffer MsadParams : register(b3)
{
    uint msadRef;
    uint2 msadSrc;
    uint4 msadAcc;
};
RWStructuredBuffer<uint4> msadOut : register(u2);

[numthreads(1, 1, 1)]
void msadTest(uint3 tid : SV_DispatchThreadID)
{
    msadOut[tid.x] = msad4(msadRef, msadSrc, msadAcc);
}

#if defined(DOUBLE_TEST)
cbuffer DoubleParams : register(b4)
{
    double dblA;
    double dblB;
    double2 dblC;
    uint2 dblBits;
    int dblInt;
    uint dblUint;
};
RWStructuredBuffer<double2> dblOut : register(u3);
RWStructuredBuffer<uint4> dblIntOut : register(u4);

[numthreads(1, 1, 1)]
void doubleTest()
{
    double x = dblA + dblB;
    double y = x * dblA;
    double z = fma(x, dblB, y);
    double w = x / dblB;
    double r = rcp(dblA);
    double mn = min(x, y);
    double mx = max(x, y);
    double dfromf = (double)asfloat(dblUint);
    double dfromi = (double)dblInt;
    double dfromu = (double)dblUint;
    double dfromb = asdouble(dblBits.x, dblBits.y);
    double sel = (x < y) ? z : ((x >= w) ? mn : ((x == mx) ? r : ((x != dfromb) ? dfromf : (dfromi + dfromu))));
    dblOut[0] = double2(sel, dfromb);
    dblIntOut[0] = uint4((uint)(int)sel, (uint)w, (uint)asfloat((float)sel), asuint((float)r));
}
#endif

#if defined(TILED_STATUS_TEST)
Texture2D<float4> tiledTex : register(t3);
Texture2DMS<float4, 4> tiledMs : register(t4);
ByteAddressBuffer tiledRaw : register(t5);
struct TiledEntry { uint val; };
StructuredBuffer<TiledEntry> tiledStruct : register(t6);
RWTexture2D<float4> tiledRwt : register(u5);
SamplerState tiledSamp : register(s2);
SamplerComparisonState tiledCmpSamp : register(s3);

float4 tiledStatusTest(float2 uv : TEXCOORD0, int2 off : TEXCOORD1) : SV_Target0
{
    uint s, t;
    float4 acc = tiledTex.Sample(tiledSamp, uv, int2(0, 0), 0.5, s); t = s;
    acc += tiledTex.SampleBias(tiledSamp, uv, 1.0, int2(0, 0), 0.5, s); t &= s;
    acc += tiledTex.SampleGrad(tiledSamp, uv, float2(1, 0), float2(0, 1), int2(0, 0), 0.5, s); t &= s;
    acc += tiledTex.SampleLevel(tiledSamp, uv, 0.0, int2(0, 0), s); t &= s;
    acc += tiledTex.SampleCmp(tiledCmpSamp, uv, 0.5, int2(0, 0), 0.5, s); t &= s;
    acc += tiledTex.SampleCmpLevelZero(tiledCmpSamp, uv, 0.5, int2(0, 0), s); t &= s;
    acc += tiledTex.GatherRed(tiledSamp, uv, int2(0, 0), s); t &= s;
    acc += tiledTex.GatherCmpRed(tiledCmpSamp, uv, 0.5, int2(0, 0), s); t &= s;
    acc += tiledTex.GatherRed(tiledSamp, uv, off, s); t &= s;
    acc += tiledTex.GatherCmpRed(tiledCmpSamp, uv, 0.5, off, s); t &= s;
    acc += tiledTex.Load(int3(0, 0, 0), int2(0, 0), s); t &= s;
    acc += tiledMs.Load(int2(0, 0), 0, int2(0, 0), s); t &= s;
    acc += tiledRwt.Load(int2(0, 0), s); t &= s;
    uint e = tiledRaw.Load(0, s); t &= s;
    uint f = tiledStruct.Load(0, s).val; t &= s;
    return CheckAccessFullyMapped(t) ? (acc + (float)(e + f)) : 0;
}
#endif
#endif
