# dxbc2hlsl Design Blueprint

## Goal
A fast, sub-millisecond, zero-dependency C++20 **DXBC (SM 4.0–5.1) → HLSL** static library and multi-threaded CLI achieving **strict 1:1 FXC `/O3` runtime equivalence in ALL modes** (`Mode::Exact` and `Mode::Readable`) — verified on both **WARP** (172/172 deterministic gold oracle) and **RTX 5080**, plus real AAA game shader corpora (`DSDC`, `AFOP`, `MGSV`) — while generating clean, cast-minimal HLSL.

## 4-Stage Pipeline & Module Map

```
DXBC bytes (std::span<const uint8_t>)
  ├─ 1. src/dxbc/     Binary container, reflection, and SHDR/SHEX token decoder
  ├─ 2. src/analysis/ Unified resource layout, signature packing, and typed register inference
  ├─ 3. src/emit/     Single-pass typed lowering into a pre-allocated HLSL buffer
  └─ 4. src/cli/      Multi-threaded CLI (-j, -o, --validate, --mode exact|readable)
```

### Stage 1: `src/dxbc/`
- `container.h/.cpp` — Zero-copy DXBC header & chunk reader (`SHDR`, `SHEX`, `RDEF`, `ISGN`/`ISG1`, `OSGN`/`OSG1`/`OSG5`, `PCSG`/`PSG1`, `STAT`, `IFCE`, `SPDB`/`SDBG`).
- `tokens.h` — D3D10/11 SM 4.0–5.1 binary token enums, opcode tables, and bitfield helpers.
- `rdef.cpp` — Parses `RDEF` constant buffers, nested structs, resource bindings, and interfaces/classes.
- `decoder.cpp` — Decodes `SHDR`/`SHEX` binary token streams into flat `DecodedShader` (`std::vector<Phase>` of declarations + instructions with typed operands). No `D3DDisassemble` and no text parsing.

### Stage 2: `src/analysis/`
- `resources.cpp` — Unifies reflected (`RDEF`) and stripped (`SHEX`-only) resource/cbuffer/struct layouts, including SM 5.1 register spaces and bounded/unbounded arrays.
- `signatures.cpp` — Shared register packing solver for VS/PS/GS/HS/DS/`PCSG` (interpolation modes, multi-stream GS, HS control-point / fork / join phases).
- `types.cpp` — **Live-range / def-use typed inference** (`Float32`, `Uint32`, `Sint32`, `Bool`, `Min16Float`, `Min16Int`, `Min16Uint`) per register lane across `rN.c`, `xN`, and `oN` upfront across all shader stages and phases. **Key anti-cast-spam design**: when a single DXBC register lane `rN.c` is overwritten and used as `float` in one live range and as `uint`/`int` in another, split them into **separate typed live ranges** (separate `float` vs `uint` storage) instead of forcing one global `uint` lane (`r5_u.w`) across the whole shader!

### Stage 3: `src/emit/`
- `writer.h/.cpp` — Single pre-allocated `std::string` output buffer + the central typed operand layer:
  - `readOperand(op, ExpectedType)`
  - `writeOperand(dst, rhs, ValueType)`
  - `coerce(expr, from, to)`
- `decls.cpp` — Emits structs, cbuffers, SRVs/UAVs/samplers, interfaces/classes, TGSM, and entry signatures.
- `ops_alu.cpp` — Float, int, uint, bit ops, conversions, `min16*`, and 64-bit double ops.
- `ops_tex.cpp` — `Sample*`, `Load`, `Gather*`, `ResInfo`, `SampleInfo`, `SamplePos`, `LOD`, `Eval*`, and tiled status (`CheckAccessFullyMapped`).
- `ops_mem.cpp` — Raw/structured/typed buffers, UAVs, counters, Append/Consume, TGSM, `atomic_*`/`imm_atomic_*`, `sync`.
- `ops_flow.cpp` — `if`/`else`/`endif`, `loop`/`endloop`/`break`/`continue`, `switch`/`case`/`default`, `call`/`callc`/`label`, `fcall`, `discard`, `ret`/`retc`, GS `emit`/`cut`.
- `emitter.cpp` — Orchestrates header, helper macros (only when needed), declarations, subroutine promotion, and phase emission.

### Stage 4: `src/cli/` & `tests/`
- `src/cli/main.cpp` — Single-file or directory batch CLI (`-j N`, `-o`, `--validate`, `--mode exact|readable`).
- `tests/` — Ported 172-test `warp_verify.cpp` + `equivalence.hlsl` + `edgecases.hlsl` + `roundtrip.hlsl` + `asm_edge_ops.asm` + `roundtrip.ps1`.

## Why Typed Register-Level Lowering First (No Heavy SSA Upfront)?
- DXBC already has structured control flow (`if`/`loop`/`switch`/`call`/`label`).
- Linear typed lowering with live-range lane splitting is fastest to execute, simplest to debug, avoids cast spam naturally, and achieves the most reliable **1:1** FXC `/O3` recompilation.
- **1:1 equivalence is mandatory in every mode**: once `Mode::Exact` passes 172/172 on WARP and the real-world AAA corpora, `Mode::Readable` (expression folding, dead-temp elimination, `cmp+movc` cleanup, `SPDB` names) layers cleanly on top and MUST still pass the exact same **172/172 `EXACT`** WARP oracle (`--max-ulp 0 --refactor-ulp 0`) and RTX 5080 checks.

---

## Anti-Cast-Spam Rules (Solve Structurally, Not Cosmetically)
The old fork spammed casts like `r5_u.w = asuint((float)(asfloat(r5_u.w) * ...))` and `{ float4 _w = ...; r5_u.w = asuint(_w.w); }` because it forced whole register lanes to `uint` globally and didn't track expression types. Avoid this by design:

1. **Per-lane live-range splitting (`types.cpp`)**: Give `float` and `uint`/`int` live ranges that reuse the same DXBC register lane `rN.c` separate typed variables (with minimal bit-reinterpretation only on true cross-type def-use edges).
2. **Exact `ValueType` propagation (`writer.cpp`)**: Every emitted expression carries its exact `ValueType`; `coerce(expr, from, to)` MUST be a strict no-op when `from == to` — never emit `(float)(float_expr)`, `asuint(asfloat(x))`, `asfloat(asuint(x))`, or `asuint(1)` (emit `1u` directly).
3. **Native `uint` system values**: Emit `SV_DispatchThreadID`, `SV_GroupID`, `SV_GroupThreadID`, `SV_GroupIndex`, `SV_VertexID`, `SV_InstanceID`, etc. directly as native `uint`/`uint3` without `asfloatbits`/`asint` round-trips.
4. **Native `bool` comparisons**: Fuse single-use comparisons (`lt`/`ge`/`eq`/`ne`/`ilt`/`uge`/etc.) directly into `bool` conditions for `if`/`movc`/`breakc`/`retc` instead of `asfloat(cmp(...) ? ~0u : 0u)` + `asuint(...) ? ...`. Only materialize a `0`/`~0u` bitmask when the mask value is actually reused as bits or across a live barrier/discard.
5. **Minimal `asfloatbits(...)`**: Emit `asfloatbits(...)` strictly on genuine integer/subnormal-bit-into-float transfers that risk FXC `/O3` denorm-flushing.
6. **Literal & sign cleanup**: Collapse scalar broadcast literals (`float3(0.5, 0.5, 0.5)` → `0.5`) and simplify `+ -x` → `- x`.

---

## Hard-Won FXC / DXBC Pitfalls Checklist
Every pitfall below was hit and proven across our 172-test suite and 1,100 real AAA game shaders (`DSDC`, `AFOP`, `MGSV`). Design them out from day one:

1. **Denorm-flushing of integer/subnormal bit patterns under FXC `/O3`**:
   - Any `rN.c`, `xN`, or `oN` (across **ALL** stages: VS, PS, GS, HS, DS!) that ever holds integer bits, small integer literals (`l(1)` = `1.4e-45f`), `f32tof16` results (e.g., `0x00002D2D` in `afop\0x60E49E1D.ps_5_1`), `this` pointers, comparison masks, or integer outputs MUST have `StorageType::Uint32` (`uint4`) — never routed through `float4`.
   - When emitting a bit-preserving `uint → float` move that FXC could constant-fold/denorm-flush, emit the subnormal-safe bit-identity macro:
     `#define asfloatbits(value) asfloat((asuint(value) * 3u) * 0xaaaaaaabu)`
   - Output assignments for `uint`/`int` outputs must emit raw typed values directly (never wrap an integer `oN` in `asfloatbits(oN)`).

2. **Two-destination & derived integer instructions in type analysis**:
   - `udiv`, `imul`, `uaddc`, `usubb`, and `sincos` write **two** destination operands (`dst0`, `dst1`). Analyze **both** destinations for integer/temp tracking — including inside HS fork and join phases (e.g., `udiv null, r0.x, vForkInstanceID.x, l(3)`).

3. **`RDEF` struct sizing & `double` layouts**:
   - `SVC_STRUCT` byte size is `max(member.Offset + Size(member))` — NOT the sum of member sizes (alignment padding matters).
   - Element byte size for `SVT_DOUBLE` is **8** (not hardcoded 4).
   - `double3` and `double4` in cbuffers span **2 vec4 rows**: row 0 has 4 uints (`.x`/`.y`), row 1 has 2 uints (`.z`) or 4 uints (`.z`/`.w`).

4. **64-bit `double` operations**:
   - Guard against write-after-read (WAR) lane aliasing on 2-pair double ops (`r0.xyzw = dadd(r0.zwxy, ...)` needs a scratch temporary before overwriting `.xy`).
   - FXC 10.1 runtime quirk: on single-slot `.zw` `IMMEDIATE64` operands (`d(0.0l, 2.0l)`), both WARP and RTX 5080 read `imm[0]` on FXC's original output. Always decode `IMMEDIATE64` faithfully from the true lane pair (do not mimic the FXC bug).

5. **SM 5.1 resource arrays & `RDEF` naming**:
   - In `RDEF`, `ConstantBuffers[c].Name` for a structured buffer array can be `"sbArr[0]"` while `ResourceBindings[i].Name` is `"sbArr"`. Strip `[...]` suffixes when matching binding names and struct types.
   - Support `spaceN`, bounded arrays (`T0[0:3]`), unbounded arrays (`T0[0:*]`, which require `/enable_unbounded_descriptor_tables` in FXC), and dynamic indexing (`NonUniformResourceIndex`).

6. **Signatures, packing & system values**:
   - Separate packed fields properly so FXC doesn't compact gaps (`SeparateFields` for VS outputs / PS inputs / GS outputs; `SeparatePatchConstants` for HS/DS `PCSG` accounting for `SV_TessFactor` and `SV_InsideTessFactor` so user patch constants don't collapse into `SV_TessFactor0.y`).
   - Scalar system values (`vOutputControlPointID`, `vForkInstanceID`, `vJoinInstanceID`, `vInnerCoverage`, `vGSInstanceID`, `vPrim`, `vCoverage`, `vThreadIDInGroupFlattened`, `oDepth`, `oDepthGE`, `oDepthLE`, `oMask`, `oStencilRef`) must NEVER receive `.x`/`.y` swizzles in HLSL.
   - Rasterizer-generated PS inputs (`SV_IsFrontFace`, `SV_SampleIndex`, `SV_PrimitiveID`, `SV_Coverage`) must be emitted **after** regular interpolants in `main(...)`.
   - Support `ISG1`, `OSG1`, `OSG5` (stream index), and `PSG1` (with min-precision fields).

7. **Minimum precision (`min16float`, `min16int`, `min16uint`)**:
   - Preserve operand min-precision modifiers (`{min16f}`, `{min16i}`, `{min16u}`, `{def32 as min16f}`, `{min16f as def32}`) when `GLOBAL_FLAG_ENABLE_MINIMUM_PRECISION` is set.

8. **Precision & control flow**:
   - Preserve `precise` on variables assigned by instructions flagged precise (including `dmul`, `dadd`, `mad`).
   - Support `CALL`/`CALLC`/`LABEL` subroutines (promote shared regs/inputs/outputs to `static` globals), `SWITCH`/`CASE`/`DEFAULT`, `DISCARD` with live comparison masks, and `RETC` emitting output assignments before early return.

9. **D3D11 Dynamic Shader Linkage (`IFCE` / `INTERFACE_CALL`)**:
   - Parse `IFCE` chunk + `dcl_interface` / `dcl_function_table` / `dcl_function_body` + `fcall` + `OPERAND_TYPE_THIS_POINTER` (`this[slot].x/y` for cbuffer/resource offsets, keeping `this` loads in `uint` temps).
   - NVIDIA D3D11 driver quirk: combining `fcall` and `call label` in the same `ps_5_0` hangs `nvwgf2umx.dll` on the original FXC bytecode.

10. **Verification harness notes**:
    - On NVIDIA RTX 5080, the 4 ROV `SV_StencilRef` tests are skipped (unsupported by hardware/driver), and `eq_gs_multistream` shows an intermittent driver stream-out quirk in large batches even for `orig vs orig`.
    - **WARP is the deterministic gold oracle** (`172/172 EXACT`).
    - When testing older DXSDK 9.29 shaders (e.g., MGSV `ps_5_0`) with `refactoringAllowed`, FXC 10.1 may reorder FP ops slightly; recompile with `/Gis` to verify exact 0-ULP equivalence.

---

## 5-Milestone Implementation Plan
- **Milestone 1** — `src/dxbc/` container + `RDEF`/`ISGN`/`OSGN`/`SHEX` binary decoder + `src/analysis/` basic layout + `src/emit/` typed emitter for core VS/PS/CS ALU, cbuffers, and structured control flow (`if`/`loop`/`switch`) → pass ~40 core tests in `roundtrip.ps1` on WARP.
- **Milestone 2** — All textures/samplers (`Sample*`, `Load`, `Gather*`, `ResInfo`, `SampleInfo`, `SamplePos`, `LOD`, `Eval*`), UAVs (typed/raw/structured, counters, Append/Consume), TGSM, `atomic_*`/`imm_atomic_*`, `sync` → pass ~110 tests.
- **Milestone 3** — SM 5.1 register spaces, bounded/unbounded arrays, ROVs, `min16*`, tiled status (`CheckAccessFullyMapped`), `dcl_indexableTemp` (`xN`), `dcl_indexrange`, `precise` → pass ~140 tests.
- **Milestone 4** — 64-bit doubles + `double3`/`double4` cbuffers, GS (multi-stream, instanced, lineadj/triadj), HS (ctrl-point + fork/join + `PCSG`), DS (tri/quad/isoline), subroutines (`call`/`callc`/`label`), D3D11 `IFCE` dynamic linkage, SM 4.0/4.1 legacy ops (`deriv`, `emit`/`cut`, combined samplers) → **172/172 `EXACT` on WARP + RTX 5080**.
- **Milestone 5** — Real-world AAA corpus validation (DSDC + AFOP + MGSV 1,100 shaders) + speed benchmark vs `HLSLDecompiler` + optional `Mode::Readable` pass & `SPDB`/`SDBG` debug symbol names.
