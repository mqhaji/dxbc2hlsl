# Architecture

`dxbc2hlsl` is a C++20 DXBC (SM 4.0 to 5.1) to HLSL decompiler designed for strict 1:1 runtime equivalence with FXC `/O3` in both `Mode::READABLE` (default) and `Mode::EXACT`.

## Pipeline

```text
DXBC bytes (std::span<const uint8_t>)
  ├─ 1. src/dxbc/     Container, reflection, IFCE/SDBG, and SHDR/SHEX decoder
  ├─ 2. src/analysis/ Resource layout, signature packing, CFG, typing, and collapses
  ├─ 3. src/emit/     Single-pass typed lowering into a pre-allocated buffer
  └─ 4. src/cli/      Multi-threaded CLI and Explorer drag-and-drop entry point
```

### CMake Targets

- `dxbc2hlsl_core` (`OBJECT`): shared library sources compiled once.
- `dxbc2hlsl_lib` (`STATIC`, alias `dxbc2hlsl::lib`): C++20 API (`src/dxbc2hlsl.cpp`) and C ABI (`src/dxbc2hlsl_c.cpp`), pure STL only.
- `dxbc2hlsl_shared` (`SHARED`, alias `dxbc2hlsl::shared`): builds `dxbc2hlsl.dll` and `dxbc2hlsl_dll.pdb`.
- `dxbc2hlsl`: CLI executable linking `dxbc2hlsl_lib` and `d3dcompiler.lib` (for `--validate`).
- `install()` and `cmake/dxbc2hlslConfig.cmake.in` support `find_package(dxbc2hlsl CONFIG REQUIRED)` and `FetchContent`.

### Stage 1: `src/dxbc/`

- `container.h/.cpp`: zero-copy chunk reader (`SHDR`, `SHEX`, `RDEF`, `ISGN`/`ISG1`, `OSGN`/`OSG1`/`OSG5`, `PCSG`/`PSG1`, `STAT`, `IFCE`, `SPDB`/`SDBG`).
- `tokens.h`: SM 4.0 to 5.1 binary token enums and bitfield helpers.
- `rdef.h/.cpp`: `RDEF` constant buffers, nested structs, resource bindings, and compiler metadata.
- `ifce.h/.cpp`: `IFCE` dynamic shader linkage class types, instances, and function tables.
- `spdb.h/.cpp`: best-effort `SDBG`/`SPDB` metadata and embedded HLSL source extraction.
- `decoder.h/.cpp`: binary `SHDR`/`SHEX` stream decoder producing flat `Phase` records of declarations and instructions.

### Stage 2: `src/analysis/`

- `resources.h/.cpp`, `rdef_layout.cpp`: merges `RDEF` reflection and `SHEX` declarations, including SM 5.1 spaces and descriptor arrays.
- `atomics.cpp`: integer, atomic, and subnormal-bit helpers.
- `signatures.h/.cpp`: packing solver for VS/PS/GS/HS/DS/`PCSG` (interpolation modes, multi-stream GS, HS phases).
- `cfg.h/.cpp`: basic-block CFG and per-opcode storage-type hints.
- `ir_utils.h`: shared flat-table slot indexers, keys, lane masks, and clobber checks.
- `types.h`, `types_internal.h`, `types.cpp`, `types_dataflow.cpp`, `types_fuse.cpp`: per-lane live-range storage-bank inference (`Float32`, `Uint32`, `Sint32`, `Bool`, `Min16Float`, `Min16Int`, `Min16Uint`) and single-use fusion guarded against intervening clobbers and FP reassociation/contraction.
- `collapse.h`, `collapse_internal.h`, `collapse.cpp`, `collapse_patterns.cpp`, `collapse_masks.cpp`: bit-exact multi-instruction intrinsic collapse patterns for `Mode::READABLE`.

### Stage 3: `src/emit/`

- `writer.h/.cpp`, `writer_write.cpp`: pre-allocated output buffer and typed operand lowering (`ReadOperand`, `WriteOperand`, `Coerce`).
- `format.cpp`: literal, semantic, and stage struct name formatting (`VSOut`, `DSOut`, `PSOut`).
- `decls.cpp`: structs, `cbuffer`s, SRVs/UAVs/samplers, TGSM, and entry signatures.
- `ops_alu.cpp`, `ops_alu_int.cpp`, `ops_collapse.cpp`, `ops_double.cpp`: float/int/uint/bit ALU, conversions, `min16*`, collapsed intrinsics, and 64-bit doubles.
- `ops_tex.cpp`: `Sample*`, `Load`, `Gather*`, `ResInfo` (SRV and UAV), `SampleInfo`, `SamplePos`, `LOD`, `Eval*`, and tiled status.
- `ops_mem.cpp`: raw/structured/typed buffers, UAV counters, Append/Consume, TGSM, atomics, `sync`, and folded immediate dword offsets.
- `ops_flow.cpp`: `if`/`else if`/`if (a && b)`, `[loop] while`/`[loop] for`, `switch`, `call`/`label`, `fcall`, `discard`, `ret`/`retc`, `abort`, and `debugbreak`.
- `stages_gs_tess.cpp`: GS, HS (control-point, fork, join), and DS lowering.
- `ifce_emit.cpp`: D3D11 dynamic shader linkage emission.
- `emitter.h/.cpp`: top-level header, macro, declaration, subroutine, and phase orchestration.

## Design Choices

DXBC already provides structured control flow (`if`, `loop`, `switch`, `call`/`label`). Lowering directly through typed registers with per-lane live-range splitting keeps compilation fast, avoids unnecessary SSA reconstruction, and maps cleanly back to FXC `/O3`.

To keep generated HLSL cast-minimal without post-hoc string rewrites:

1. Split `rN.c` into separate typed variables when a lane is reused across `float` and `uint`/`int` live ranges.
2. Track `ValueType` on every lowered expression so `Coerce(expr, from, to)` is a strict no-op when `from == to`.
3. Emit integer system values (`SV_DispatchThreadID`, `SV_GroupID`, `SV_GroupThreadID`, `SV_GroupIndex`, `SV_VertexID`, `SV_InstanceID`) directly as `uint`.
4. Fuse single-use comparisons directly into `bool` conditions when the mask is not reused across barriers or discards.
5. Emit `asfloatbits(...)` only on integer/subnormal-bit transfers into `float` targets where FXC `/O3` may flush denorms.

## DXBC & FXC Invariants

- **Denorm flushing**: Lanes carrying integer bits, small integer literals (`l(1)`), `f32tof16` results, `this` pointers, comparison masks, or integer outputs use `Uint32` storage. When a bit-preserving `uint` to `float` move is required, emit `#define asfloatbits(value) asfloat((asuint(value) * 3u) * 0xaaaaaaabu)`. Never wrap integer outputs in `asfloatbits`.
- **Two-destination instructions**: `udiv`, `imul`, `uaddc`, `usubb`, and `sincos` write both `dst0` and `dst1`; type analysis tracks both, including in HS fork and join phases.
- **`RDEF` struct and `double` layout**: `SVC_STRUCT` byte size is `max(member.Offset + Size(member))`, not the sum of member sizes. `SVT_DOUBLE` elements are 8 bytes, and `double3`/`double4` span two `vec4` rows.
- **64-bit `double` aliasing**: Guard write-after-read lane aliasing on 2-pair double ops (`r0.xyzw = dadd(r0.zwxy, ...)`) with a scratch temporary. Decode `IMMEDIATE64` from the true lane pair.
- **SM 5.1 resource arrays**: Strip `[...]` suffixes when matching `RDEF` `ConstantBuffers[c].Name` against `ResourceBindings[i].Name`. Support `spaceN`, bounded arrays (`T0[0:3]`), unbounded arrays (`T0[0:*]`), and `NonUniformResourceIndex`.
- **Signatures and system values**: Separate packed fields so FXC does not compact gaps (`SeparateFields`, `SeparatePatchConstants`). Scalar system values (`vOutputControlPointID`, `vForkInstanceID`, `vJoinInstanceID`, `vInnerCoverage`, `vGSInstanceID`, `vPrim`, `vCoverage`, `vThreadIDInGroupFlattened`, `depth`/`depthGE`/`depthLE`/`coverage`/`stencilRef` in `Mode::READABLE`, or `oDepth`/`oDepthGE`/`oDepthLE`/`oMask`/`oStencilRef` in `Mode::EXACT`) never take component swizzles. Emit rasterizer-generated PS inputs (`SV_IsFrontFace`, `SV_SampleIndex`, `SV_PrimitiveID`, `SV_Coverage`) after regular interpolants.
- **Minimum precision**: Preserve `{min16f}`, `{min16i}`, `{min16u}`, `{def32 as min16f}`, and `{min16f as def32}` when `GLOBAL_FLAG_ENABLE_MINIMUM_PRECISION` is set.
- **Precision and control flow**: Preserve `precise` on variables written by precise-flagged ops (including `dmul`, `dadd`, `mad`). Promote shared registers/I/O to `static` globals for `call`/`label` subroutines, handle live comparison masks across `discard`, and emit outputs before early `retc`.
- **Dynamic linkage (`IFCE`)**: Handle `dcl_interface`, `dcl_function_table`, `dcl_function_body`, `fcall`, and `this[slot].x/y` loads kept in `uint` temps.
