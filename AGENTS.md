# AGENTS: dxbc2hlsl repository guidance

## Scope
Clean-slate **DXBC (SM 4.0–5.1) → HLSL** decompiler in C++20.
- No DX9 (`vs_1_1`–`ps_3_0`), no shader assembler, no 3Dmigoto stereo-patch baggage.
- Designed to be embedded directly as a static library (`dxbc2hlsl_lib`) and invoked via a fast multi-threaded CLI (`dxbc2hlsl`).

## Core Architectural Rules
- **1:1 runtime equivalence is non-negotiable in ALL modes.** Both `Mode::Exact` and `Mode::Readable` must pass 100% 1:1 runtime verification — readability transforms must never alter observable behavior or precision.
- **Decode directly from binary DXBC** (`std::span<const uint8_t>`). NEVER call `D3DDisassemble` or parse disassembly text.
- **No post-hoc HLSL string-rewriting passes** (no `FormatWordTemps` / `FormatIntegerOutputs` / `FormatIntegerIndexableTemps`). Resolve every storage/value cast during typed operand lowering (`readOperand` / `writeOperand`).
- **No cast spam.** Use typed live-range splitting per register lane so registers reused across `float` and `uint`/`int` regions get separate clean variables instead of spamming `asuint((float)(asfloat(rN_u.c) * ...))` and `_w` split blocks. Keep `coerce(expr, from, to)` a strict no-op when `from == to`, fuse single-use comparisons into native `bool` conditions, keep native `uint` system values untyped-free, and emit `asfloatbits(...)` only when preserving subnormal/integer bits in a `float` target.
- Keep files small and modular (~200–600 lines each; refactor if a file grows past ~800 lines) under `src/dxbc/`, `src/analysis/`, `src/emit/`, `src/cli/`.
- Zero third-party runtime dependencies for `dxbc2hlsl_lib` (pure C++20 STL only; `d3dcompiler.lib` only in the CLI for `--validate`).
- Read `DESIGN.md` before designing or implementing any pipeline stage.

## CLI Contract
`dxbc2hlsl <input.cso|dir> [-o <out.hlsl|out_dir>] [-j <1..4>] [--validate] [--mode exact|readable]`
- Single file with `-o <path>`: write HLSL to `<path>`.
- Single file without `-o`: write HLSL to `stdout`.
- Directory with `-o <out_dir>`: write `<stem>.hlsl` for each `*.cso` into `<out_dir>`.
- Directory without `-o`: write `<stem>.hlsl` alongside each `*.cso` in `<dir>`.

## Toolchain & Verification
- **Build** (low CPU footprint):
  `cmake -S . -B build`
  `cmake --build build --config Release -- /m:4`
- **Unit tests** (sub-second Stage 1/2 checks):
  `bin\Release\unit_tests.exe`
- **FXC**:
  `C:\Program Files (x86)\Windows Kits\10\bin\10.0.28000.0\x64\fxc.exe`
- **Milestone / full equivalence suite** (172 tests: 85 HLSL × full/stripped + 2 `asm_edge_ops` binary fixtures):
  `powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -Milestone <1..4|0>`
  Add `-Filter <regex>` to iterate fast on a single test, `-Mode full|stripped` for one reflection mode, or `-Hardware` for RTX 5080.
- **Real-world corpus + speed benchmark** (`DSDC`, `AFOP`, `MGSV`, writes only to gitignored `build\corpus_tmp\`):
  `powershell -ExecutionPolicy Bypass -File tests\corpus_check.ps1 -PerGame 400 -VerifyPerGame 30`
- **CPU limits**: Always use `/m:4` for builds, `--jobs 1 --low-priority` for `warp_verify`, and `-j 4` for batch CLI runs.

## Autonomous Execution Loop
1. Implement one module/milestone cleanly and add targeted unit tests in `tests/unit_tests.cpp`.
2. Build Release (`/m:4`, **0 `/W4` warnings**) and run `bin\Release\unit_tests.exe`.
3. Run `tests\verify.ps1 -Milestone <N>` until **100%** of Milestone `<N>` passes `EXACT` on WARP (`FAIL=0, SKIP=0`).
4. Commit cleanly to `main` after each green milestone before moving to the next.

## Anti-Shortcut Guardrails
- NEVER weaken `warp_verify` tolerances (`--max-ulp 0 --refactor-ulp 0` on all 172 suite tests).
- NEVER skip, delete, or alter failing tests in `tests/` to make the suite pass.
- NEVER shell out to `D3DDisassemble` or add post-hoc HLSL string-rewriting passes.
- NEVER write into any game folder or `C:\Dev\Repos\HLSLDecompiler`.

## Definition of Done
1. `cmake --build build --config Release -- /m:4` succeeds with **0 errors and 0 warnings** (`/W4`), and `bin\Release\unit_tests.exe` passes.
2. `tests\verify.ps1` (all 172 tests including `tests\fixtures\asm_edge_ops-*.cso`): **`172/172 EXACT`** on WARP (`FAIL=0, SKIP=0`) in **every** implemented mode (`Mode::Exact`, and `Mode::Readable` when implemented), with all signature and structural invariants passing.
3. `tests\verify.ps1 -Hardware` on RTX 5080: **`0 FAIL`** (at most 4 expected ROV `SV_StencilRef` skips; if `eq_gs_multistream` hits the known intermittent NVIDIA driver batch quirk, confirm standalone `EXACT`).
4. `tests\corpus_check.ps1 -PerGame 400 -VerifyPerGame 30`: **`1,100/1,100`** decompiled (`0` errors), **`90/90`** FXC `/O3` recompiled (`0` errors), **`0` real decompiler runtime bugs** across `DSDC`, `AFOP`, and `MGSV`, and median decompile speed **< 2 ms/shader** (without `--validate`).
5. **Cast-spam audit on real AAA shaders** (`DSDC`, `AFOP`, `MGSV`): inspect representative outputs to confirm clean, cast-minimal HLSL with no `asuint((float)(asfloat(...)))`, `asfloat(asuint(...))`, redundant `(float)(float_expr)`, or `asuint(1)` literal spam.

## Reference Paths (STRICTLY READ-ONLY — NEVER MODIFY)
- Previous fork (consult only for obscure FXC quirks):
  `C:\Dev\Repos\HLSLDecompiler`
- Real-world game shader dumps for corpus testing:
  - Death Stranding DC (SM 5.1): `C:\Games\DeathStrandingDC\renodx-dev\dump\`
  - Avatar: Frontiers of Pandora (SM 5.1): `C:\Games\AFOP\renodx-dev\dump\`
  - Metal Gear Solid V (SM 5.0 with debug info): `C:\Program Files (x86)\Steam\steamapps\common\MGS_TPP\renodx-dev\dump\`
