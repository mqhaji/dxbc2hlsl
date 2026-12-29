# AGENTS.md

Contributor and automation guidance for `dxbc2hlsl`.

## Scope
**DXBC (SM 4.0–5.1) -> HLSL** decompiler in C++20.
- Targets `dxbc2hlsl_lib` (static library), `dxbc2hlsl` (shared DLL with C ABI), and `dxbc2hlsl.exe` (multi-threaded CLI).
- Out of scope: DX9 (`vs_1_1`–`ps_3_0`), shader assemblers, and DXIL (SM 6.0+).

## Core Rules
- **1:1 runtime equivalence (0-ULP) is non-negotiable in all modes.** Both `Mode::READABLE` and `Mode::EXACT` must preserve exact observable behavior and precision.
- **Decode directly from binary DXBC** (`std::span<const uint8_t>`). Never call `D3DDisassemble` or parse disassembly text.
- **No post-hoc HLSL string-rewriting passes.** Resolve all storage types, casts, collapses, and formatting during analysis and typed emission.
- **Cast-minimal, cleanly formatted HLSL.** Use typed live-range splitting per register lane, keep `Coerce` a no-op when types match, preserve exact `packoffset` layouts, and follow the repository `.clang-format` / RenoDX `slangd` style (2-space Google style, `ColumnLimit: 0`, parameter semantics without space before `:`, `[loop]`/`[unroll]` on their own line, one statement per line, Google `switch`/`case` indentation).
- **Zero third-party runtime dependencies** for `dxbc2hlsl_lib` (pure C++20 STL; `d3dcompiler.lib` is used only in the CLI for `--validate`).
- Keep files small and modular (~200–600 lines) under `src/dxbc/`, `src/analysis/`, `src/emit/`, and `src/cli/`.
- Read `DESIGN.md` before changing pipeline stages.

## CLI Contract
`dxbc2hlsl <input.cso|dir> [<input2> ...] [-o <out.hlsl|out_dir>] [-j <1..N>] [-r|--recursive] [--stage <vs,ps,...>] [--validate] [--mode readable|exact] [--no-debug-names] [--comments] [--info [--json]] [--extract-source] [-V|--version]`
- Default mode is `readable`.
- Supports multiple file or directory inputs (including dragging files onto `dxbc2hlsl.exe`).
- Single input with `-o <path>`: writes HLSL to `<path>`.
- Single input without `-o` (when not invoked via Explorer drag-and-drop): writes HLSL to `stdout`.
- Directory input with `-o <out_dir>`: writes `<stem>.hlsl` for each `*.cso` into `<out_dir>`.
- Directory input without `-o`: writes `<stem>.hlsl` alongside each `*.cso`.

## Build & Verification
- **Configure & build** (low CPU footprint):
  `cmake -S . -B build`
  `cmake --build build --config Release -- /m:4`
  Must build with **0 errors and 0 `/W4` warnings**.
- **Unit tests**:
  `bin\Release\unit_tests.exe`
- **Equivalence suite** (194 tests: 96 HLSL x full/stripped + 2 binary fixtures, 0-ULP on WARP):
  `powershell -ExecutionPolicy Bypass -File tests\verify.ps1`
  `powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -DecompileMode exact`
  `powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -DoubleRoundtrip`
  Add `-Filter <regex>` to iterate on a single test, `-Mode full|stripped` for one reflection mode, or `-Hardware` to run on a hardware GPU.
- **CLI integration tests**:
  `powershell -ExecutionPolicy Bypass -File tests\cli_test.ps1`
- **Optional external corpus check** (writes only to gitignored `build\corpus_tmp\`):
  `powershell -ExecutionPolicy Bypass -File tests\corpus_check.ps1 -PerGame 400 -VerifyPerGame 30`
  Supply shader dump directories via environment variables or script flags; never write into external dump folders.

## Guardrails
- Never weaken `warp_verify` tolerances (`--max-ulp 0 --refactor-ulp 0`).
- Never skip, delete, or alter failing tests in `tests/` to force a pass.
- Never shell out to `D3DDisassemble` or introduce post-hoc HLSL string-rewriting passes.
- Never commit local AI tool configs, personal paths, or generated build outputs.
