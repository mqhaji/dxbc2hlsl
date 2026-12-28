# AGENTS: dxbc2hlsl repository guidance

## Scope
Clean-slate **DXBC (SM 4.0–5.1) → HLSL** decompiler in C++20.
- No DX9 (`vs_1_1`–`ps_3_0`), no shader assembler, no 3Dmigoto stereo-patch baggage.
- Designed to be embedded directly as a static library (`dxbc2hlsl_lib`) and invoked via a fast multi-threaded CLI (`dxbc2hlsl`).

## Core Architectural Rules
- **Decode directly from binary DXBC** (`std::span<const uint8_t>`). NEVER call `D3DDisassemble` or parse disassembly text.
- **No post-hoc HLSL string-rewriting passes** (no `FormatWordTemps` / `FormatIntegerOutputs` / `FormatIntegerIndexableTemps`). Resolve every storage/value cast during typed operand lowering (`readOperand` / `writeOperand`).
- Keep files small and modular (~200–600 lines each) under `src/dxbc/`, `src/analysis/`, `src/emit/`, `src/cli/`.
- Zero third-party runtime dependencies for `dxbc2hlsl_lib` (pure C++20 STL only; `d3dcompiler.lib` only in the CLI for `--validate`).
- Read `DESIGN.md` before designing or implementing any pipeline stage.

## Toolchain & Verification
- **Build** (low CPU footprint):
  `cmake -S . -B build`
  `cmake --build build --config Release -- /m:4`
- **FXC**:
  `C:\Program Files (x86)\Windows Kits\10\bin\10.0.28000.0\x64\fxc.exe`
- **WARP equivalence suite** (172 tests: full + stripped across SM 4.0–5.1, VS/PS/CS/GS/HS/DS, D3D11 IFCE):
  `tests\roundtrip.ps1` + `bin\Release\warp_verify.exe`
  *(Adapt `tests\roundtrip.ps1` CLI flags once `dxbc2hlsl.exe` implements Milestone 1.)*
- **Hardware GPU batch** (NVIDIA GeForce RTX 5080):
  `bin\Release\warp_verify.exe --hardware --batch <pairs.tsv> --jobs 1 --low-priority`
- **CPU limits**: Always use `/m:4` for builds, `--jobs 1 --low-priority` for `warp_verify`, and `-j 4` for batch CLI runs.

## Reference Paths (STRICTLY READ-ONLY — NEVER MODIFY)
- Previous fork (consult only for obscure FXC quirks):
  `C:\Dev\Repos\HLSLDecompiler`
- Real-world game shader dumps for corpus testing (copy subsets into temp/scratch; NEVER write into game folders):
  - Death Stranding DC (SM 5.1): `C:\Games\DeathStrandingDC\renodx-dev\dump\`
  - Avatar: Frontiers of Pandora (SM 5.1): `C:\Games\AFOP\renodx-dev\dump\`
  - Metal Gear Solid V (SM 5.0 with debug info): `C:\Program Files (x86)\Steam\steamapps\common\MGS_TPP\renodx-dev\dump\`
