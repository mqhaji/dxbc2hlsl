# dxbc2hlsl

Clean-slate **DXBC (Shader Model 4.0–5.1) → HLSL** decompiler written in C++20.

- Decodes binary DXBC directly from `std::span<const uint8_t>` — never calls `D3DDisassemble` and uses no post-hoc HLSL string-rewriting passes.
- Zero third-party runtime dependencies in `dxbc2hlsl_lib` (pure C++20 STL; `d3dcompiler.lib` is only linked into the CLI for `--validate`).
- Strict **1:1 runtime equivalence** in both `readable` (default) and `exact` modes (`172/172 EXACT` on WARP at 0 ULP).
- Cast-minimal output via per-lane live-range splitting, exact expression type propagation, native `uint` system values, native `bool` comparison fusion, and minimal `asfloatbits` usage.
- Full `RDEF` struct/matrix/array `cbuffer` member naming with `packoffset` (partial-skip + referenced-only filtering for large buffers), `// RDEF layout:` comments on raw dynamically-indexed `cbuffer`s, semantic-based I/O naming, `else if` collapsing, nested `if (a && b)` merging, `[loop] while (<cond>)` reconstruction, compound assignments, targeted `precise` guards on `mad(...)`, and `SDBG` debug metadata / embedded source extraction.
- 14 verified 0-ULP bit-exact multi-instruction HLSL intrinsic collapses in `readable` mode: `saturate`, `clamp`, `pow`, `lerp`, `length`, `distance`, `normalize`, `step`, `smoothstep`, `reflect`, `sign`, `exp`, `log`, and `faceforward` (guarded against `precise` back-propagation and non-associative FP reassociation/contraction so WARP stays 0-ULP exact; `cross` is intentionally omitted because FXC drops `[precise]` on non-precise `cross()` and changes rounding on `precise cross()`).

## Drag-and-Drop & Explorer SendTo

Drag one or more `.cso` files (or folders containing `.cso` files) directly onto `bin\Release\dxbc2hlsl.exe` in Windows Explorer. It automatically decompiles them in `readable` mode (using up to 4 threads for batches) and writes sibling `.hlsl` files next to each `.cso`, pausing only if an error occurs.

To add an opt-in **Send to → Decompile with dxbc2hlsl** shortcut in Explorer:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_sendto.ps1
# Remove it later with:
powershell -ExecutionPolicy Bypass -File scripts\install_sendto.ps1 -Uninstall
```

## CLI Reference

```text
dxbc2hlsl <input.cso|dir>... [-o <out.hlsl|out_dir>] [-j <1..4>]
          [-r|--recursive] [--stage <vs,ps,cs,gs,hs,ds>]
          [--mode readable|exact] [--validate] [--info [--json]] [--extract-source]
```

| Flag | Description |
| --- | --- |
| `-o <path>` | Output `.hlsl` file (single input) or directory (batch). Omit to write single-file HLSL to `stdout`, or sibling `.hlsl` files in batch/drag-and-drop mode. |
| `-j <1..4>` | Worker thread count for batch processing (default `1`; `4` on Explorer drop). |
| `-r`, `--recursive` | Recurse into subdirectories when given a directory, preserving relative folder layout under `-o`. |
| `--stage <csv>` | Filter inputs by binary DXBC stage header (e.g. `--stage ps` or `--stage vs,ps`). |
| `--mode readable\|exact` | `readable` (default) emits named `cbuffer`/I/O, bit-exact fused ALU/intrinsics, compound ops, `else if`, merged `if (a && b)`, and `while`; `exact` emits raw register/cbuffer layout with minimal transforms. Both modes maintain 1:1 runtime equivalence. |
| `--validate` | Recompile each decompiled HLSL output with FXC (`/O3`) to verify compilation. |
| `--info` | Print shader metadata (profile, stage, RDEF/SDBG status, embedded source count, instruction/temp counts, I/O semantics, resource list). Combine with `--json` for machine-readable JSON output. |
| `--extract-source` | Extract embedded original HLSL source from `SDBG` chunks (`stdout`, `-o`, or `<stem>.orig.hlsl`). |

## Library Embedding

### C++20 API (`include/dxbc2hlsl/dxbc2hlsl.h`)

Link `dxbc2hlsl_lib` and include `<dxbc2hlsl/dxbc2hlsl.h>`:

- `dxbc2hlsl::Decompile(std::span<const uint8_t> dxbc, const Options& options = {})` → `Result` (`ok`, `hlsl`, `entryPoint`, `targetProfile`, `warnings`, `error`).
- `dxbc2hlsl::Inspect(std::span<const uint8_t> dxbc)` → `InspectInfo`.
- `dxbc2hlsl::ExtractDebugSources(std::span<const uint8_t> dxbc)` → `std::vector<DebugSourceFile>`.

### C ABI & Shared Library (`include/dxbc2hlsl/dxbc2hlsl_c.h`)

For C, Rust, C#, or Python bindings, link against the static library `dxbc2hlsl_lib` or the shared library `bin\Release\dxbc2hlsl.dll` (`lib\Release\dxbc2hlsl.lib`):

- `dxbc2hlsl_default_options()`
- `dxbc2hlsl_decompile(data, size, options, out_result)` / `dxbc2hlsl_free_result(result)`
- `dxbc2hlsl_extract_source(data, size, out_len, out_filename)` / `dxbc2hlsl_free_string(str)`

## Build & Verification

```powershell
cmake -S . -B build
cmake --build build --config Release -- /m:4
.\bin\Release\unit_tests.exe

# Full 172-test equivalence suite (0 ULP on WARP)
powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -Milestone 0

# Hardware verification (RTX 5080)
powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -Milestone 0 -Hardware

# Real-world AAA corpus check (DSDC, AFOP, MGSV)
powershell -ExecutionPolicy Bypass -File tests\corpus_check.ps1 -PerGame 400 -VerifyPerGame 30
```

Release builds emit full PDB symbols at `bin\Release\dxbc2hlsl.pdb`.

## Verified Real-World Corpus Results

| Game (Engine / Shader Model) | Decompiled | FXC `/O3` Validated | WARP (0 ULP) |
| --- | --- | --- | --- |
| Death Stranding DC (Decima, SM 5.1) | 400 / 400 | 30 / 30 | 0 FAIL |
| Avatar: Frontiers of Pandora (Snowdrop, SM 5.1) | 400 / 400 | 30 / 30 | 0 FAIL |
| Metal Gear Solid V (Fox, SM 5.0 + `SDBG`) | 300 / 300 | 30 / 30 | 30 / 30 EXACT |
| Quantum Break (Northlight, SM 5.0) | 1,336 / 1,336 | 1,336 / 1,336 | 30 / 30 EXACT |
| Mirror's Edge Catalyst (Frostbite, SM 5.0) | 13,356 / 13,356 | 1,600 / 1,600 | 30 / 30 EXACT |

## CI & Releases

- **CI** (`.github/workflows/ci.yml`): builds Release x64 on `windows-latest`, checks `dxbc2hlsl.pdb`, runs `unit_tests.exe`, and verifies `172/172 EXACT` on WARP in both `readable` and `exact` modes.
- **Releases** (`.github/workflows/release.yml`): push a `v*` tag (or trigger manually via `workflow_dispatch`) to build, verify, and publish `dxbc2hlsl-<tag>-win64.zip` (`dxbc2hlsl.exe`, `dxbc2hlsl.pdb`, `dxbc2hlsl.dll`, `lib/dxbc2hlsl_lib.lib`, `lib/dxbc2hlsl.lib`, C/C++ headers, `scripts/install_sendto.ps1`, `README.md`) plus `SHA256SUMS.txt`.
