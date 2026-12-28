# dxbc2hlsl

Clean-slate **DXBC (Shader Model 4.0–5.1) → HLSL** decompiler written in C++20.

- Decodes binary DXBC directly from `std::span<const uint8_t>` — never calls `D3DDisassemble` and uses no post-hoc HLSL string-rewriting passes.
- Zero third-party runtime dependencies in `dxbc2hlsl_lib` (pure C++20 STL; `d3dcompiler.lib` is only linked into the CLI for `--validate`).
- Strict **1:1 runtime equivalence** in both `readable` (default) and `exact` modes (`172/172 EXACT` on WARP at 0 ULP).
- Cast-minimal output via per-lane live-range splitting, exact expression type propagation, native `uint` system values, native `bool` comparison fusion, and minimal `asfloatbits` usage.
- Full `RDEF` struct/matrix/array `cbuffer` member naming with `packoffset`, semantic-based I/O naming, `else if` collapsing, `[loop] while (<cond>)` reconstruction, compound assignments, NaN-safe `saturate(...)`, targeted `precise` guards on `mad(...)`, and `SDBG` debug metadata / embedded source extraction.

## Drag-and-Drop Usage

Drag one or more `.cso` files (or folders containing `.cso` files) directly onto `bin\Release\dxbc2hlsl.exe` in Windows Explorer. It automatically decompiles them in `readable` mode (using up to 4 threads for batches) and writes sibling `.hlsl` files next to each `.cso`, pausing only if an error occurs.

## CLI Reference

```text
dxbc2hlsl <input.cso|dir>... [-o <out.hlsl|out_dir>] [-j <1..4>]
          [-r|--recursive] [--stage <vs,ps,cs,gs,hs,ds>]
          [--mode readable|exact] [--validate] [--info] [--extract-source]
```

| Flag | Description |
| --- | --- |
| `-o <path>` | Output `.hlsl` file (single input) or directory (batch). Omit to write single-file HLSL to `stdout`, or sibling `.hlsl` files in batch/drag-and-drop mode. |
| `-j <1..4>` | Worker thread count for batch processing (default `1`; `4` on Explorer drop). |
| `-r`, `--recursive` | Recurse into subdirectories when given a directory, preserving relative folder layout under `-o`. |
| `--stage <csv>` | Filter inputs by binary DXBC stage header (e.g. `--stage ps` or `--stage vs,ps`). |
| `--mode readable\|exact` | `readable` (default) emits named `cbuffer`/I/O, fused ALU, compound ops, `else if`, and `while`; `exact` emits raw register/cbuffer layout with minimal transforms. Both modes maintain 1:1 runtime equivalence. |
| `--validate` | Recompile each decompiled HLSL output with FXC (`/O3`) to verify compilation. |
| `--info` | Print shader metadata (profile, stage, RDEF/SDBG status, embedded source count, instruction/temp counts, I/O semantics, resource list). |
| `--extract-source` | Extract embedded original HLSL source from `SDBG` chunks (`stdout`, `-o`, or `<stem>.orig.hlsl`). |

## Library Embedding

### C++20 API (`include/dxbc2hlsl/dxbc2hlsl.h`)

Link `dxbc2hlsl_lib` and include `<dxbc2hlsl/dxbc2hlsl.h>`:

- `dxbc2hlsl::Decompile(std::span<const uint8_t> dxbc, const Options& options = {})` → `Result` (`ok`, `hlsl`, `entryPoint`, `targetProfile`, `warnings`, `error`).
- `dxbc2hlsl::Inspect(std::span<const uint8_t> dxbc)` → `InspectInfo`.
- `dxbc2hlsl::ExtractDebugSources(std::span<const uint8_t> dxbc)` → `std::vector<DebugSourceFile>`.

### C ABI (`include/dxbc2hlsl/dxbc2hlsl_c.h`)

For C, Rust, C#, or Python bindings:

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
