# dxbc2hlsl

[![Build & Verify](https://github.com/mqhaji/dxbc2hlsl/actions/workflows/ci.yml/badge.svg)](https://github.com/mqhaji/dxbc2hlsl/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

C++20 decompiler for Direct3D DXBC bytecode (Shader Model 4.0 to 5.1) to HLSL, built as a static/shared library and CLI. Decodes binary DXBC directly with no dependency on `D3DDisassemble` and no post-hoc text rewriting.

## Features

- Zero third-party runtime dependencies in `dxbc2hlsl_lib` (`d3dcompiler.lib` is only linked into the CLI for `--validate`).
- 1:1 (0-ULP) FXC `/O3` runtime equivalence in both `readable` (default) and `exact` modes (`196/196` on WARP, including double-roundtrip).
- Per-lane live-range splitting, exact expression type propagation, native `uint` system values, and `bool` comparison fusion to avoid unnecessary bitcasts.
- Reflection-driven `cbuffer` structs, `packoffset`, and `// RDEF layout:` comments on raw indexed buffers, plus `SDBG` debug metadata, inline function scope comments, and embedded source extraction.
- Stage-accurate output structs (`VSOut`, `DSOut`, `PSOut`), selective zero-initialization (omitting `= 0` on definitely-initialized temps/outputs in `readable` mode), `else if` / `if (a && b)` merging, `[loop] for` and `[loop] while` recovery, compound assignments, and folded immediate dword offsets.
- Bit-exact intrinsic collapses in `readable` mode: `saturate`, `clamp`, `pow`, `lerp`, `length`, `distance`, `normalize`, `step`, `smoothstep`, `reflect`, `sign`, `exp`, `log`, `faceforward`, `firstbithigh`, `any`, and `all`.
- Clean batch handling for mixed dump folders and multi-file selections: DX9 (SM 1.x–3.0) and DXIL (SM 6.0+) shaders are skipped automatically with a concise summary count (single explicit unsupported inputs still report a clear error).

## Usage

Prebuilt Windows x64 binaries (`dxbc2hlsl-win64.zip` and `SHA256SUMS.txt`) are updated on every push to `main` at the rolling [latest release](https://github.com/mqhaji/dxbc2hlsl/releases/latest).

```text
dxbc2hlsl <input.cso|dir>... [-o <out.hlsl|out_dir>] [-j <1..N>]
          [-r|--recursive] [--stage <vs,ps,cs,gs,hs,ds>]
          [--validate] [--mode readable|exact] [--no-debug-names]
          [--comments] [--info [--json]] [--extract-source]
          [-V|--version]
```

| Flag | Description |
| --- | --- |
| `-o <path>` | Output file (single input) or directory (batch). If omitted, prints single-file HLSL to `stdout` or writes sibling `.hlsl` files in batch mode. |
| `-j <1..N>` | Worker threads for batch runs (default `min(4, cores)`; max hardware threads). |
| `-r`, `--recursive` | Recurse into directories and preserve relative layout under `-o`. |
| `--stage <csv>` | Filter inputs by shader stage (e.g. `--stage ps` or `--stage vs,ps`). |
| `--mode readable\|exact` | Output style (default `readable`). Both modes preserve 1:1 runtime equivalence. |
| `--no-debug-names` | Omit `SDBG`/`SPDB` debug metadata and inline function scope comments from emitted HLSL. |
| `--comments` | Emit diagnostic comments in generated HLSL. |
| `--validate` | Recompile output HLSL with FXC (`/O3`, Windows only). |
| `--info [--json]` | Print shader metadata, counts, semantics, and resource bindings. |
| `--extract-source` | Extract embedded HLSL source from `SDBG` chunks (`stdout`, `-o`, or `<stem>.orig.hlsl`). |
| `-V`, `--version` | Print version and exit. |

### Drag-and-Drop & Explorer SendTo

Drop one or more `.cso` files or folders onto `dxbc2hlsl.exe` to write sibling `.hlsl` files in `readable` mode (mixed DX9/DXIL files in folders or multi-file selections are skipped automatically; the console pauses only on error). To add an optional Explorer SendTo shortcut:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_sendto.ps1
powershell -ExecutionPolicy Bypass -File scripts\install_sendto.ps1 -Uninstall
```

## Embedding

### CMake

```cmake
include(FetchContent)
FetchContent_Declare(
    dxbc2hlsl
    GIT_REPOSITORY https://github.com/mqhaji/dxbc2hlsl.git
    GIT_TAG main
)
FetchContent_MakeAvailable(dxbc2hlsl)

target_link_libraries(your_target PRIVATE dxbc2hlsl::lib) # or dxbc2hlsl::shared
```

Or after `cmake --install build --prefix <dir>`:

```cmake
find_package(dxbc2hlsl CONFIG REQUIRED)
target_link_libraries(your_target PRIVATE dxbc2hlsl::lib) # or dxbc2hlsl::shared
```

### C++20 API

```cpp
#include <dxbc2hlsl/dxbc2hlsl.h>

dxbc2hlsl::Options opts;
opts.mode = dxbc2hlsl::Mode::READABLE;
dxbc2hlsl::Result res = dxbc2hlsl::Decompile(dxbc_bytes, opts);
if (res.ok) {
    // res.hlsl, res.target_profile, res.entry_point
}
```

`Inspect(dxbc_bytes)` and `ExtractDebugSources(dxbc_bytes)` are also declared in `<dxbc2hlsl/dxbc2hlsl.h>`.

### C ABI

Link `dxbc2hlsl_lib.lib` statically, or define `DXBC2HLSL_USE_DLL` when linking against `dxbc2hlsl.dll` (`dxbc2hlsl.lib`):

```c
#define DXBC2HLSL_USE_DLL
#include <dxbc2hlsl/dxbc2hlsl_c.h>

dxbc2hlsl_options_t opts = dxbc2hlsl_default_options();
dxbc2hlsl_result_t res = {0};
if (dxbc2hlsl_decompile(data, size, &opts, &res)) {
    /* res.hlsl (res.hlsl_len bytes), res.target_profile, res.entry_point */
}
dxbc2hlsl_free_result(&res);
```

`dxbc2hlsl_inspect()` and `dxbc2hlsl_extract_source()` are also declared in `<dxbc2hlsl/dxbc2hlsl_c.h>`.

## Building & Testing

```powershell
cmake -S . -B build
cmake --build build --config Release -- /m:4
ctest --test-dir build -C Release --output-on-failure

# Equivalence suite (196 tests, 0 ULP on WARP)
powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -Milestone 0 -Jobs 4
powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -Milestone 0 -Jobs 4 -DecompileMode exact
powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -Milestone 0 -Jobs 4 -DoubleRoundtrip

# CLI integration tests
powershell -ExecutionPolicy Bypass -File tests\cli_test.ps1

# Optional D3D12 hardware pass
powershell -ExecutionPolicy Bypass -File tests\verify.ps1 -Milestone 0 -Hardware

# Optional game shader corpus check (set DXBC2HLSL_{DSDC,AFOP,MGSV}_DIR)
powershell -ExecutionPolicy Bypass -File tests\corpus_check.ps1 -PerGame 400 -VerifyPerGame 30
```

Release builds write PDBs to `bin\Release\dxbc2hlsl.pdb` and `bin\Release\dxbc2hlsl_dll.pdb`.

## Verification

| Game (Engine / Shader Model) | Decompiled | FXC `/O3` Validated | WARP (0 ULP) |
| --- | --- | --- | --- |
| Death Stranding DC (Decima, SM 5.1) | 400 / 400 | 300 / 300 (`0` `X4000`) | 30 / 30 EXACT (`/Gis`) |
| Avatar: Frontiers of Pandora (Snowdrop, SM 5.1) | 400 / 400 | 30 / 30 | 0 FAIL |
| Metal Gear Solid V (Fox, SM 5.0 + `SDBG`) | 1,624 / 1,624 | 1,624 / 1,624 (`0` `X4000`) | 80 / 80 0-ULP (`/Gis`)* |
| Quantum Break (Northlight, SM 5.0) | 1,352 / 1,352 | 1,352 / 1,352 (`0` `X4000`) | 247 / 247 EXACT (0 FAIL)† |
| Mirror's Edge Catalyst (Frostbite, SM 5.0) | 13,356 / 13,356 | 13,356 / 13,356 (`0` `X4000`) | 239 / 239 EXACT (0 FAIL)† |
| Grand Theft Auto V (RAGE, SM 4.0 / 4.1 / 5.0) | 4,221 / 4,221 | 4,221 / 4,221 (`0` `X4000`) | 60 / 60 EXACT (`/O3`) |

\* All verified 0-ULP (`0` mismatches, `0` ULP, `0.0` max abs diff) on synthetic WARP inputs under `/O3 /Gis`.

† Excluded shaders on synthetic WARP inputs fail or hang identically on `orig vs orig` (3 QB BVH traversal shaders, 2 MEC infinite-loop shaders, and 9 MEC multi-threaded atomic shaders whose output depends on thread scheduling order).

Every push and pull request to `main` builds Release x64 with `Ninja` + `sccache`, verifies both PDBs, runs `ctest`, `--version`, `cmake --install`/`find_package` smoke tests, `cli_test.ps1`, and the 196-test WARP suite in `readable`, `exact`, and `-DoubleRoundtrip` modes, plus a parallel Ubuntu job running `clang-format --dry-run --Werror`, `clang-tidy`, Linux build, `ctest`, `find_package` smoke tests, `cli_test.ps1`, and `unit_tests` under ASan + UBSan. Windows builds upload `dxbc2hlsl-win64.zip` with `SHA256SUMS.txt` (published to the rolling [latest release](https://github.com/mqhaji/dxbc2hlsl/releases/latest) on pushes to `main` and as a workflow artifact on pull requests; see [`.github/workflows/ci.yml`](.github/workflows/ci.yml)).

## License

MIT License. See [LICENSE](LICENSE).
