[CmdletBinding()]
param(
    [string]$Decompiler = "",
    [string]$Fxc = "",
    [switch]$SkipValidate
)

$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $PSScriptRoot
if (-not $Decompiler) {
    if ($IsLinux -or $IsMacOS) {
        $Decompiler = Join-Path $repoRoot "bin/dxbc2hlsl"
    } else {
        $Decompiler = Join-Path $repoRoot "bin\Release\dxbc2hlsl.exe"
    }
}
if (-not (Test-Path -LiteralPath $Decompiler)) {
    throw "Decompiler binary not found: $Decompiler"
}
$Decompiler = (Resolve-Path -LiteralPath $Decompiler).Path

if (-not $Fxc -and -not ($IsLinux -or $IsMacOS)) {
    $kitRoot = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
    if (Test-Path -LiteralPath $kitRoot) {
        $Fxc = Get-ChildItem -LiteralPath $kitRoot -Filter "fxc.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Directory.Name -eq "x64" } |
            Sort-Object FullName -Descending |
            Select-Object -First 1 -ExpandProperty FullName
    }
}

$script:Passed = 0
$script:Failed = 0

function Assert-True([bool]$Condition, [string]$Name, [string]$Detail = "") {
    if ($Condition) {
        $script:Passed++
    } else {
        $script:Failed++
        Write-Host "FAIL: $Name $(if ($Detail) { "($Detail)" } else { '' })"
    }
}

function Invoke-Cli([string[]]$CliArgs) {
    $prevErr = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $stdout = & $Decompiler @CliArgs 2>&1
        $code = $LASTEXITCODE
        return [pscustomobject]@{
            ExitCode = $code
            Output   = ($stdout -join "`n")
        }
    } finally {
        $ErrorActionPreference = $prevErr
    }
}

function Write-FakeDxil([string]$Path) {
    # Minimal 48-byte DXBC container containing one 'DXIL' chunk.
    $bytes = New-Object byte[] 48
    [Text.Encoding]::ASCII.GetBytes("DXBC").CopyTo($bytes, 0)
    [BitConverter]::GetBytes([uint32]1).CopyTo($bytes, 20)
    [BitConverter]::GetBytes([uint32]48).CopyTo($bytes, 24)
    [BitConverter]::GetBytes([uint32]1).CopyTo($bytes, 28)
    [BitConverter]::GetBytes([uint32]36).CopyTo($bytes, 32)
    [Text.Encoding]::ASCII.GetBytes("DXIL").CopyTo($bytes, 36)
    [BitConverter]::GetBytes([uint32]4).CopyTo($bytes, 40)
    [IO.File]::WriteAllBytes($Path, $bytes)
}

function Write-FakeDx9([string]$Path) {
    # Minimal ps_3_0 token stream ending in END (0x0000FFFF).
    [byte[]]$bytes = @(
        0x00, 0x03, 0xFF, 0xFF,
        0x01, 0x00, 0x00, 0x00,
        0xFF, 0xFF, 0x00, 0x00
    )
    [IO.File]::WriteAllBytes($Path, $bytes)
}

function Write-FakeSdbgDxbc([string]$BaseCsoPath, [string]$Path, [string]$SourceText, [string]$FileName) {
    # Clone a valid DXBC container and append an SDBG chunk holding embedded source text.
    $base = [IO.File]::ReadAllBytes($BaseCsoPath)
    $origChunkCount = [BitConverter]::ToUInt32($base, 28)
    $srcBytes = [Text.Encoding]::ASCII.GetBytes($SourceText)
    $nameBytes = [Text.Encoding]::ASCII.GetBytes($FileName)
    $headerSize = 84
    $fileEntrySize = 16
    $ascii = New-Object byte[] ($nameBytes.Length + $srcBytes.Length)
    $nameBytes.CopyTo($ascii, 0)
    $srcBytes.CopyTo($ascii, $nameBytes.Length)
    $sdbg = New-Object byte[] ($headerSize + $fileEntrySize + $ascii.Length)
    # Chunk offsets matching ExtractSdbgSources (src/dxbc/spdb.cpp):
    # u32[0]=header_size, u32[5]=num_files, u32[6]=files_rel, u32[20]=ascii_rel
    [BitConverter]::GetBytes([uint32]$headerSize).CopyTo($sdbg, 0)
    [BitConverter]::GetBytes([uint32]1).CopyTo($sdbg, 5 * 4)
    [BitConverter]::GetBytes([uint32]0).CopyTo($sdbg, 6 * 4)
    [BitConverter]::GetBytes([uint32]$fileEntrySize).CopyTo($sdbg, 20 * 4)
    [BitConverter]::GetBytes([uint32]0).CopyTo($sdbg, $headerSize + 0)
    [BitConverter]::GetBytes([uint32]$nameBytes.Length).CopyTo($sdbg, $headerSize + 4)
    [BitConverter]::GetBytes([uint32]$nameBytes.Length).CopyTo($sdbg, $headerSize + 8)
    [BitConverter]::GetBytes([uint32]$srcBytes.Length).CopyTo($sdbg, $headerSize + 12)
    $ascii.CopyTo($sdbg, $headerSize + $fileEntrySize)

    # Rebuild container: 32B header + (origChunkCount+1)*4 offset table + original chunk payloads + SDBG chunk.
    $oldTableEnd = 32 + [int]$origChunkCount * 4
    $payloadLen = $base.Length - $oldTableEnd
    $newTableEnd = $oldTableEnd + 4
    $sdbgOffset = $newTableEnd + $payloadLen
    $totalSize = $sdbgOffset + 8 + $sdbg.Length
    $out = New-Object byte[] $totalSize
    [Array]::Copy($base, 0, $out, 0, 32)
    [BitConverter]::GetBytes([uint32]$totalSize).CopyTo($out, 24)
    [BitConverter]::GetBytes([uint32]($origChunkCount + 1)).CopyTo($out, 28)
    for ($i = 0; $i -lt $origChunkCount; $i++) {
        $oldOff = [BitConverter]::ToUInt32($base, 32 + $i * 4)
        [BitConverter]::GetBytes([uint32]($oldOff + 4)).CopyTo($out, 32 + $i * 4)
    }
    [BitConverter]::GetBytes([uint32]$sdbgOffset).CopyTo($out, 32 + [int]$origChunkCount * 4)
    [Array]::Copy($base, $oldTableEnd, $out, $newTableEnd, $payloadLen)
    [Text.Encoding]::ASCII.GetBytes("SDBG").CopyTo($out, $sdbgOffset)
    [BitConverter]::GetBytes([uint32]$sdbg.Length).CopyTo($out, $sdbgOffset + 4)
    $sdbg.CopyTo($out, $sdbgOffset + 8)
    [IO.File]::WriteAllBytes($Path, $out)
}

$fixtureFull = Join-Path $repoRoot "tests\fixtures\asm_edge_ops-cs_5_0-full.cso"
$fixtureStripped = Join-Path $repoRoot "tests\fixtures\asm_edge_ops-cs_5_0-stripped.cso"
$tmpRoot = Join-Path $repoRoot "build\cli_test_tmp"

if (Test-Path -LiteralPath $tmpRoot) {
    Remove-Item -LiteralPath $tmpRoot -Recurse -Force
}
New-Item -ItemType Directory -Path $tmpRoot -Force | Out-Null

try {
    # 1. --version and -V
    foreach ($flag in @("--version", "-V")) {
        $r = Invoke-Cli @($flag)
        Assert-True ($r.ExitCode -eq 0 -and $r.Output.Trim() -match '^dxbc2hlsl \d+\.\d+\.\d+$') "$flag output" "exit=$($r.ExitCode) out=$($r.Output.Trim())"
    }

    # 2. Single file -> stdout
    $rStdout = Invoke-Cli @($fixtureFull)
    Assert-True ($rStdout.ExitCode -eq 0 -and $rStdout.Output -match 'void main\(') "single file stdout" "exit=$($rStdout.ExitCode)"

    # 3. Single file -> -o <file>
    $outSingle = Join-Path $tmpRoot "single.hlsl"
    $rOut = Invoke-Cli @($fixtureFull, "-o", $outSingle)
    Assert-True ($rOut.ExitCode -eq 0 -and (Test-Path -LiteralPath $outSingle)) "single file -o" "exit=$($rOut.ExitCode)"
    if (Test-Path -LiteralPath $outSingle) {
        $fileText = [IO.File]::ReadAllText($outSingle).Trim()
        Assert-True ($fileText.Replace("`r`n", "`n") -eq $rStdout.Output.Trim().Replace("`r`n", "`n")) "-o matches stdout"
    }

    # 4. --mode exact vs --mode readable
    $rExact = Invoke-Cli @($fixtureFull, "--mode", "exact")
    $rRead = Invoke-Cli @($fixtureFull, "--mode", "readable")
    Assert-True ($rExact.ExitCode -eq 0 -and $rExact.Output -match '= \((uint4|float4|int4)\)0;') "--mode exact emits zero-inits" "exit=$($rExact.ExitCode)"
    Assert-True ($rRead.ExitCode -eq 0 -and $rRead.Output -ne $rExact.Output) "--mode readable differs from exact" "exit=$($rRead.ExitCode)"

    # 5. --comments
    $rComments = Invoke-Cli @($fixtureFull, "--comments")
    Assert-True ($rComments.ExitCode -eq 0 -and $rComments.Output -match 'void main\(') "--comments" "exit=$($rComments.ExitCode)"

    # 6. --info and --info --json (full + stripped)
    $rInfo = Invoke-Cli @($fixtureFull, "--info")
    Assert-True ($rInfo.ExitCode -eq 0 -and $rInfo.Output -match 'cs_5_0') "--info text" "exit=$($rInfo.ExitCode)"
    $rJson = Invoke-Cli @($fixtureFull, "--info", "--json")
    Assert-True ($rJson.ExitCode -eq 0) "--info --json exit" "exit=$($rJson.ExitCode)"
    $jsonObj = $null
    try { $jsonObj = $rJson.Output | ConvertFrom-Json } catch {}
    Assert-True ($null -ne $jsonObj -and $jsonObj.profile -eq "cs_5_0" -and $jsonObj.stage -eq "cs" -and $jsonObj.hasRdef -eq $true -and $jsonObj.instructionCount -gt 0) "--info --json full fields"

    $rJsonS = Invoke-Cli @($fixtureStripped, "--info", "--json")
    $jsonS = $null
    try { $jsonS = $rJsonS.Output | ConvertFrom-Json } catch {}
    Assert-True ($rJsonS.ExitCode -eq 0 -and $null -ne $jsonS -and $jsonS.hasRdef -eq $false) "--info --json stripped hasRdef=false"

    # 7. --extract-source: missing SDBG exits nonzero; synthetic SDBG extracts cleanly (cross-platform!)
    $rNoSdbg = Invoke-Cli @($fixtureStripped, "--extract-source")
    Assert-True ($rNoSdbg.ExitCode -ne 0) "--extract-source missing SDBG exits nonzero" "exit=$($rNoSdbg.ExitCode)"

    $sdbgCso = Join-Path $tmpRoot "sdbg_synth.cso"
    $sdbgOut = Join-Path $tmpRoot "sdbg_synth.orig.hlsl"
    Write-FakeSdbgDxbc $fixtureStripped $sdbgCso "float4 HelperFn() { return 1.0; }`n" "C:\src\synth.hlsl"
    $rExtSynth = Invoke-Cli @($sdbgCso, "--extract-source", "-o", $sdbgOut)
    $extSynthText = if (Test-Path -LiteralPath $sdbgOut) { [IO.File]::ReadAllText($sdbgOut) } else { "" }
    Assert-True ($rExtSynth.ExitCode -eq 0 -and $extSynthText -match 'HelperFn') "--extract-source extracts SDBG source" "exit=$($rExtSynth.ExitCode)"

    # 8. Optional FXC /Zi SPDB debug-info, --no-debug-names, --validate tests
    if ($Fxc -and (Test-Path -LiteralPath $Fxc)) {
        $dbgSrc = Join-Path $tmpRoot "dbg_sample.hlsl"
        $dbgCso = Join-Path $tmpRoot "dbg_sample.cso"
        $dbgHlsl = Join-Path $tmpRoot "dbg_sample_decomp.hlsl"
        @'
cbuffer DbgCB : register(b0) { float4 tint; };
float3 HelperFn(float3 x) { return x * tint.xyz + 0.25; }
float4 main(float4 pos : SV_Position, float4 uv : TEXCOORD0) : SV_Target0 {
  return float4(HelperFn(uv.xyz), 1.0);
}
'@ | Set-Content -LiteralPath $dbgSrc -Encoding ASCII
        & $Fxc /nologo /T ps_5_0 /E main /Zi /Fo $dbgCso $dbgSrc 2>&1 | Out-Null
        Assert-True ($LASTEXITCODE -eq 0 -and (Test-Path -LiteralPath $dbgCso)) "FXC /Zi compile fixture"

        $rDbg = Invoke-Cli @($dbgCso)
        Assert-True ($rDbg.ExitCode -eq 0 -and $rDbg.Output -match '// Source:') "readable emits /Zi SPDB // Source: header" "exit=$($rDbg.ExitCode)"

        $rNoDbg = Invoke-Cli @($dbgCso, "--no-debug-names")
        Assert-True ($rNoDbg.ExitCode -eq 0 -and $rNoDbg.Output -notmatch '// Source:') "--no-debug-names suppresses // Source: header" "exit=$($rNoDbg.ExitCode)"

        if (-not $SkipValidate) {
            $rVal = Invoke-Cli @($dbgCso, "--validate", "-o", $dbgHlsl)
            Assert-True ($rVal.ExitCode -eq 0 -and (Test-Path -LiteralPath $dbgHlsl)) "--validate exits 0" "exit=$($rVal.ExitCode) out=$($rVal.Output)"
        }
    }

    # 9. Directory batch mode (in-place, -r -o, --stage, DXIL/DX9 skip)
    $batchDir = Join-Path $tmpRoot "batch"
    $subDir = Join-Path $batchDir "sub"
    $batchOut = Join-Path $tmpRoot "batch_out"
    New-Item -ItemType Directory -Path $subDir -Force | Out-Null
    Copy-Item -LiteralPath $fixtureFull -Destination (Join-Path $batchDir "top.cso")
    Copy-Item -LiteralPath $fixtureStripped -Destination (Join-Path $subDir "nested.cso")
    $fakeDxil = Join-Path $batchDir "skip_dxil.cso"
    $fakeDx9 = Join-Path $batchDir "skip_dx9.cso"
    Write-FakeDxil $fakeDxil
    Write-FakeDx9 $fakeDx9

    # Single-file DXIL / DX9 should fail cleanly with descriptive message
    $rDxil = Invoke-Cli @($fakeDxil)
    Assert-True ($rDxil.ExitCode -ne 0 -and $rDxil.Output -match 'Unsupported DXIL') "single DXIL rejected cleanly" "exit=$($rDxil.ExitCode) out=$($rDxil.Output)"
    $rDx9 = Invoke-Cli @($fakeDx9)
    Assert-True ($rDx9.ExitCode -ne 0 -and $rDx9.Output -match 'Unsupported DX9') "single DX9 rejected cleanly" "exit=$($rDx9.ExitCode) out=$($rDx9.Output)"

    # In-place directory batch skips DXIL & DX9, writes top.hlsl next to top.cso
    $rBatch = Invoke-Cli @($batchDir, "-j", "2")
    Assert-True ($rBatch.ExitCode -eq 0) "in-place dir batch exit 0" "exit=$($rBatch.ExitCode) out=$($rBatch.Output)"
    Assert-True (Test-Path -LiteralPath (Join-Path $batchDir "top.hlsl")) "in-place dir batch created top.hlsl"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $subDir "nested.hlsl"))) "non-recursive dir batch skipped sub/"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $batchDir "skip_dxil.hlsl"))) "dir batch skipped DXIL"
    Assert-True (-not (Test-Path -LiteralPath (Join-Path $batchDir "skip_dx9.hlsl"))) "dir batch skipped DX9"

    # Recursive + -o
    $rRec = Invoke-Cli @($batchDir, "-r", "-o", $batchOut, "-j", "2")
    Assert-True ($rRec.ExitCode -eq 0) "recursive -o dir batch exit 0" "exit=$($rRec.ExitCode) out=$($rRec.Output)"
    Assert-True (Test-Path -LiteralPath (Join-Path $batchOut "top.hlsl")) "recursive -o created top.hlsl"
    Assert-True (Test-Path -LiteralPath (Join-Path $batchOut "sub\nested.hlsl")) "recursive -o created sub/nested.hlsl"

    # --stage filter
    $stagePsOut = Join-Path $tmpRoot "stage_ps"
    $rStagePs = Invoke-Cli @($batchDir, "-r", "--stage", "ps", "-o", $stagePsOut)
    $psFiles = if (Test-Path -LiteralPath $stagePsOut) { @(Get-ChildItem -LiteralPath $stagePsOut -Filter "*.hlsl" -Recurse) } else { @() }
    Assert-True ($rStagePs.ExitCode -eq 0 -and $psFiles.Count -eq 0) "--stage ps excludes cs_5_0" "exit=$($rStagePs.ExitCode) count=$($psFiles.Count)"

    $stageCsOut = Join-Path $tmpRoot "stage_cs"
    $rStageCs = Invoke-Cli @($batchDir, "-r", "--stage", "cs", "-o", $stageCsOut)
    $csFiles = if (Test-Path -LiteralPath $stageCsOut) { @(Get-ChildItem -LiteralPath $stageCsOut -Filter "*.hlsl" -Recurse) } else { @() }
    Assert-True ($rStageCs.ExitCode -eq 0 -and $csFiles.Count -eq 2) "--stage cs includes both cs_5_0" "exit=$($rStageCs.ExitCode) count=$($csFiles.Count)"

    # 10. Error handling and -- separator
    $rMissing = Invoke-Cli @((Join-Path $tmpRoot "does_not_exist.cso"))
    Assert-True ($rMissing.ExitCode -ne 0) "missing input fails" "exit=$($rMissing.ExitCode)"

    $rBadMode = Invoke-Cli @($fixtureFull, "--mode", "bogus")
    Assert-True ($rBadMode.ExitCode -eq 2) "--mode bogus exits 2" "exit=$($rBadMode.ExitCode)"

    $rUnknown = Invoke-Cli @("--definitely-unknown-flag")
    Assert-True ($rUnknown.ExitCode -eq 2) "unknown flag exits 2" "exit=$($rUnknown.ExitCode)"

    $rMissingO = Invoke-Cli @($fixtureFull, "-o")
    Assert-True ($rMissingO.ExitCode -eq 2) "missing -o arg exits 2" "exit=$($rMissingO.ExitCode)"

    $rDashDash = Invoke-Cli @("--", $fixtureFull)
    Assert-True ($rDashDash.ExitCode -eq 0 -and $rDashDash.Output -match 'void main\(') "-- separator works" "exit=$($rDashDash.ExitCode)"
} finally {
    if (Test-Path -LiteralPath $tmpRoot) {
        Remove-Item -LiteralPath $tmpRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

Write-Host "CLI_TEST_SUMMARY: passed=$($script:Passed) failed=$($script:Failed)"
if ($script:Failed -gt 0) { exit 1 }
exit 0
