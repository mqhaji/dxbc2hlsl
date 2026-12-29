[CmdletBinding()]
param(
    [string]$Decompiler = "",
    [string]$Fxc = "",
    [string]$WarpVerify = "",
    [int]$Milestone = 0,
    [string]$Filter = "",
    [ValidateSet("both", "full", "stripped")][string]$Mode = "both",
    [ValidateSet("readable", "exact")][string]$DecompileMode = "readable",
    [switch]$DoubleRoundtrip,
    [switch]$Hardware,
    [switch]$StopOnFail,
    [int]$Jobs = 1,
    [int]$WarpJobs = 1,
    [switch]$SkipOrigCompile
)

if (-not $Decompiler) {
    $Decompiler = Join-Path $PSScriptRoot "..\bin\Release\dxbc2hlsl.exe"
}
if (-not $WarpVerify) {
    $WarpVerify = Join-Path $PSScriptRoot "..\bin\Release\warp_verify.exe"
}

if (-not $Fxc) {
    $kitRoot = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\bin"
    if (Test-Path -LiteralPath $kitRoot) {
        $Fxc = Get-ChildItem -LiteralPath $kitRoot -Filter "fxc.exe" -Recurse -ErrorAction SilentlyContinue |
            Where-Object { $_.Directory.Name -eq "x64" } |
            Sort-Object FullName -Descending |
            Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $Fxc) {
        $cmd = Get-Command "fxc.exe" -ErrorAction SilentlyContinue
        if ($cmd) { $Fxc = $cmd.Source }
    }
    if (-not $Fxc) {
        throw "fxc.exe not found. Pass -Fxc <path> or install the Windows 10/11 SDK."
    }
}

$ErrorActionPreference = "Continue"
$scriptRoot = $PSScriptRoot
$dir = "$PSScriptRoot\..\build\verify"
New-Item -ItemType Directory -Path $dir -Force | Out-Null

function Get-ShaderSignature([string]$Listing) {
    if (-not (Test-Path -LiteralPath $Listing)) { return "" }
    $stage = ""
    $rows = foreach ($line in Get-Content -LiteralPath $Listing) {
        if ($line -match '^// (Input|Output|Patch Constant) signature:') { $stage = $Matches[1] }
        if ($stage -and $line -match '^// \w+\s+\d+\s+[xyzw]+\s+\d+\s+\w+\s+\w+') {
            "$stage " + (($line -split '\s+')[1..6] -join ' ')
        }
    }
    ($rows | Sort-Object) -join "|"
}

# Format: @(milestone, profile, entry, kind)  kind: "hlsl" | "fixture"
$cases = @(
    # Milestone 1: core VS/PS/CS ALU, cbuffers, basic control flow, signatures (26 * 2 = 52)
    @(1, "vs_4_0", "vs", "hlsl"),
    @(1, "ps_5_0", "ps", "hlsl"),
    @(1, "cs_5_0", "cs", "hlsl"),
    @(1, "ps_5_0", "mask", "hlsl"),
    @(1, "vs_5_0", "packed", "hlsl"),
    @(1, "vs_5_0", "split", "hlsl"),
    @(1, "ps_5_0", "colorScalePS", "hlsl"),
    @(1, "ps_5_0", "bits", "hlsl"),
    @(1, "ps_5_0", "packedPS", "hlsl"),
    @(1, "cs_5_0", "wordcopy", "hlsl"),
    @(1, "ps_5_0", "cleanBranch", "hlsl"),
    @(1, "cs_5_0", "cleanThreadId", "hlsl"),
    @(1, "ps_5_0", "eq_float_math", "hlsl"),
    @(1, "cs_5_0", "eq_int_bitops", "hlsl"),
    @(1, "cs_5_0", "eq_flow_and_splits", "hlsl"),
    @(1, "vs_5_0", "eq_vs_packed", "hlsl"),
    @(1, "ps_5_0", "eq_ps_mrt_depth", "hlsl"),
    @(1, "ps_5_0", "eq_discard_live_cmp", "hlsl"),
    @(1, "cs_5_0", "eq_word_to_float_index", "hlsl"),
    @(1, "cs_5_0", "eq_alu_bit_and_ctrl", "hlsl"),
    @(1, "vs_5_0", "eq_vs_clip_cull", "hlsl"),
    @(1, "ps_5_0", "eq_ps_packed_sysval", "hlsl"),
    @(1, "ps_5_0", "eq_ps_earlyz", "hlsl"),
    @(1, "ps_5_0", "eq_ps_depth_ge", "hlsl"),
    @(1, "ps_5_0", "eq_ps_uint_rt_depth_le", "hlsl"),
    @(1, "ps_5_0", "eq_ps_uint_f16_target", "hlsl"),

    # Milestone 2: textures, samplers, UAVs, TGSM, atomics, raw/structured/counter buffers (12 * 2 = 24)
    @(2, "cs_5_0", "msadTest", "hlsl"),
    @(2, "ps_5_0", "eq_textures_all", "hlsl"),
    @(2, "cs_5_0", "eq_uav_tgsm_atomics", "hlsl"),
    @(2, "ps_5_0", "eq_eval_and_fma", "hlsl"),
    @(2, "cs_5_0", "eq_swapc_and_int_uav", "hlsl"),
    @(2, "cs_5_0", "eq_signed_atomics", "hlsl"),
    @(2, "cs_5_0", "eq_mixed_atomic", "hlsl"),
    @(2, "cs_5_0", "eq_mixed_tgsm_atomic", "hlsl"),
    @(2, "cs_5_0", "eq_imm_atomics_and_raw_tgsm", "hlsl"),
    @(2, "cs_5_0", "eq_bufinfo_and_textures_extra", "hlsl"),
    @(2, "cs_5_0", "eq_cs_append_consume", "hlsl"),
    @(2, "cs_5_0", "eq_cs_nested_sb", "hlsl"),

    # Milestone 3: SM 5.1 spaces/arrays/ROVs/min16/tiled/counters, indexable temps, precise (18 * 2 = 36)
    @(3, "ps_5_1", "table", "hlsl"),
    @(3, "cs_5_1", "minPrecisionAbs", "hlsl"),
    @(3, "ps_5_0", "tiledStatusTest", "hlsl"),
    @(3, "ps_5_1", "rovTest", "hlsl"),
    @(3, "ps_5_1", "unboundedTable", "hlsl"),
    @(3, "ps_5_0", "indexedMin", "hlsl"),
    @(3, "ps_5_1", "eq_sm51_spaces", "hlsl"),
    @(3, "ps_5_1", "eq_sm51_unbounded", "hlsl"),
    @(3, "ps_5_1", "eq_sm51_rov", "hlsl"),
    @(3, "cs_5_1", "eq_sm51_minprec", "hlsl"),
    @(3, "ps_5_0", "eq_sm51_tiled", "hlsl"),
    @(3, "ps_5_0", "eq_ps_deriv_sat_and_gather_po", "hlsl"),
    @(3, "cs_5_0", "eq_cs_matrices_x0_neg_switch", "hlsl"),
    @(3, "cs_5_1", "eq_cs_sm51_uav_arrays", "hlsl"),
    @(3, "vs_5_1", "eq_vs51_int_and_arrays", "hlsl"),
    @(3, "ps_5_0", "eq_ps_minprec_mix", "hlsl"),
    @(3, "cs_5_1", "eq_cs_sm51_counter_arr", "hlsl"),
    @(3, "cs_5_0", "eq_cs_multi_x_and_sub", "hlsl"),

    # Milestone 4: doubles, GS, HS, DS, subroutines, IFCE, SM 4.0/4.1, asm_edge_ops fixtures (30 * 2 = 60)
    @(4, "ps_4_1", "outline", "hlsl"),
    @(4, "ps_5_0", "combinedSampler", "hlsl"),
    @(4, "cs_5_0", "doubleTest", "hlsl"),
    @(4, "gs_5_0", "multiStreamGS", "hlsl"),
    @(4, "cs_5_0", "eq_double_ops", "hlsl"),
    @(4, "gs_5_0", "eq_gs_multistream", "hlsl"),
    @(4, "ds_5_0", "eq_ds_tri", "hlsl"),
    @(4, "ds_5_0", "eq_ds_quad", "hlsl"),
    @(4, "hs_5_0", "eq_hs_tri", "hlsl"),
    @(4, "hs_5_0", "eq_hs_quad", "hlsl"),
    @(4, "hs_5_0", "eq_hs_passthrough", "hlsl"),
    @(4, "cs_5_0", "eq_subroutine_call", "hlsl"),
    @(4, "cs_5_0", "eq_double_lanes", "hlsl"),
    @(4, "gs_5_1", "eq_gs_51", "hlsl"),
    @(4, "ds_5_1", "eq_ds_51", "hlsl"),
    @(4, "hs_5_1", "eq_hs_51", "hlsl"),
    @(4, "gs_5_0", "eq_gs_instanced", "hlsl"),
    @(4, "hs_5_0", "eq_hs_isoline", "hlsl"),
    @(4, "ds_5_0", "eq_ds_isoline", "hlsl"),
    @(4, "ps_5_0", "eq_ps_interface", "hlsl"),
    @(4, "ps_4_0", "eq_ps_40_deriv", "hlsl"),
    @(4, "gs_4_0", "eq_gs_40_emit_cut", "hlsl"),
    @(4, "ps_5_0", "eq_ps_tiled_all_and_double_absneg", "hlsl"),
    @(4, "hs_5_0", "eq_hs_join_phase", "hlsl"),
    @(4, "ps_5_0", "eq_ps_interface_array", "hlsl"),
    @(4, "gs_5_0", "eq_gs_lineadj_vp_rt", "hlsl"),
    @(4, "gs_5_0", "eq_gs_triadj_points", "hlsl"),
    @(4, "cs_5_0", "eq_cs_doubles_adv", "hlsl"),
    @(4, "hs_5_0", "eq_hs_int_x0", "hlsl"),
    @(4, "ps_4_0", "eq_ps_40_tex_mrt_depth", "hlsl"),
    @(4, "vs_4_0", "eq_vs_40_int_skin_clip", "hlsl"),
    @(4, "ps_4_1", "eq_ps_41_msaa_gather_cov", "hlsl"),
    @(4, "vs_4_1", "eq_vs_41_packed_flow", "hlsl"),
    @(4, "gs_4_1", "eq_gs_41_adj_rt", "hlsl"),
    @(4, "cs_4_0", "eq_cs_40_raw_tgsm", "hlsl"),
    @(4, "cs_4_1", "eq_cs_41_struct_tgsm", "hlsl"),
    @(4, "cs_5_0", "eq_cs_uav_resinfo", "hlsl"),
    @(4, "cs_5_0", "eq_cs_double2_dmovc", "hlsl"),
    @(4, "cs_5_0", "eq_cs_bitfield_and_vec_shift", "hlsl"),
    @(4, "ps_5_0", "eq_ps_sdbg_debug_info", "hlsl"),
    @(4, "cs_5_0", "eq_cs_barriers", "hlsl"),
    @(4, "cs_5_0", "asm_edge_ops", "fixture")
)

$modes = if ($Mode -eq "both") { @("full", "stripped") } else { @($Mode) }

$workItems = New-Object System.Collections.Generic.List[object]
foreach ($case in $cases) {
    $ms, $profile, $entry, $kind = $case
    if ($Milestone -gt 0 -and $ms -gt $Milestone) { continue }
    foreach ($m in $modes) {
        $id = "$entry-$profile-$m"
        if ($Filter -and ($id -notmatch $Filter)) { continue }
        $workItems.Add([pscustomobject]@{
            Profile = $profile
            Entry   = $entry
            Kind    = $kind
            Mode    = $m
            Id      = $id
        })
    }
}

$selectedCount = $workItems.Count
$origCompileFail = 0
$decompileFail = 0
$fxcRecompileFail = 0
$sigMismatch = 0
$structuralFail = 0
$failures = New-Object System.Collections.Generic.List[string]
$warpPairs = New-Object System.Collections.Generic.List[string]

$useParallel = ($Jobs -gt 1 -and $PSVersionTable.PSVersion.Major -ge 7 -and -not $StopOnFail)
if ($useParallel) {
    $results = $workItems | ForEach-Object -ThrottleLimit $Jobs -Parallel {
        $ErrorActionPreference = "Continue"
        function Get-Sig([string]$Listing) {
            if (-not (Test-Path -LiteralPath $Listing)) { return "" }
            $stage = ""
            $rows = foreach ($line in Get-Content -LiteralPath $Listing) {
                if ($line -match '^// (Input|Output|Patch Constant) signature:') { $stage = $Matches[1] }
                if ($stage -and $line -match '^// \w+\s+\d+\s+[xyzw]+\s+\d+\s+\w+\s+\w+') {
                    "$stage " + (($line -split '\s+')[1..6] -join ' ')
                }
            }
            ($rows | Sort-Object) -join "|"
        }

        $profile = $_.Profile
        $entry = $_.Entry
        $kind = $_.Kind
        $m = $_.Mode
        $id = $_.Id
        $dir = $using:dir
        $Fxc = $using:Fxc
        $Decompiler = $using:Decompiler
        $sRoot = $using:scriptRoot
        $skipOrig = $using:SkipOrigCompile
        $decMode = $using:DecompileMode
        $doubleRt = $using:DoubleRoundtrip
        $modeArgs = if ($decMode -eq "exact") { @("--mode", "exact") } else { @() }

        $file = "$dir\$id.cso"
        $origAsm = "$file.asm"
        $hlslPath = "$dir\$id.hlsl"
        $newCso = "$file.new.cso"
        $newAsm = "$file.new.asm"
        $hlsl2Path = "$file.r2.hlsl"
        $newCso2 = "$file.r2.cso"
        $newAsm2 = "$file.r2.asm"
        Remove-Item -LiteralPath $hlslPath, $newCso, $newAsm, $hlsl2Path, $newCso2, $newAsm2 -ErrorAction SilentlyContinue

        $res = [pscustomobject]@{
            OrigFail   = 0
            DecompFail = 0
            FxcFail    = 0
            SigFail    = 0
            StructFail = 0
            Failures   = New-Object System.Collections.Generic.List[string]
            WarpPair   = ""
        }

        if (-not ($skipOrig -and (Test-Path -LiteralPath $file) -and (Test-Path -LiteralPath $origAsm))) {
            if ($kind -eq "fixture") {
                $fixture = "$sRoot\fixtures\$id.cso"
                if (-not (Test-Path -LiteralPath $fixture)) {
                    $res.OrigFail = 1
                    $res.Failures.Add("FIXTURE_MISSING`t$id")
                    return $res
                }
                Copy-Item -LiteralPath $fixture -Destination $file -Force
                & $Fxc /nologo /dumpbin /Fc $origAsm $file 2>&1 | Out-Null
            } else {
                $source = if ($entry.StartsWith("eq_")) { "shaders\equivalence.hlsl" } elseif ($entry.Length -eq 2) { "shaders\roundtrip.hlsl" } else { "shaders\edgecases.hlsl" }
                $flags = @()
                if ($m -eq "stripped") { $flags += "/Qstrip_reflect" }
                if ($entry -eq "eq_ps_sdbg_debug_info" -and $m -eq "full") { $flags += "/Zi" }
                if ($entry -eq "combinedSampler") { $flags += "/Gec", "/DLEGACY_SAMPLER=1" }
                if ($entry -eq "cs") { $flags += "/DCOMPUTE=1" }
                if ($entry.StartsWith("eq_")) {
                    $flags += "/D$($entry.ToUpper())=1"
                    if ($entry -eq "eq_sm51_unbounded") { $flags += "/enable_unbounded_descriptor_tables" }
                } else {
                    if ($profile.EndsWith("_5_1")) { $flags += "/DMODEL51=1" }
                    if ($entry -eq "doubleTest") { $flags += "/DDOUBLE_TEST=1" }
                    if ($entry -eq "tiledStatusTest") { $flags += "/DTILED_STATUS_TEST=1" }
                    if ($entry -eq "multiStreamGS") { $flags += "/DMULTISTREAM_GS=1" }
                    if ($entry -eq "rovTest") { $flags += "/DROV_TEST=1" }
                    if ($entry -eq "unboundedTable") { $flags += "/DUNBOUNDED_TABLE=1", "/enable_unbounded_descriptor_tables" }
                }
                & $Fxc /nologo /T $profile /E $entry @flags /Fc $origAsm /Fo $file "$sRoot\$source" 2>&1 | Out-Null
                if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $file)) {
                    $res.OrigFail = 1
                    $res.Failures.Add("ORIG_COMPILE_FAIL`t$id")
                    return $res
                }
            }
        }

        $decOut = & $Decompiler $file @modeArgs -o $hlslPath 2>&1
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $hlslPath)) {
            $res.DecompFail = 1
            $msg = ($decOut -join " ") -replace "\s+", " "
            $res.Failures.Add("DECOMPILE_FAIL`t$id`t$msg")
            return $res
        }

        $optFlags = @()
        if ($entry -eq "unboundedTable" -or $entry -eq "eq_sm51_unbounded") { $optFlags += "/enable_unbounded_descriptor_tables" }
        $fxcOut = & $Fxc /nologo /T $profile /E main /O3 @optFlags /Fc $newAsm /Fo $newCso $hlslPath 2>&1
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $newCso)) {
            $res.FxcFail = 1
            $msg = ($fxcOut | Where-Object { $_ -match "error " } | Select-Object -First 2) -join " | "
            $res.Failures.Add("FXC_RECOMPILE_FAIL`t$id`t$msg")
            return $res
        }

        $sigOrig = Get-Sig $origAsm
        $sigNew = Get-Sig $newAsm
        if ((-not $sigOrig -and -not $profile.StartsWith("cs_")) -or ($sigOrig -ne $sigNew)) {
            $res.SigFail = 1
            $res.Failures.Add("SIG_MISMATCH`t$id")
        }

        $newAsmText = Get-Content -LiteralPath $newAsm -Raw
        $hlslText = Get-Content -LiteralPath $hlslPath -Raw
        $structErr = ""
        if ($entry -eq "eq_ps_deriv_sat_and_gather_po" -and ($newAsmText -notmatch 'dmul \[precise' -or $newAsmText -notmatch 'dadd \[precise')) {
            $structErr = "Lost [precise] modifier on double ops"
        } elseif (($entry -eq "eq_ps_interface" -or $entry -eq "eq_ps_interface_array") -and ($newAsmText -notmatch 'dcl_interface\b' -or $newAsmText -notmatch '\bfcall\b')) {
            $structErr = "Lost D3D11 IFCE dynamic shader linkage instructions"
        } elseif ($entry -eq "eq_ps_interface" -and $newAsmText -notmatch 'dcl_interface_dynamicindexed\b') {
            $structErr = "Lost dcl_interface_dynamicindexed"
        } elseif ($entry -eq "eq_cs_matrices_x0_neg_switch" -and ($hlslText -notmatch 'uint4 x0\[4\]' -or $newAsmText -notmatch 'mov x0\[0\]\.x, l\(1\)')) {
            $structErr = "Integer indexable temp x0 denorm-flushed or not uint4"
        } elseif ($entry -eq "eq_hs_join_phase" -and ($newAsmText -notmatch 'hs_join_phase' -or $newAsmText -match 'vicp\[0\]\[1\]\.y')) {
            $structErr = "Lost hs_join_phase or folded dynamic vicp index"
        } elseif ($entry -eq "eq_ps_sdbg_debug_info" -and $m -eq "full" -and $decMode -eq "readable" -and $hlslText -notmatch '// Source:') {
            $structErr = "Missing /Zi debug // Source: header"
        }
        if ($structErr) {
            $res.StructFail = 1
            $res.Failures.Add("STRUCTURAL_FAIL`t$id`t$structErr")
        }

        if ($doubleRt) {
            $decOut2 = & $Decompiler $newCso @modeArgs -o $hlsl2Path 2>&1
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $hlsl2Path)) {
                $res.DecompFail = 1
                $msg = ($decOut2 -join " ") -replace "\s+", " "
                $res.Failures.Add("DECOMPILE_R2_FAIL`t$id`t$msg")
                return $res
            }
            $fxcOut2 = & $Fxc /nologo /T $profile /E main /O3 @optFlags /Fc $newAsm2 /Fo $newCso2 $hlsl2Path 2>&1
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $newCso2)) {
                $res.FxcFail = 1
                $msg = ($fxcOut2 | Where-Object { $_ -match "error " } | Select-Object -First 2) -join " | "
                $res.Failures.Add("FXC_R2_FAIL`t$id`t$msg")
                return $res
            }
            $sigNew2 = Get-Sig $newAsm2
            if ((-not $sigOrig -and -not $profile.StartsWith("cs_")) -or ($sigOrig -ne $sigNew2)) {
                $res.SigFail = 1
                $res.Failures.Add("SIG_R2_MISMATCH`t$id")
            }
            $res.WarpPair = "$file`t$newCso2"
        } else {
            $res.WarpPair = "$file`t$newCso"
        }
        return $res
    }

    foreach ($r in $results) {
        $origCompileFail += $r.OrigFail
        $decompileFail += $r.DecompFail
        $fxcRecompileFail += $r.FxcFail
        $sigMismatch += $r.SigFail
        $structuralFail += $r.StructFail
        foreach ($f in $r.Failures) { $failures.Add($f) }
        if ($r.WarpPair) { $warpPairs.Add($r.WarpPair) }
    }
} else {
    $modeArgs = if ($DecompileMode -eq "exact") { @("--mode", "exact") } else { @() }
    foreach ($item in $workItems) {
        $profile = $item.Profile
        $entry = $item.Entry
        $kind = $item.Kind
        $m = $item.Mode
        $id = $item.Id

        $file = "$dir\$id.cso"
        $origAsm = "$file.asm"
        $hlslPath = "$dir\$id.hlsl"
        $newCso = "$file.new.cso"
        $newAsm = "$file.new.asm"
        $hlsl2Path = "$file.r2.hlsl"
        $newCso2 = "$file.r2.cso"
        $newAsm2 = "$file.r2.asm"
        Remove-Item -LiteralPath $hlslPath, $newCso, $newAsm, $hlsl2Path, $newCso2, $newAsm2 -ErrorAction SilentlyContinue

        if (-not ($SkipOrigCompile -and (Test-Path -LiteralPath $file) -and (Test-Path -LiteralPath $origAsm))) {
            if ($kind -eq "fixture") {
                $fixture = "$PSScriptRoot\fixtures\$id.cso"
                if (-not (Test-Path -LiteralPath $fixture)) {
                    $origCompileFail++
                    $failures.Add("FIXTURE_MISSING`t$id")
                    if ($StopOnFail) { break }
                    continue
                }
                Copy-Item -LiteralPath $fixture -Destination $file -Force
                & $Fxc /nologo /dumpbin /Fc $origAsm $file 2>&1 | Out-Null
            } else {
                $source = if ($entry.StartsWith("eq_")) { "shaders\equivalence.hlsl" } elseif ($entry.Length -eq 2) { "shaders\roundtrip.hlsl" } else { "shaders\edgecases.hlsl" }
                $flags = @()
                if ($m -eq "stripped") { $flags += "/Qstrip_reflect" }
                if ($entry -eq "eq_ps_sdbg_debug_info" -and $m -eq "full") { $flags += "/Zi" }
                if ($entry -eq "combinedSampler") { $flags += "/Gec", "/DLEGACY_SAMPLER=1" }
                if ($entry -eq "cs") { $flags += "/DCOMPUTE=1" }
                if ($entry.StartsWith("eq_")) {
                    $flags += "/D$($entry.ToUpper())=1"
                    if ($entry -eq "eq_sm51_unbounded") { $flags += "/enable_unbounded_descriptor_tables" }
                } else {
                    if ($profile.EndsWith("_5_1")) { $flags += "/DMODEL51=1" }
                    if ($entry -eq "doubleTest") { $flags += "/DDOUBLE_TEST=1" }
                    if ($entry -eq "tiledStatusTest") { $flags += "/DTILED_STATUS_TEST=1" }
                    if ($entry -eq "multiStreamGS") { $flags += "/DMULTISTREAM_GS=1" }
                    if ($entry -eq "rovTest") { $flags += "/DROV_TEST=1" }
                    if ($entry -eq "unboundedTable") { $flags += "/DUNBOUNDED_TABLE=1", "/enable_unbounded_descriptor_tables" }
                }
                & $Fxc /nologo /T $profile /E $entry @flags /Fc $origAsm /Fo $file "$PSScriptRoot\$source" 2>&1 | Out-Null
                if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $file)) {
                    $origCompileFail++
                    $failures.Add("ORIG_COMPILE_FAIL`t$id")
                    if ($StopOnFail) { break }
                    continue
                }
            }
        }

        $decOut = & $Decompiler $file @modeArgs -o $hlslPath 2>&1
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $hlslPath)) {
            $decompileFail++
            $msg = ($decOut -join " ") -replace "\s+", " "
            $failures.Add("DECOMPILE_FAIL`t$id`t$msg")
            if ($StopOnFail) { break }
            continue
        }

        $optFlags = @()
        if ($entry -eq "unboundedTable" -or $entry -eq "eq_sm51_unbounded") { $optFlags += "/enable_unbounded_descriptor_tables" }
        $fxcOut = & $Fxc /nologo /T $profile /E main /O3 @optFlags /Fc $newAsm /Fo $newCso $hlslPath 2>&1
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $newCso)) {
            $fxcRecompileFail++
            $msg = ($fxcOut | Where-Object { $_ -match "error " } | Select-Object -First 2) -join " | "
            $failures.Add("FXC_RECOMPILE_FAIL`t$id`t$msg")
            if ($StopOnFail) { break }
            continue
        }

        $sigOrig = Get-ShaderSignature $origAsm
        $sigNew = Get-ShaderSignature $newAsm
        if ((-not $sigOrig -and -not $profile.StartsWith("cs_")) -or ($sigOrig -ne $sigNew)) {
            $sigMismatch++
            $failures.Add("SIG_MISMATCH`t$id")
        }

        $newAsmText = Get-Content -LiteralPath $newAsm -Raw
        $hlslText = Get-Content -LiteralPath $hlslPath -Raw
        $structErr = ""
        if ($entry -eq "eq_ps_deriv_sat_and_gather_po" -and ($newAsmText -notmatch 'dmul \[precise' -or $newAsmText -notmatch 'dadd \[precise')) {
            $structErr = "Lost [precise] modifier on double ops"
        } elseif (($entry -eq "eq_ps_interface" -or $entry -eq "eq_ps_interface_array") -and ($newAsmText -notmatch 'dcl_interface\b' -or $newAsmText -notmatch '\bfcall\b')) {
            $structErr = "Lost D3D11 IFCE dynamic shader linkage instructions"
        } elseif ($entry -eq "eq_ps_interface" -and $newAsmText -notmatch 'dcl_interface_dynamicindexed\b') {
            $structErr = "Lost dcl_interface_dynamicindexed"
        } elseif ($entry -eq "eq_cs_matrices_x0_neg_switch" -and ($hlslText -notmatch 'uint4 x0\[4\]' -or $newAsmText -notmatch 'mov x0\[0\]\.x, l\(1\)')) {
            $structErr = "Integer indexable temp x0 denorm-flushed or not uint4"
        } elseif ($entry -eq "eq_hs_join_phase" -and ($newAsmText -notmatch 'hs_join_phase' -or $newAsmText -match 'vicp\[0\]\[1\]\.y')) {
            $structErr = "Lost hs_join_phase or folded dynamic vicp index"
        } elseif ($entry -eq "eq_ps_sdbg_debug_info" -and $m -eq "full" -and $DecompileMode -eq "readable" -and $hlslText -notmatch '// Source:') {
            $structErr = "Missing /Zi debug // Source: header"
        }
        if ($structErr) {
            $structuralFail++
            $failures.Add("STRUCTURAL_FAIL`t$id`t$structErr")
        }

        if ($DoubleRoundtrip) {
            $decOut2 = & $Decompiler $newCso @modeArgs -o $hlsl2Path 2>&1
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $hlsl2Path)) {
                $decompileFail++
                $msg = ($decOut2 -join " ") -replace "\s+", " "
                $failures.Add("DECOMPILE_R2_FAIL`t$id`t$msg")
                if ($StopOnFail) { break }
                continue
            }
            $fxcOut2 = & $Fxc /nologo /T $profile /E main /O3 @optFlags /Fc $newAsm2 /Fo $newCso2 $hlsl2Path 2>&1
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $newCso2)) {
                $fxcRecompileFail++
                $msg = ($fxcOut2 | Where-Object { $_ -match "error " } | Select-Object -First 2) -join " | "
                $failures.Add("FXC_R2_FAIL`t$id`t$msg")
                if ($StopOnFail) { break }
                continue
            }
            $sigNew2 = Get-ShaderSignature $newAsm2
            if ((-not $sigOrig -and -not $profile.StartsWith("cs_")) -or ($sigOrig -ne $sigNew2)) {
                $sigMismatch++
                $failures.Add("SIG_R2_MISMATCH`t$id")
            }
            $warpPairs.Add("$file`t$newCso2")
        } else {
            $warpPairs.Add("$file`t$newCso")
        }
        if ($StopOnFail -and $failures.Count -gt 0) { break }
    }
}

$pairsFile = "$dir\verify_pairs.tsv"
Set-Content -Path $pairsFile -Value $warpPairs

$warpExit = 0
$warpSummary = "WARP: skipped (0 compilable pairs)"
$warpExact = 0
$warpFail = 0
$warpSkip = 0
if ($warpPairs.Count -gt 0) {
    $wvJobs = if ($WarpJobs -gt 1) { $WarpJobs } else { 1 }
    $wvArgs = @("--batch", $pairsFile, "--jobs", "$wvJobs", "--max-ulp", "0", "--refactor-ulp", "0")
    if ($Jobs -le 1) { $wvArgs += "--low-priority" }
    if ($Hardware) { $wvArgs += "--hardware" }
    $wvOut = & $WarpVerify @wvArgs 2>&1
    $warpExit = $LASTEXITCODE
    foreach ($ln in $wvOut) {
        if ($ln -match "^(FAIL|SKIP)\t") { Write-Host $ln }
        if ($ln -match "^SUMMARY:\s+total=(\d+)\s+EXACT=(\d+)\s+EXACT_NAN=(\d+)\s+EXACT_MIN16=(\d+)\s+ULP_OK=(\d+)\s+FAIL=(\d+)\s+SKIP=(\d+)") {
            $warpSummary = $ln
            $warpExact = [int]$Matches[2]
            $warpFail = [int]$Matches[6]
            $warpSkip = [int]$Matches[7]
        }
    }
    if ($warpExit -ne 0 -or $warpSummary -like "WARP: skipped*") {
        Write-Host "warp_verify exit=$warpExit output:"
        foreach ($ln in ($wvOut | Select-Object -First 40)) { Write-Host "  $ln" }
    }
}

foreach ($f in $failures | Select-Object -First 30) { Write-Host $f }
if ($failures.Count -gt 30) { Write-Host "... ($($failures.Count - 30) more failures truncated)" }

$label = if ($Hardware) { "HW" } else { "WARP" }
Write-Host ("SCORECARD [{0} M={1}]: selected={2} orig_fail={3} decomp_fail={4} fxc_fail={5} sig_fail={6} struct_fail={7} warp_pairs={8} exact={9} warp_fail={10} skip={11}" -f `
    $label, $Milestone, $selectedCount, $origCompileFail, $decompileFail, $fxcRecompileFail, $sigMismatch, $structuralFail, $warpPairs.Count, $warpExact, $warpFail, $warpSkip)
Write-Host $warpSummary

$nonRuntimeFails = $origCompileFail + $decompileFail + $fxcRecompileFail + $sigMismatch + $structuralFail
$skipAllowed = if ($Hardware) { 4 } else { 0 }
if ($selectedCount -eq 0 -or $nonRuntimeFails -gt 0 -or $warpFail -gt 0 -or $warpSkip -gt $skipAllowed -or $warpExit -ne 0) {
    exit 1
}
exit 0
