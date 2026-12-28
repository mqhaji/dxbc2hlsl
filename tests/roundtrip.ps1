param(
    [string]$Decompiler = "$PSScriptRoot\..\bin\Release\CMD_Decompiler.exe",
    [string]$Fxc = "fxc.exe",
    [string]$WarpVerify = "$PSScriptRoot\..\bin\Release\warp_verify.exe"
)

$ErrorActionPreference = "Stop"
$dir = "$PSScriptRoot\..\build\roundtrip"
New-Item -ItemType Directory -Path $dir -Force | Out-Null

function Get-ShaderSignature([string]$Listing) {
    $rows = foreach ($line in Get-Content -LiteralPath $Listing) {
        if ($line -match '^// (Input|Output|Patch Constant) signature:') { $stage = $Matches[1] }
        if ($stage -and $line -match '^// \w+\s+\d+\s+[xyzw]+\s+\d+\s+\w+\s+\w+') {
            "$stage " + (($line -split '\s+')[1..6] -join ' ')
        }
    }
    ($rows | Sort-Object) -join "|"
}

$cases = @(
    @("vs_4_0", "vs"),
    @("ps_5_0", "ps"),
    @("cs_5_0", "cs"),
    @("ps_4_1", "outline"),
    @("ps_5_0", "mask"),
    @("vs_5_0", "packed"),
    @("vs_5_0", "split"),
    @("ps_5_0", "colorScalePS"),
    @("ps_5_0", "bits"),
    @("ps_5_0", "indexedMin"),
    @("ps_5_0", "combinedSampler"),
    @("ps_5_0", "packedPS"),
    @("ps_5_1", "table"),
    @("cs_5_1", "minPrecisionAbs"),
    @("cs_5_0", "wordcopy"),
    @("ps_5_0", "cleanBranch"),
    @("cs_5_0", "cleanThreadId"),
    @("cs_5_0", "msadTest"),
    @("cs_5_0", "doubleTest"),
    @("ps_5_0", "tiledStatusTest"),
    @("gs_5_0", "multiStreamGS"),
    @("ps_5_1", "rovTest"),
    @("ps_5_1", "unboundedTable"),
    @("ps_5_0", "eq_float_math"),
    @("cs_5_0", "eq_int_bitops"),
    @("cs_5_0", "eq_flow_and_splits"),
    @("cs_5_0", "eq_double_ops"),
    @("ps_5_0", "eq_textures_all"),
    @("cs_5_0", "eq_uav_tgsm_atomics"),
    @("vs_5_0", "eq_vs_packed"),
    @("ps_5_0", "eq_ps_mrt_depth"),
    @("gs_5_0", "eq_gs_multistream"),
    @("ps_5_1", "eq_sm51_spaces"),
    @("ps_5_1", "eq_sm51_unbounded"),
    @("ps_5_1", "eq_sm51_rov"),
    @("cs_5_1", "eq_sm51_minprec"),
    @("ps_5_0", "eq_sm51_tiled"),
    @("ps_5_0", "eq_discard_live_cmp"),
    @("cs_5_0", "eq_word_to_float_index"),
    @("ps_5_0", "eq_eval_and_fma"),
    @("cs_5_0", "eq_swapc_and_int_uav"),
    @("cs_5_0", "eq_signed_atomics"),
    @("cs_5_0", "eq_mixed_atomic"),
    @("ds_5_0", "eq_ds_tri"),
    @("ds_5_0", "eq_ds_quad"),
    @("hs_5_0", "eq_hs_tri"),
    @("hs_5_0", "eq_hs_quad"),
    @("hs_5_0", "eq_hs_passthrough"),
    @("cs_5_0", "eq_mixed_tgsm_atomic"),
    @("cs_5_0", "eq_subroutine_call"),
    @("cs_5_0", "eq_double_lanes"),
    @("vs_5_0", "eq_vs_clip_cull"),
    @("ps_5_0", "eq_ps_packed_sysval"),
    @("gs_5_1", "eq_gs_51"),
    @("ds_5_1", "eq_ds_51"),
    @("hs_5_1", "eq_hs_51"),
    @("cs_5_0", "eq_imm_atomics_and_raw_tgsm"),
    @("cs_5_0", "eq_bufinfo_and_textures_extra"),
    @("cs_5_0", "eq_alu_bit_and_ctrl"),
    @("gs_5_0", "eq_gs_instanced"),
    @("hs_5_0", "eq_hs_isoline"),
    @("ds_5_0", "eq_ds_isoline"),
    @("ps_5_0", "eq_ps_earlyz"),
    @("ps_5_0", "eq_ps_depth_ge"),
    @("ps_5_0", "eq_ps_interface"),
    @("ps_4_0", "eq_ps_40_deriv"),
    @("gs_4_0", "eq_gs_40_emit_cut"),
    @("ps_5_0", "eq_ps_deriv_sat_and_gather_po"),
    @("ps_5_0", "eq_ps_tiled_all_and_double_absneg"),
    @("cs_5_0", "eq_cs_matrices_x0_neg_switch"),
    @("hs_5_0", "eq_hs_join_phase"),
    @("cs_5_1", "eq_cs_sm51_uav_arrays"),
    @("ps_5_0", "eq_ps_uint_rt_depth_le"),
    @("ps_5_0", "eq_ps_interface_array"),
    @("vs_5_1", "eq_vs51_int_and_arrays"),
    @("gs_5_0", "eq_gs_lineadj_vp_rt"),
    @("gs_5_0", "eq_gs_triadj_points"),
    @("ps_5_0", "eq_ps_minprec_mix"),
    @("cs_5_0", "eq_cs_doubles_adv"),
    @("cs_5_0", "eq_cs_append_consume"),
    @("cs_5_1", "eq_cs_sm51_counter_arr"),
    @("cs_5_0", "eq_cs_nested_sb"),
    @("cs_5_0", "eq_cs_multi_x_and_sub"),
    @("hs_5_0", "eq_hs_int_x0"),
    @("ps_5_0", "eq_ps_uint_f16_target")
)
$warpPairs = New-Object System.Collections.Generic.List[string]
foreach ($case in $cases) {
    $profile, $entry = $case
    $source = if ($entry.StartsWith("eq_")) { "equivalence.hlsl" } elseif ($entry.Length -eq 2) { "roundtrip.hlsl" } else { "edgecases.hlsl" }
    foreach ($mode in "full", "stripped") {
        $file = "$dir\$entry-$profile-$mode.cso"
        $flags = @()
        if ($mode -eq "stripped") { $flags += "/Qstrip_reflect" }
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
        & $Fxc /nologo /T $profile /E $entry @flags /Fc "$file.asm" /Fo $file "$PSScriptRoot\$source"
        if ($LASTEXITCODE -ne 0) { throw "Failed to compile $file" }
        & $Decompiler -D -V $file
        if ($LASTEXITCODE -ne 0) { throw "Failed to round-trip $file" }

        $path = [IO.Path]::ChangeExtension($file, "hlsl")
        $optFlags = @()
        if ($entry -eq "unboundedTable" -or $entry -eq "eq_sm51_unbounded") { $optFlags += "/enable_unbounded_descriptor_tables" }
        & $Fxc /nologo /T $profile /O3 @optFlags /Fc "$file.new.asm" /Fo "$file.new.cso" $path
        if ($LASTEXITCODE -ne 0) { throw "Failed to optimize $path" }
        $warpPairs.Add("$file`t$file.new.cso")
        if ($entry -eq "eq_ps_deriv_sat_and_gather_po") {
            $newAsm = Get-Content -LiteralPath "$file.new.asm" -Raw
            if ($newAsm -notmatch 'dmul \[precise' -or $newAsm -notmatch 'dadd \[precise') {
                throw "Lost [precise] modifier on double ops in $file.new.asm"
            }
        }
        if ($entry -eq "eq_ps_interface" -or $entry -eq "eq_ps_interface_array") {
            $newAsm = Get-Content -LiteralPath "$file.new.asm" -Raw
            if ($newAsm -notmatch 'dcl_interface\b' -or $newAsm -notmatch '\bfcall\b') {
                throw "Lost D3D11 dynamic shader linkage instructions in $file.new.asm"
            }
            if ($entry -eq "eq_ps_interface" -and $newAsm -notmatch 'dcl_interface_dynamicindexed\b') {
                throw "Lost dcl_interface_dynamicindexed in $file.new.asm"
            }
        }
        if ($entry -eq "eq_cs_matrices_x0_neg_switch") {
            $hlslCheck = Get-Content -LiteralPath $path -Raw
            if ($hlslCheck -notmatch 'uint4 x0\[4\]') {
                throw "Did not declare integer indexable temp x0 as uint4 in $file"
            }
            $newAsm = Get-Content -LiteralPath "$file.new.asm" -Raw
            if ($newAsm -notmatch 'mov x0\[0\]\.x, l\(1\)') {
                throw "Denorm-flushed integer literal in x0[0].x in $file.new.asm"
            }
        }
        if ($entry -eq "eq_hs_join_phase") {
            $newAsm = Get-Content -LiteralPath "$file.new.asm" -Raw
            if ($newAsm -notmatch 'hs_join_phase') {
                throw "Lost hs_join_phase in $file.new.asm"
            }
            if ($newAsm -match 'vicp\[0\]\[1\]\.y') {
                throw "Constant-folded dynamic vicp index in hs_fork_phase to vicp[0][1].y in $file.new.asm"
            }
        }
        $signature = Get-ShaderSignature "$file.asm"
        if (!$signature -and !$profile.StartsWith("cs_")) { throw "No signature in $file.asm" }
        if ($signature -ne (Get-ShaderSignature "$file.new.asm")) {
            throw "Changed input or output registers in $file"
        }
        $hlsl = Get-Content -LiteralPath $path -Raw
        if ($entry -eq "colorScalePS" -and $mode -eq "full" -and $hlsl -notmatch 'float3 ColorScale : packoffset\(c4\.y\)') {
            throw "Lost the float3 after a packed bool in $file"
        }
        if ($hlsl -match "Created with 3Dmigoto|#define cmp\s+-|\n  return;\s*}\s*$") {
            throw "Unexpected header, comparison macro or trailing return in $file"
        }
        if ($entry -eq "outline" -and $mode -eq "full" -and $hlsl -notmatch '-\s*float2\(outlineThinFade\.x, outlineThinMax\)') {
            throw "Lost a lane in the packed constant buffer swizzle in $file"
        }
        if ($entry -eq "ps" -and $mode -eq "full" -and ($hlsl -cnotmatch 'SamplerState linearSampler :' -or $hlsl -cnotmatch 'source\.Sample\(linearSampler,' -or $hlsl -cnotmatch 'cbuffer Params :')) {
            throw "Lost reflected resource names in $file"
        }
        if ($entry -eq "table" -and $mode -eq "full" -and ($hlsl -cnotmatch 'param\[3\] : register' -or $hlsl -cnotmatch 'param\[1\]\.data' -or $hlsl -cnotmatch 'SamplerState samp :')) {
            throw "Lost reflected descriptor names in $file"
        }
        if ($entry -eq "combinedSampler" -and $mode -eq "full" -and ($hlsl -cnotmatch 'legacy : register\(t' -or $hlsl -cnotmatch 'SamplerComparisonState legacy_s :' -or $hlsl -cnotmatch 'SamplerState legacy_s_ :')) {
            throw "Combined sampler hid a reflected resource in $file"
        }
        if ($entry -eq "indexedMin" -and $hlsl -notmatch 'float4 x\d+\[4\] = \(float4\[4\]\)0;') {
            throw "Missing initializer for array filled by a loop in $file"
        }
        if ($entry -eq "mask" -and ($hlsl -match 'int2\(0\.5' -or $hlsl -notmatch '0\.5,\s*0\.25')) {
            throw "Truncated a float select in $file"
        }
        if ($entry -eq "minPrecisionAbs" -and $hlsl -notmatch 'max\(abs\([^)]+\),\s*abs\([^)]+\)\)') {
            throw "Lost an absolute value around a minimum-precision operand in $file"
        }
        if ($entry -eq "wordcopy" -and (Get-Content -LiteralPath "$file.new.asm" -Raw) -notmatch "movc r\d\.\w, r\d\.\w, l\(1\), l\(0\)") {
            throw "Flushed a small integer copied between word registers in $file"
        }
        if ($entry -eq "table" -and ($hlsl -notmatch 'NonUniformResourceIndex' -or $hlsl -notmatch '\[3\] : register\(b2, space1\)')) {
            throw "Lost a descriptor index or binding in $file"
        }
        if ($entry -eq "cleanBranch") {
            if ($hlsl -match '\buint4\s+r') { throw "Over-promoted float branch temp to uint4 in $file" }
            if ($hlsl -match 'asfloatbits\(\s*asuint\(') { throw "Wrapped float movc in asfloatbits in $file" }
            if ($hlsl -match 'float3\(0\.03125,0\.03125,0\.03125\)') { throw "Failed to collapse scalar broadcast literal in $file" }
            if ($hlsl -match '\+ -') { throw "Emitted '+ -' instead of '-' in $file" }
            if ($hlsl -match '#define cmp') { throw "Did not fuse dead-after-use comparison in $file" }
        }
        if ($entry -eq "cleanThreadId") {
            if ($hlsl -notmatch 'uint3\s+\w+\s*:\s*SV_DispatchThreadID') { throw "Did not emit native uint3 SV_DispatchThreadID in $file" }
            if ($hlsl -match 'in_vThreadID|float3\s+vThreadID\s*=\s*asfloatbits') { throw "Wrapped SV_DispatchThreadID in asfloatbits in $file" }
            if ($hlsl -match '\buint4\s+r') { throw "Over-promoted block-local integer index temp to uint4 in $file" }
            if ($hlsl -match 'float3\(0\.03125,0\.03125,0\.03125\)') { throw "Failed to collapse scalar broadcast literal in $file" }
            if ($hlsl -match '\[asint\(vThreadID') { throw "Emitted redundant asint() on native uint subscript in $file" }
            if ($hlsl -match '#define cmp') { throw "Did not fuse dead-after-use comparison in $file" }
        }
        if ($entry -eq "msadTest" -and $hlsl -notmatch 'msad4\(') {
            throw "Did not emit msad4 in $file"
        }
        if ($entry -eq "doubleTest" -and $hlsl -notmatch 'asdouble\(') {
            throw "Did not emit double ops in $file"
        }
        if ($entry -eq "tiledStatusTest" -and $hlsl -notmatch 'CheckAccessFullyMapped\(') {
            throw "Did not emit CheckAccessFullyMapped in $file"
        }
        if ($entry -eq "multiStreamGS" -and ($hlsl -notmatch 'm0\.Append\(' -or $hlsl -notmatch 'm1\.Append\(')) {
            throw "Lost multi-stream GS output in $file"
        }
        if ($entry -eq "rovTest" -and ($hlsl -notmatch 'RasterizerOrderedTexture2D' -or $hlsl -notmatch 'SV_InnerCoverage' -or $hlsl -notmatch 'SV_StencilRef')) {
            throw "Lost ROV or conservative rasterization semantics in $file"
        }
        if ($entry -eq "unboundedTable" -and ($hlsl -notmatch '\[\] : register\(t0, space2\)' -or $hlsl -notmatch 'NonUniformResourceIndex')) {
            throw "Lost unbounded descriptor array binding in $file"
        }
    }
}

# Verify that source comments stay opt-in and that the compiler ignores the entire footer.
$debugFile = "$dir\embedded.cso"
$debugPath = [IO.Path]::ChangeExtension($debugFile, "hlsl")
& $Fxc /nologo /T ps_5_0 /E ps /Zi /Fo $debugFile "$PSScriptRoot\roundtrip.hlsl"
if ($LASTEXITCODE) { throw "Failed to compile debug shader" }
& $Decompiler -D $debugFile
if ($LASTEXITCODE) { throw "Failed to decompile debug shader" }
$plain = Get-Content -LiteralPath $debugPath -Raw
& $Decompiler -D -V --debug-source $debugFile
if ($LASTEXITCODE) { throw "Failed to decompile with debug source" }
$annotated = Get-Content -LiteralPath $debugPath -Raw
if (!$annotated.StartsWith($plain) -or $plain.Contains("Embedded source:") -or $annotated -notmatch '(?m)^// Embedded source: .*roundtrip.hlsl' -or $annotated -notmatch '(?m)^// float4 ps\(') {
    throw "Lost original shader source or changed regular decompilation"
}
if ($annotated.Substring($plain.Length) -match '(?m)^(?!//)[^\r\n]') {
    throw "Embedded shader source escaped its comments"
}

# Verify assembled edge-case SM 5.0 opcodes (uaddc, usubb, umul hi-word, umad, dmov, continuec, callc, retc).
$asmTemplateFull = "$dir\asm_edge_ops_template_full.cso"
$asmTemplateStripped = "$dir\asm_edge_ops_template_stripped.cso"
& $Fxc /nologo /T cs_5_0 /E eq_asm_edge_ops_template /DEQ_ASM_EDGE_OPS_TEMPLATE=1 /Fo $asmTemplateFull "$PSScriptRoot\equivalence.hlsl"
if ($LASTEXITCODE -ne 0) { throw "Failed to compile asm_edge_ops full template" }
& $Fxc /nologo /T cs_5_0 /E eq_asm_edge_ops_template /DEQ_ASM_EDGE_OPS_TEMPLATE=1 /Qstrip_reflect /Fo $asmTemplateStripped "$PSScriptRoot\equivalence.hlsl"
if ($LASTEXITCODE -ne 0) { throw "Failed to compile asm_edge_ops stripped template" }
foreach ($mode in "full", "stripped") {
    $asmFile = "$dir\asm_edge_ops-cs_5_0-$mode.cso"
    $asmBin = "$dir\asm_edge_ops-cs_5_0-$mode.bin"
    $asmCopy = "$dir\asm_edge_ops-cs_5_0-$mode.asm"
    Copy-Item -LiteralPath "$PSScriptRoot\asm_edge_ops.asm" -Destination $asmCopy -Force
    $asmTemplate = if ($mode -eq "full") { $asmTemplateFull } else { $asmTemplateStripped }
    & $Decompiler -a --copy-reflection $asmTemplate $asmCopy
    if ($LASTEXITCODE -ne 0) { throw "Failed to assemble $asmCopy" }
    Move-Item -LiteralPath $asmBin -Destination $asmFile -Force
    & $Decompiler -D -V $asmFile
    if ($LASTEXITCODE -ne 0) { throw "Failed to round-trip $asmFile" }
    $path = [IO.Path]::ChangeExtension($asmFile, "hlsl")
    & $Fxc /nologo /T cs_5_0 /O3 /Fc "$asmFile.new.asm" /Fo "$asmFile.new.cso" $path
    if ($LASTEXITCODE -ne 0) { throw "Failed to optimize $path" }
    $warpPairs.Add("$asmFile`t$asmFile.new.cso")
}

# Smoke-test additional CLI modes (-d, -x, --disassemble-ms, -j 2, -o).
$cliDir = "$dir\cli_smoke"
if (Test-Path -LiteralPath $cliDir) { Remove-Item -Recurse -Force -LiteralPath $cliDir }
New-Item -ItemType Directory -Path $cliDir -Force | Out-Null
& $Decompiler -d -o $cliDir "$dir\ps-ps_5_0-full.cso"
if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "$cliDir\ps-ps_5_0-full.asm")) { throw "CLI -d failed" }
& $Decompiler -x -o $cliDir "$dir\ps-ps_5_0-full.cso"
if ($LASTEXITCODE -ne 0 -or (Get-Content -LiteralPath "$cliDir\ps-ps_5_0-full.asm" -Raw) -notmatch '// 0000') { throw "CLI -x failed" }
& $Decompiler --disassemble-ms -o $cliDir "$dir\ps-ps_5_0-full.cso"
if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "$cliDir\ps-ps_5_0-full.msasm")) { throw "CLI --disassemble-ms failed" }
& $Decompiler -D -V -j 2 -o $cliDir "$dir\vs-vs_4_0-full.cso" "$dir\cs-cs_5_0-full.cso"
if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath "$cliDir\vs-vs_4_0-full.hlsl") -or !(Test-Path -LiteralPath "$cliDir\cs-cs_5_0-full.hlsl")) { throw "CLI -D -V -j 2 -o failed" }

if (Test-Path -LiteralPath $WarpVerify) {
    $pairsFile = "$dir\warp_pairs.tsv"
    $warpPairs | Set-Content -LiteralPath $pairsFile -Encoding ascii
    & $WarpVerify --batch $pairsFile --jobs 1 --low-priority --log "$dir\warp_verify.log"
    if ($LASTEXITCODE -ne 0) { throw "D3D12 WARP 1:1 equivalence check failed" }
}
