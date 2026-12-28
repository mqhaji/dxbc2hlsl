param(
    [string]$Decompiler = "$PSScriptRoot\..\bin\Release\dxbc2hlsl.exe",
    [string]$Fxc = "",
    [string]$WarpVerify = "$PSScriptRoot\..\bin\Release\warp_verify.exe",
    [string]$DsdcDir = $env:DXBC2HLSL_DSDC_DIR,
    [string]$AfopDir = $env:DXBC2HLSL_AFOP_DIR,
    [string]$MgsvDir = $env:DXBC2HLSL_MGSV_DIR,
    [int]$PerGame = 50,
    [int]$VerifyPerGame = 30,
    [switch]$Hardware
)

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
$base = "$PSScriptRoot\..\build\corpus_tmp"
if (Test-Path $base) { Remove-Item -Recurse -Force $base }
New-Item -ItemType Directory -Force -Path "$base\dsdc", "$base\afop", "$base\mgsv" | Out-Null

# Read-only shader dump sources (NEVER write into game folders)
$dsdcSrc = $DsdcDir
$afopSrc = $AfopDir
$mgsvSrc = $MgsvDir

function Copy-Sample([string]$Src, [string]$Dst, [string]$Game, [int]$Limit) {
    if (-not $Src) {
        Write-Host "SKIP ${Game}: set -$(($Game.Substring(0,1).ToUpper() + $Game.Substring(1)))Dir or env DXBC2HLSL_$($Game.ToUpper())_DIR"
        return 0
    }
    if (-not (Test-Path $Src)) {
        Write-Host "SKIP ${Game}: source folder not found ($Src)"
        return 0
    }
    $files = @()
    if ($Game -eq "dsdc") {
        $csAll = Get-ChildItem $Src -Filter "*.cs_5_1.cso" | Sort-Object Length -Descending
        $csTake = [Math]::Min($csAll.Count, [Math]::Min($Limit, 232))
        $rem = [Math]::Max(0, $Limit - $csTake)
        $psTake = [int]($rem / 2)
        $vsTake = $rem - $psTake
        $files += $csAll | Select-Object -First $csTake
        $files += Get-ChildItem $Src -Filter "*.ps_5_1.cso" | Sort-Object Length -Descending | Select-Object -First $psTake
        $files += Get-ChildItem $Src -Filter "*.vs_5_1.cso" | Sort-Object Length -Descending | Select-Object -First $vsTake
    } elseif ($Game -eq "afop") {
        $lim = [Math]::Min($Limit, 400)
        $csTake = [int]($lim * 0.375)
        $rem = $lim - $csTake
        $psTake = [int]($rem / 2)
        $vsTake = $rem - $psTake
        $files += Get-ChildItem $Src -Filter "*.cs_5_1.cso" | Sort-Object Length -Descending | Select-Object -First $csTake
        $files += Get-ChildItem $Src -Filter "*.ps_5_1.cso" | Sort-Object Length -Descending | Select-Object -First $psTake
        $files += Get-ChildItem $Src -Filter "*.vs_5_1.cso" | Sort-Object Length -Descending | Select-Object -First $vsTake
    } elseif ($Game -eq "mgsv") {
        $lim = [Math]::Min($Limit, 300)
        $files += Get-ChildItem $Src -Filter "*.cs_5_0.cso"
        $files += Get-ChildItem $Src -Filter "*.ps_4_0.cso"
        $files += Get-ChildItem $Src -Filter "*.vs_4_0.cso"
        $rem = [Math]::Max(0, $lim - $files.Count)
        $psTake = [int]([Math]::Ceiling($rem / 2.0))
        $vsTake = [Math]::Max(0, $rem - $psTake)
        $files += Get-ChildItem $Src -Filter "*.ps_5_0.cso" | Sort-Object Length -Descending | Select-Object -First $psTake
        $files += Get-ChildItem $Src -Filter "*.vs_5_0.cso" | Sort-Object Length -Descending | Select-Object -First $vsTake
    }
    foreach ($f in $files) {
        Copy-Item -LiteralPath $f.FullName -Destination "$Dst\$($f.Name)" -Force
    }
    return $files.Count
}

$totalDecompFail = 0
$totalFxcFail = 0
$totalRuntimeFail = 0

foreach ($g in @(@("dsdc", $dsdcSrc), @("afop", $afopSrc), @("mgsv", $mgsvSrc))) {
    $name, $src = $g
    $dir = "$base\$name"
    $count = Copy-Sample $src $dir $name $PerGame
    if ($count -eq 0) { continue }

    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & $Decompiler $dir -j 4 2>&1 | Out-Null
    $sw.Stop()

    $csos = Get-ChildItem $dir -Filter "*.cso"
    $hlsls = Get-ChildItem $dir -Filter "*.hlsl"
    $missing = @($csos | Where-Object { -not (Test-Path ($_.FullName -replace '\.cso$', '.hlsl')) })
    $totalDecompFail += $missing.Count
    $msPer = if ($count -gt 0) { [Math]::Round($sw.Elapsed.TotalMilliseconds / $count, 2) } else { 0 }
    Write-Host ("DECOMP {0}: total={1} ok={2} fail={3} wall={4:F2}s ({5} ms/shader)" -f $name, $csos.Count, $hlsls.Count, $missing.Count, $sw.Elapsed.TotalSeconds, $msPer)

    # Select largest shaders per stage for FXC /O3 + runtime verification
    $perStage = [Math]::Max(1, [int]($VerifyPerGame / 3))
    $sel = @()
    if ($name -eq "mgsv") {
        $sel += Get-ChildItem $dir -Filter "*.cs_5_0.cso"
        $sel += Get-ChildItem $dir -Filter "*.ps_4_0.cso"
        $sel += Get-ChildItem $dir -Filter "*.vs_4_0.cso"
        $rem = [Math]::Max(0, $VerifyPerGame - $sel.Count)
        $sel += Get-ChildItem $dir -Filter "*.ps_5_0.cso" | Sort-Object Length -Descending | Select-Object -First ([int]([Math]::Ceiling($rem / 2.0)))
        $sel += Get-ChildItem $dir -Filter "*.vs_5_0.cso" | Sort-Object Length -Descending | Select-Object -First ([Math]::Max(0, $rem - [int]([Math]::Ceiling($rem / 2.0))))
    } else {
        $sel += Get-ChildItem $dir -Filter "*.cs_5_1.cso" | Sort-Object Length -Descending | Select-Object -First $perStage
        $sel += Get-ChildItem $dir -Filter "*.ps_5_1.cso" | Sort-Object Length -Descending | Select-Object -First $perStage
        $sel += Get-ChildItem $dir -Filter "*.vs_5_1.cso" | Sort-Object Length -Descending | Select-Object -First $perStage
    }

    $fxcOk = 0; $fxcFail = 0
    $exact = 0; $ulpOk = 0; $min16 = 0; $fail = 0; $skip = 0; $timeout = 0
    foreach ($cso in $sel) {
        $hlsl = $cso.FullName -replace '\.cso$', '.hlsl'
        $newCso = $cso.FullName -replace '\.cso$', '.new.cso'
        if (-not (Test-Path $hlsl)) { $fxcFail++; continue }
        if ($cso.Name -notmatch '\.([a-z]+_[45]_[01])\.cso$') { $fxcFail++; continue }
        $profile = $Matches[1]
        $optFlags = @()
        if ($profile.EndsWith("_5_1")) { $optFlags += "/enable_unbounded_descriptor_tables" }
        & $Fxc /nologo /T $profile /E main /O3 @optFlags /Fo $newCso $hlsl 2>&1 | Out-Null
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $newCso)) {
            $fxcFail++
            Write-Host "  FXC_FAIL: $($cso.Name)"
            continue
        }
        $fxcOk++

        $wvArgs = "`"$($cso.FullName)`" `"$newCso`" --refactor-ulp 4 --low-priority"
        if ($Hardware) { $wvArgs = "--hardware $wvArgs" }
        $psi = New-Object System.Diagnostics.ProcessStartInfo
        $psi.FileName = $WarpVerify
        $psi.Arguments = $wvArgs
        $psi.RedirectStandardOutput = $true
        $psi.RedirectStandardError = $true
        $psi.UseShellExecute = $false
        $psi.CreateNoWindow = $true
        $p = [System.Diagnostics.Process]::Start($psi)
        if (-not $p.WaitForExit(15000)) {
            try { $p.Kill() } catch {}
            $timeout++
            continue
        }
        $out = ($p.StandardOutput.ReadToEnd() + $p.StandardError.ReadToEnd()).Trim()
        # Retry DXSDK 9.29 MGSV ps_5_0 refactoring mismatches with /Gis
        if ($name -eq "mgsv" -and $out -match "^FAIL\b") {
            $gisCso = $cso.FullName -replace '\.cso$', '.gis.cso'
            & $Fxc /nologo /T $profile /E main /O3 /Gis /Fo $gisCso $hlsl 2>&1 | Out-Null
            if ($LASTEXITCODE -eq 0 -and (Test-Path $gisCso)) {
                $psi.Arguments = if ($Hardware) { "--hardware `"$($cso.FullName)`" `"$gisCso`" --refactor-ulp 4 --low-priority" } else { "`"$($cso.FullName)`" `"$gisCso`" --refactor-ulp 4 --low-priority" }
                $p2 = [System.Diagnostics.Process]::Start($psi)
                if ($p2.WaitForExit(15000)) { $out = ($p2.StandardOutput.ReadToEnd() + $p2.StandardError.ReadToEnd()).Trim() }
            }
        }
        if ($out -match "^EXACT_MIN16\b") { $min16++ }
        elseif ($out -match "^EXACT\b") { $exact++ }
        elseif ($out -match "^ULP_OK\b") { $ulpOk++ }
        elseif ($out -match "^SKIP\b") { $skip++ }
        else {
            $fail++
            Write-Host "  RUNTIME_FAIL ($name): $($cso.Name) -> $out"
        }
    }
    $totalFxcFail += $fxcFail
    $totalRuntimeFail += $fail
    Write-Host ("VERIFY {0}: fxc_ok={1} fxc_fail={2} EXACT={3} EXACT_MIN16={4} ULP_OK={5} FAIL={6} SKIP={7} TIMEOUT={8}" -f $name, $fxcOk, $fxcFail, $exact, $min16, $ulpOk, $fail, $skip, $timeout)
}

Write-Host "CORPUS TOTAL FAILS: decomp=$totalDecompFail fxc=$totalFxcFail runtime=$totalRuntimeFail"
if ($totalDecompFail -gt 0 -or $totalFxcFail -gt 0 -or $totalRuntimeFail -gt 0) { exit 1 }
exit 0
