# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Musa Haji

param(
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$sendToDir = Join-Path $env:APPDATA "Microsoft\Windows\SendTo"
$lnkPath = Join-Path $sendToDir "Decompile with dxbc2hlsl.lnk"

if ($Uninstall) {
    if (Test-Path -LiteralPath $lnkPath) {
        Remove-Item -LiteralPath $lnkPath -Force
        Write-Host "Removed shortcut: $lnkPath"
    } else {
        Write-Host "Shortcut not present: $lnkPath"
    }
    exit 0
}

$releaseExe = Join-Path $PSScriptRoot "..\dxbc2hlsl.exe"
$buildExe = Join-Path $PSScriptRoot "..\bin\Release\dxbc2hlsl.exe"
if (Test-Path -LiteralPath $releaseExe) {
    $exePath = Resolve-Path -LiteralPath $releaseExe -ErrorAction Stop
} else {
    $exePath = Resolve-Path -LiteralPath $buildExe -ErrorAction Stop
}
$ws = New-Object -ComObject WScript.Shell
$sc = $ws.CreateShortcut($lnkPath)
$sc.TargetPath = $exePath.Path
$sc.WorkingDirectory = Split-Path $exePath.Path -Parent
$sc.Description = "Decompile DXBC (.cso) shaders to HLSL with dxbc2hlsl"
$sc.Save()
Write-Host "Installed SendTo shortcut: $lnkPath -> $($exePath.Path)"
Write-Host "Right-click any .cso file or folder in Explorer -> Send to -> Decompile with dxbc2hlsl"
