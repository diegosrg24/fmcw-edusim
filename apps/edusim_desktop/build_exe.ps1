# Build and verify the FMCW EduSim desktop executable (Windows, onedir, windowed). SYNTHETIC - educational simulator.
#
# Researcher rule: run ONLY after the final Stage 6 regression, by the coordinator. NOT executed by the GUI
# workstream (2026-11-26). Run from the workspace root:
#
#     powershell -ExecutionPolicy Bypass -File apps\edusim_desktop\build_exe.ps1            # build + verify
#     powershell -ExecutionPolicy Bypass -File apps\edusim_desktop\build_exe.ps1 -VerifyOnly # verify an existing build
#
# Steps
#   1. .venv Python: write apps\edusim_desktop\build\_build_info.json (fmcwsim fingerprint, git revision, versions).
#   2. .venv Python: PyInstaller with edusim_desktop.spec -> apps\edusim_desktop\dist\FMCW_EduSim\FMCW_EduSim.exe
#   3. Verification: exe --version (fingerprint MATCH with the build info), exe --selftest and .venv --selftest, then
#      --compare of the two reports (every plotted array's sha256 must be identical), exe --smoke (exit 0).
# Nothing is installed outside .venv; PyInstaller must already be in .venv (it is: pyinstaller 6.x).
param([switch]$VerifyOnly)
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$Py = Join-Path $Root ".venv\Scripts\python.exe"
$App = Join-Path $Root "apps\edusim_desktop"
$Build = Join-Path $App "build"
$Dist = Join-Path $App "dist"
$Exe = Join-Path $Dist "FMCW_EduSim\FMCW_EduSim.exe"
$Ver = Join-Path $Build "verify"
New-Item -ItemType Directory -Force -Path $Build, $Ver | Out-Null

if (-not $VerifyOnly) {
    # 1. build info (fingerprint of the sources that are bundled)
    & $Py -I -B (Join-Path $App "write_build_info.py") (Join-Path $Build "_build_info.json")
    if ($LASTEXITCODE -ne 0) { throw "write_build_info failed" }
    # 2. PyInstaller (onedir, windowed; spec in this folder)
    & $Py -m PyInstaller --noconfirm --clean --distpath $Dist --workpath (Join-Path $Build "work") `
        (Join-Path $App "edusim_desktop.spec")
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
}

# 3. verification (a windowed exe has no console: every mode writes its text with --out)
function Run-Exe([string[]]$ArgList) {
    $p = Start-Process -FilePath $Exe -ArgumentList $ArgList -Wait -PassThru -NoNewWindow
    return $p.ExitCode
}
$rc = Run-Exe @("--version", "--out", (Join-Path $Ver "exe_version.txt"))
Get-Content (Join-Path $Ver "exe_version.txt")
if ($rc -ne 0) { throw "exe --version failed ($rc)" }
if (-not (Select-String -Path (Join-Path $Ver "exe_version.txt") -Pattern "-> MATCH" -Quiet)) {
    throw "exe --version: the bundled fmcwsim fingerprint does not MATCH the build info"
}
$rc = Run-Exe @("--selftest", (Join-Path $Ver "selftest_exe.json"))
if ($rc -ne 0) { throw "exe --selftest failed ($rc)" }
& $Py -I -B (Join-Path $App "edusim_desktop.py") --selftest (Join-Path $Ver "selftest_venv.json")
if ($LASTEXITCODE -ne 0) { throw ".venv --selftest failed" }
& $Py -I -B (Join-Path $App "edusim_desktop.py") --compare (Join-Path $Ver "selftest_exe.json") `
    (Join-Path $Ver "selftest_venv.json") --out (Join-Path $Ver "compare.txt")
if ($LASTEXITCODE -ne 0) { Get-Content (Join-Path $Ver "compare.txt"); throw "exe and .venv selftests DIFFER" }
$rc = Run-Exe @("--smoke", "--out", (Join-Path $Ver "smoke_exe.json"))
if ($rc -ne 0) { throw "exe --smoke failed ($rc); see $Ver\smoke_exe.json" }
Write-Host "FMCW_EduSim build verified: version MATCH, selftest IDENTICAL to .venv, smoke exit 0 -> $Exe"
