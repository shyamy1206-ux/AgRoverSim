# Builds AgRoverSim.exe (PyInstaller), portable ZIP, and Inno Setup installer (if ISCC.exe is installed).
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$PythonExe = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "Using Python: $PythonExe"
& $PythonExe -m PyInstaller --noconfirm --clean (Join-Path $PSScriptRoot "AgRoverSim.spec")
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller build failed with exit code $LASTEXITCODE"
}

$DistAppDir = Join-Path $RepoRoot "dist\AgRoverSim"
$ZipPath = Join-Path $RepoRoot "dist\AgRoverSim-Portable-win64.zip"
if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    $DistAppDir,
    $ZipPath,
    [System.IO.Compression.CompressionLevel]::Optimal,
    $false
)
Write-Host "Built portable zip -> $ZipPath"

$IsccCandidates = @(
    "iscc.exe",
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
    "${env:ProgramFiles}\Inno Setup 6\ISCC.exe",
    "${env:LOCALAPPDATA}\Programs\Inno Setup 6\ISCC.exe"
)
$IsccPath = $null
foreach ($c in $IsccCandidates) {
    $cmd = Get-Command $c -ErrorAction SilentlyContinue
    if ($cmd) { $IsccPath = $cmd.Source; break }
    if (Test-Path $c) { $IsccPath = $c; break }
}

if ($IsccPath) {
    Write-Host "Compiling Windows Setup installer via $IsccPath..."
    & $IsccPath (Join-Path $RepoRoot "installer\AgRoverSim.iss")
    if ($LASTEXITCODE -ne 0) {
        throw "Inno Setup failed with exit code $LASTEXITCODE"
    }
    Write-Host "Built installer -> dist\AgRoverSim-Setup.exe"
} else {
    Write-Host "Inno Setup (ISCC.exe) not found locally; skipped AgRoverSim-Setup.exe (portable ZIP is ready)."
}
