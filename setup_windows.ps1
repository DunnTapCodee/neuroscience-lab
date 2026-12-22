# Run from the extracted BraTS_MedNeXt folder. No activation or policy changes.
param([switch]$SkipDependencies)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath ".\.venv\Scripts\python.exe")) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 environment creation failed" }
}
$python = ".\.venv\Scripts\python.exe"
& $python --version
if ($LASTEXITCODE -ne 0) { throw "Python failed" }
if (-not $SkipDependencies) {
    & $python -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed" }
    & $python -m pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
    if ($LASTEXITCODE -ne 0) { throw "PyTorch installation failed" }
    & $python -m pip install --no-cache-dir -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependencies installation failed" }
}
& $python -m scripts.check_project
if ($LASTEXITCODE -ne 0) { throw "Project verification failed" }
