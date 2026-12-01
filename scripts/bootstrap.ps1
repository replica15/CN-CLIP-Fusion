$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Project Python not found: $Python"
}

& $Python (Join-Path $PSScriptRoot "check_assets.py")
if ($LASTEXITCODE -ne 0) { throw "Asset verification failed" }
& $Python (Join-Path $PSScriptRoot "run_smoke_tests.py")
if ($LASTEXITCODE -ne 0) { throw "Smoke tests failed" }
Write-Host "CN-CLIP-Fusion bootstrap checks passed."
