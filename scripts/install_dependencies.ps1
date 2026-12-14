$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$Mirror = "https://pypi.tuna.tsinghua.edu.cn/simple"

if (-not (Test-Path -LiteralPath $Python -PathType Leaf)) {
    throw "Copy the GPU venv to project .venv before installing dependencies."
}

$Packages = @(
    "lmdb==1.3.0",
    "jieba==0.42.1",
    "gradio==4.44.1",
    "huggingface-hub==0.20.3",
    "accelerate==0.20.3",
    "psutil==5.9.8"
)
$CommonArgs = @(
    "-m", "pip", "install",
    "--no-cache-dir",
    "--disable-pip-version-check",
    "--progress-bar", "off",
    "-i", $Mirror
)

& $Python @CommonArgs @Packages
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }

# PEFT 0.4 declares torch>=1.13, but the verified project runtime is
# torch 1.12.1+cu113. Install PEFT without dependency replacement and run the
# dedicated LoRA smoke test before extended training.
& $Python @CommonArgs --no-deps "peft==0.4.0"
if ($LASTEXITCODE -ne 0) { throw "PEFT installation failed" }

$VendorPath = Join-Path $ProjectRoot "code\vendor\Chinese-CLIP"
& $Python -m pip install --no-cache-dir --disable-pip-version-check --no-deps -e $VendorPath
if ($LASTEXITCODE -ne 0) { throw "Local Chinese-CLIP installation failed" }

& $Python -m pip freeze --all | Set-Content -Encoding utf8 (Join-Path $ProjectRoot "requirements-lock.txt")
Write-Host "Dependencies installed. Run scripts\run_smoke_tests.py next."
