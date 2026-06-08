$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (-not (Test-Path ".\.env") -and (Test-Path ".\.env.example")) {
    Copy-Item ".\.env.example" ".\.env"
}

function Invoke-Step {
    param(
        [string]$Title,
        [scriptblock]$Action
    )

    Write-Host "[STEP] $Title"
    & $Action
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed: $Title (exit code: $LASTEXITCODE)"
    }
}

$VenvDir = Join-Path $ProjectRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "[STEP] Create Virtualenv"
    python -m venv $VenvDir
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to create virtual environment."
    }
}

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "$ProjectRoot\src"

Invoke-Step "Install Dependencies" { & $VenvPython -m pip install -r requirements.txt }
Invoke-Step "Rebuild Offline Artifacts" { & $VenvPython scripts/rebuild_all.py }
Invoke-Step "Run Unified Verification" { & $VenvPython scripts/run_ci_checks.py }

Write-Host "Unified verification passed. Starting CLI..."
& $VenvPython scripts/start_cli.py
