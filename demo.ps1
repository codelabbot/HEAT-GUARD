<#
  HeatGuard AI — One-Command Local Demo (Windows PowerShell)
  Runs the synthetic-data prototype backend (:8000) + React UI (:5173).
  Reminder: SYNTHETIC dataset only — not clinical or real-world accuracy.
#>
param(
  [switch]$SkipTests
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

if (-not $SkipTests) {
  Write-Host "[1/3] Running test suite..." -ForegroundColor Cyan
  python -m backend.tests.run_all
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not (Test-Path "$Root\frontend\node_modules")) {
  Write-Host "[2/3] Installing frontend dependencies..." -ForegroundColor Cyan
  npm --prefix "$Root\frontend" install
  if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "[3/3] Starting Backend (http://127.0.0.1:8000) and Frontend (http://127.0.0.1:5173)..." -ForegroundColor Green
$backend = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "backend.app:app", "--host", "127.0.0.1", "--port", "8000" -PassThru -NoNewWindow
try {
  npm --prefix "$Root\frontend" run dev
} finally {
  if ($backend -and -not $backend.HasExited) {
    Stop-Process -Id $backend.Id -Force
  }
}
