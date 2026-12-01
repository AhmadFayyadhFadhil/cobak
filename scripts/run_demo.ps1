$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
Write-Host "Menjalankan XAUUSD Sniper Engine (cek config.py untuk dry_run_mode & entry_timeframe)..." -ForegroundColor Cyan
.\.venv\Scripts\python.exe main.py
