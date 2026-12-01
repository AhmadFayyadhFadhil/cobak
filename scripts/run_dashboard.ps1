$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
Write-Host "Membuka Dashboard Read-Only Streamlit di http://localhost:8501 ..." -ForegroundColor Cyan
.\.venv\Scripts\streamlit.exe run dashboard/app.py
