$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root
.\.venv\Scripts\python.exe -m compileall -q config.py core guardrails strategy backtest dashboard tools main.py run_backtest.py
.\.venv\Scripts\python.exe -m pytest -v
