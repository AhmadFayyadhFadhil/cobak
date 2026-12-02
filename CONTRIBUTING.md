# Contributing

Thank you for contributing to **XAUUSD Sniper**. Keep pull requests focused, minimal, and backed by automated tests.

## Engineering Rules

1. **Test-Driven Development (`sniper-tdd`)**:
   - Write or update a failing unit test before implementing new strategy, backtest, or dashboard logic.
   - Mock MetaTrader 5 (`FakeMT5`) in tests; never require a live MT5 terminal in CI.
   - Guard strictly against look-ahead bias (use closed-bar `i - 1` references where applicable).
2. **Lean Code (`sniper-lean-code`)**:
   - Keep modules small and readable; explain *why* in comments rather than restating *what*.
   - Preserve fail-closed execution guardrails, anti-double-order retries, and OOS acceptance thresholds (`PF >= 1.3`, `Exp >= 0.2R`, `MaxDD < 15%`, `Trades >= 50`).
3. **MT5 Isolation in Dashboard**:
   - `dashboard/app.py` must remain strictly read-only over SQLite (`data/`) and JSON reports (`data/backtest_latest.json`). Never import or invoke `MetaTrader5` inside `dashboard/`.
4. **No Credentials or Heavy Artifacts**:
   - Never commit broker logins, passwords, `.env` files, `.db` databases, large CSV/Parquet/ZIP market dumps, or private logs.

## Running Verification

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_tests.ps1
```

Or run directly via the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m compileall -q core guardrails strategy backtest dashboard tools tests config.py main.py run_backtest.py
.\.venv\Scripts\python.exe -m pytest -v
```
