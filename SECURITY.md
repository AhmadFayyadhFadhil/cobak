# Security & Operational Safety Policy

**XAUUSD Sniper** executes real or simulated trades against MetaTrader 5. Never expose broker credentials, account numbers, or local databases in Git history.

## Sensitive Files (Must Stay Out of Git)

- Broker logins, passwords, server names, or `.env` files
- Local runtime databases (`data/*.db*`) and trade logs (`logs/`)
- Large proprietary/licensed broker data exports (`data/*.csv`, `data/*.zip`, `data/*.parquet`)

## Execution Safety Defaults

- `BotConfig.dry_run_mode` defaults to `True` so live runner checks (`main.py`) do not send orders unless explicitly enabled.
- `dashboard/app.py` is strictly read-only over SQLite and JSON outputs and must never import `MetaTrader5`.
- News calendar filtering is fail-closed when `data/news_events.json` is expired or missing.

## Reporting a Vulnerability

If you discover an execution safety flaw (e.g., look-ahead bias, bypassed circuit breaker, or duplicate order risk), please open a private report or describe minimal reproduction steps without sharing live account credentials.
