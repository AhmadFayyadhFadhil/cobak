## Summary

<!-- Describe what this PR changes and why. -->

## Type of Change

- [ ] Strategy / MTF logic
- [ ] Backtest / Walk-Forward / Data loader
- [ ] Execution / Guardrails
- [ ] Dashboard / Tooling / Docs / CI

## Checklist

- [ ] Tests added or updated first (TDD) and passing (`.\scripts\run_tests.ps1`)
- [ ] `dashboard/app.py` contains zero `MetaTrader5` imports or calls
- [ ] No look-ahead bias introduced in indicator/entry/exit calculations
- [ ] No credentials, `.db` files, or large market data dumps committed
- [ ] `CHANGELOG.md` updated if user-facing behavior changed
