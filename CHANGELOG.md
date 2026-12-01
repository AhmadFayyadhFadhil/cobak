# Changelog

Seluruh perubahan penting pada proyek **XAUUSD "Sniper" Quantitative Trading Engine** dicatat di sini.

## [0.3.1] - 2026-12-01
### Added
- Dukungan penuh `entry_timeframe="H1"` pada `backtest/walk_forward.py` serta flag CLI `--walk-forward` dan `--wf-splits` di `run_backtest.py`.
- Utilitas `tools/update_news_json.py` untuk memperbarui jadwal CPI/NFP/FOMC High Impact USD di `data/news_events.json` tanpa edit manual.
- Script peluncur praktis `scripts/run_demo.ps1`, `scripts/run_dashboard.ps1`, dan `scripts/run_tests.ps1`.
- Badge CI, Python, dan lisensi pada `README.md` serta `CHANGELOG.md`.

## [0.3.0] - 2026-11-30
### Added
- Multi-Timeframe Matrix (`D1 → H4 → H1 → M15 → M5`) melalui `strategy/mtf_analyzer.py` dan tampilan tabel MTF di `dashboard/app.py`.
- Dukungan backtest 10–20 tahun: `backtest/data_loader.py` (Dukascopy, HistData EST, dan MT5 ZIP tab-separated), optimasi $O(N)$ + vektorisasi pivot, parameter ATR-relatif, dan breakdown rezim 5-tahunan.
- `run_backtest.py` CLI, opsi `fvg_proximal_offset_ratio`, dan mode BEP-only (`trailing_atr_multiplier=0.0`).
- `.github/workflows/ci.yml` (`windows-latest`), `pyproject.toml`, dan `LICENSE` (MIT).

## [0.2.0] - 2026-11-27
### Added
- Strategi 4 Layer murni (`strategy/`), State Machine persisten SQLite (`IN_POSITION` kebal reset sesi), dan unit test TDD (`sniper-tdd`).
- Backtester intrabar M1 asumsi pesimis (*SL-first*), Walk-Forward rolling (`backtest/walk_forward.py`), Streamlit 6-kartu (`CHIEF / SCAN / VET / SIZE / FILLS / RISK`), dan `main.py` runner.

## [0.1.0] - 2026-11-27
### Added
- Pondasi `config.py`, `core/mt5_client.py` (2/3 digit, fresh-tick UTC offset, idempotent retry), `core/dxy_provider.py` (ICE sintetis & guard non-DXY ETF), `core/state_manager.py`, `core/logger.py`, dan `guardrails/anti_ganas.py`.
