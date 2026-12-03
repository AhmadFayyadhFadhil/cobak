# XAUUSD "Sniper" Quantitative Trading Engine

[![CI](https://github.com/AhmadFayyadhFadhil/cobak/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmadFayyadhFadhil/cobak/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Mesin trading algoritmik **XAUUSD (Emas)** berbasis **Python + MetaTrader 5** dengan karakter *Sniper* (selektif, single-position tanpa Martingale/Grid/Averaging, proteksi drawdown ketat, serta dashboard monitor *read-only* 6 kartu & Multi-Timeframe Matrix).

---

## Arsitektur Pipeline (4 Layer + Anti-Ganas Guardrails)

```mermaid
flowchart TD
    G["Anti-Ganas Guardrails: isNewBar, 1 Posisi, Spread, Cooldown 60m, Circuit Breaker UTC"] -->|Lolos| L1["Layer 1: Sesi 07-16 UTC, News Fail-Closed, Korelasi DXY ICE"]
    L1 -->|Bias Valid| L2["Layer 2: BOS Objektif & Zona SnD Fresh (D1 > H4 > H1)"]
    L2 -->|Zone Armed| L3["Layer 3: State Machine SMC (Sweep -> CHoCH + Disp. -> FVG Limit)"]
    L3 -->|Setup Valid| L4["Layer 4: Lot order_calc_profit, Partial 1:2, BEP+Biaya, ATR Trail / 1:5"]
```

### Sorotan Rekayasa Kuantitatif
* **Eksekusi Single-Process MT5 (`core/mt5_client.py`):** Deteksi otomatis broker 2 vs 3 digit, kalibrasi offset waktu server terhadap UTC berbasis *fresh-tick*, dan *idempotent auto-retry* (`5x @ 500ms`) dengan pencocokan cadangan multi-field agar kebal order ganda.
* **DXY Provider (`core/dxy_provider.py`):** Memvalidasi simbol DXY broker (menolak saham/ETF seperti `USDX` Nasdaq) dan otomatis membangun DXY sintetis rumus ICE 6-pair (atau fallback 5-pair) dengan *inner-join timestamp alignment*.
* **State Machine Persisten SQLite (`core/state_manager.py`, `strategy/layer3_smc_m5.py`):** `IDLE → ZONE_ARMED → SWEEP_DETECTED → CHOCH_CONFIRMED → PENDING → IN_POSITION → COOLDOWN`, dengan `IN_POSITION` kebal terhadap reset akhir sesi.
* **Anti Look-Ahead Bias (`strategy/indicators.py`):** Pivot window `N` baru sah dikonfirmasi pada bar `k + N`, menggunakan fungsi murni yang sama persis antara backtest dan live.
* **Multi-Timeframe Analysis (`strategy/mtf_analyzer.py`):** Matriks keselarasan `D1 → H4 → H1 → M15 → M5` dan dukungan pemilihan `entry_timeframe` (`"H1"`, `"M5"`, `"M15"`, `"M15_OR_M5"`).
* **Backtester Intrabar & 20-Year Ready (`backtest/`):** Simulasi asumsi pesimis (*SL-first* saat ambigu), dukungan ZIP/CSV/Parquet Dukascopy/HistData/MT5 (`data_loader.py`), Walk-Forward bergulir (`walk_forward.py`), serta breakdown rezim per 5 tahun.
* **Dashboard Read-Only (`dashboard/app.py`):** Streamlit 6 kartu (`CHIEF`, `SCAN`, `VET`, `SIZE`, `FILLS`, `RISK`), tabel MTF Matrix, `Activity Tape`, *Signal Funnel*, grafik *Equity/Drawdown Curve* & breakdown 5-tahunan backtest tanpa menyentuh koneksi MT5 secara langsung.

---

## Struktur Proyek

```text
d:\trading\
├── .github/workflows/ci.yml      # GitHub Actions CI (compileall + pytest pada windows-latest)
├── config.py                     # Konfigurasi terpusat (risiko, RRR, sesi UTC, entry_timeframe, guardrails)
├── main.py                       # Runner single-process MT5 (dry_run_mode = True secara default)
├── run_backtest.py               # CLI backtest MT5, CSV/ZIP 10-20 tahun, & evaluator kriteria OOS
├── core/                         # MT5Client, DXYProvider, StateManager (SQLite), & Funnel Logger
├── guardrails/                   # AntiGanasGuard (isNewBar, Spread, Cooldown, Circuit Breaker UTC)
├── strategy/                     # Indicators, Layer 1-4, & MTF Analyzer (D1..M5)
├── backtest/                     # Engine O(N) intrabar, Data Loader multi-format, & Walk-Forward
├── dashboard/                    # Streamlit read-only 6-card terminal UI
├── tools/                        # measure_spread.py, check_history_data.py, update_news_json.py, & export_backtest_csv.py
├── data/                         # news_events.json (fail-closed) & news_history.csv
├── docs/                         # Dokumentasi pemetaan skill & handoff (bebas kredensial)
└── tests/                        # 28 unit & integration tests (pytest dengan FakeMT5)
```

---

## Quick Start

### 1. Setup Environment
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Jalankan Seluruh Test (Tanpa Perlu MT5 Aktif)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

### 3. Audit Data, News & Kalibrasi Spread Broker MT5
*(Pastikan MetaTrader 5 Desktop terbuka, login akun Demo, dan tombol `Algo Trading` aktif)*
```powershell
.\.venv\Scripts\python.exe tools/check_history_data.py --years 4
.\.venv\Scripts\python.exe tools/measure_spread.py --minutes 15
.\.venv\Scripts\python.exe tools/update_news_json.py --time-utc "2026-12-04T13:30:00Z" --title "Non-Farm Employment Change"
```

### 4. Jalankan Backtest & Walk-Forward
```powershell
# Dari data terminal MT5
.\.venv\Scripts\python.exe run_backtest.py --source mt5 --balance 1000

# Dari arsip CSV/ZIP historis H1 multi-tahun (mode ATR-relatif + Walk-Forward OOS)
.\.venv\Scripts\python.exe run_backtest.py --source h1_csv --xau data/XAUUSD_H1_2009_2026.zip --balance 2000 --atr-relative --fvg-ratio 0.15 --trail-atr 0.0 --pending-expiry 36.0 --walk-forward

# Ekspor hasil backtest terakhir ke CSV trade log & laporan Markdown
.\.venv\Scripts\python.exe tools/export_backtest_csv.py
```

### 5. Jalankan Mode Diagnostik (`Dry-Run`) & Dashboard Streamlit
```powershell
# Cara cepat pakai script peluncur:
.\scripts\run_demo.ps1
.\scripts\run_dashboard.ps1
```

---

## Dokumentasi & Kontribusi
- Panduan kontribusi & aturan rekayasa (`sniper-tdd`, `sniper-lean-code`): [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Kebijakan keamanan & kredensial: [`SECURITY.md`](SECURITY.md)
- Riwayat versi: [`CHANGELOG.md`](CHANGELOG.md)
- Pemetaan skill & adaptasi: [`docs/Skill AI – Project XAUUSD Sniper.xlsx`](docs/Skill%20AI%20%E2%80%93%20Project%20XAUUSD%20Sniper.xlsx)
- Handoff teknis: [`docs/handoff/fase1_fase2_handoff.md`](docs/handoff/fase1_fase2_handoff.md) & [`docs/handoff/fase3_handoff.md`](docs/handoff/fase3_handoff.md)

---

> **Disclaimer:** Proyek ini dibuat untuk tujuan riset kuantitatif, pengujian strategi, dan otomasi teknis. Performa backtest historis tidak menjamin hasil di akun real, khususnya pada instrumen volatil seperti XAUUSD. Selalu lakukan uji kelayakan Out-of-Sample dan *forward test* di akun Demo sebelum menggunakan dana riil.
