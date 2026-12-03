"""Dashboard Review Read-Only (Streamlit) — 6 Kartu Pipeline + Multi-Timeframe Matrix:
CHIEF | SCAN | VET | SIZE | FILLS | RISK + MTF Matrix (D1..M5) + Activity Tape + Signal Funnel.

PENTING: Modul ini dilarang mengimpor atau memanggil `MetaTrader5` secara langsung
(thread-safety). Seluruh data dibaca read-only dari SQLite & CSV hasil backtest.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd

from config import CONFIG, DATA_DIR, DB_PATH
from core.state_manager import StateManager
from tools.export_backtest_csv import compute_trade_diagnostics

BACKTEST_REPORT_JSON = DATA_DIR / "backtest_latest.json"


def build_six_cards_snapshot(
    db_path: Path = DB_PATH,
    now_utc: Optional[datetime] = None,
) -> Dict[str, Dict[str, str]]:
    """Susun ringkasan 6 kartu status pipeline langsung dari SQLite secara read-only."""
    now_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if not Path(db_path).exists():
        return {
            "CHIEF": {"status": "NO_DB", "detail": "Database belum dibuat"},
            "SCAN": {"status": "0 / 0", "detail": "Menunggu engine"},
            "VET": {"status": "0", "detail": "Menunggu engine"},
            "SIZE": {"status": f"{CONFIG.risk_per_trade_pct:.2f}%", "detail": CONFIG.min_lot_partial_policy},
            "FILLS": {"status": "0", "detail": "Belum ada eksekusi"},
            "RISK": {"status": "OK", "detail": "Daily SL 0/2"},
        }

    sm = StateManager(db_path)
    st = sm.get_strategy_state()
    funnel = sm.get_funnel_stats(now_utc)
    mtf = load_mtf_matrix(db_path)
    mtf_txt = (
        f" | MTF: {mtf['aligned_count']}/5 ({mtf['dominant_bias']})"
        if mtf is not None
        else ""
    )

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        risk_row = conn.execute("SELECT * FROM risk_state WHERE id = 1").fetchone()

    daily_sl = int(risk_row["daily_sl_count"]) if risk_row else 0
    monthly_halted = bool(risk_row["monthly_halted"]) if risk_row else False

    return {
        "CHIEF": {
            "status": "HALTED" if monthly_halted else st.state,
            "detail": f"Mode: {'DRY-RUN' if CONFIG.dry_run_mode else 'LIVE/DEMO'} | TF: {CONFIG.entry_timeframe}",
        },
        "SCAN": {
            "status": f"{funnel['passed_dxy_corr']} / {funnel['total_m5_bars']}",
            "detail": f"Zona Armed: {funnel['zones_armed']}{mtf_txt}",
        },
        "VET": {
            "status": f"{funnel['sweeps_detected']} Sweep | {funnel['choch_confirmed']} CHoCH",
            "detail": f"Lolos spread: {funnel['passed_spread']}",
        },
        "SIZE": {
            "status": f"{CONFIG.risk_per_trade_pct:.2f}%",
            "detail": f"Policy 0.01: {CONFIG.min_lot_partial_policy}",
        },
        "FILLS": {
            "status": f"{funnel['orders_sent']} Order | {funnel['dry_run_signals']} Dry-Run",
            "detail": f"Ditolak min lot: {funnel['rejected_min_lot']}",
        },
        "RISK": {
            "status": "HALTED" if monthly_halted else ("STOP_TODAY" if daily_sl >= CONFIG.daily_max_sl_count else "OK"),
            "detail": f"Daily SL: {daily_sl}/{CONFIG.daily_max_sl_count} | DD Mode: {CONFIG.monthly_dd_mode}",
        },
    }


def load_mtf_matrix(db_path: Path = DB_PATH) -> Optional[Dict[str, Any]]:
    """Baca snapshot Multi-Timeframe Matrix (D1..M5) terakhir dari SQLite."""
    if not Path(db_path).exists():
        return None
    raw = StateManager(db_path).get_meta("mtf_matrix_json")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def load_activity_tape(db_path: Path = DB_PATH, limit: int = 50) -> pd.DataFrame:
    """Muat riwayat penolakan gerbang & sinyal dry-run terbaru untuk Activity Tape."""
    if not Path(db_path).exists():
        return pd.DataFrame(columns=["timestamp_utc", "event_type", "detail"])

    with sqlite3.connect(db_path) as conn:
        skips = pd.read_sql_query(
            "SELECT timestamp_utc, 'SKIP [' || gate || ']' AS event_type, reason AS detail "
            "FROM skip_log ORDER BY id DESC LIMIT ?",
            conn,
            params=(limit,),
        )
        dry = pd.read_sql_query(
            "SELECT timestamp_utc, 'DRY-RUN ' || direction AS event_type, "
            "'lot=' || lot_size || ' entry=' || entry_price || ' sl=' || sl_price AS detail "
            "FROM dry_run_signals ORDER BY id DESC LIMIT ?",
            conn,
            params=(limit,),
        )

    combined = pd.concat([dry, skips], ignore_index=True)
    if combined.empty:
        return combined
    return combined.sort_values("timestamp_utc", ascending=False).head(limit).reset_index(drop=True)


def render_streamlit_dashboard() -> None:
    """Render UI Streamlit read-only saat dijalankan lewat `streamlit run dashboard/app.py`."""
    import streamlit as st

    st.set_page_config(page_title="XAUUSD Sniper Terminal", layout="wide")
    st.title("XAUUSD Sniper Quant Terminal (Read-Only)")
    st.caption(f"Updated UTC: {datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC")

    cards = build_six_cards_snapshot(DB_PATH)
    cols = st.columns(6)
    for col, (name, data) in zip(cols, cards.items()):
        with col:
            st.metric(label=name, value=data["status"])
            st.caption(data["detail"])

    mtf = load_mtf_matrix(DB_PATH)
    if mtf is not None:
        st.divider()
        st.subheader(
            f"Multi-Timeframe Matrix ({mtf['aligned_count']}/5 Aligned | Bias: {mtf['dominant_bias']} | Entry TF: {mtf['recommended_entry_tf']})"
        )
        tf_rows = list(mtf.get("snapshots", {}).values())
        st.dataframe(pd.DataFrame(tf_rows), use_container_width=True, hide_index=True)

    st.divider()
    left, right = st.columns([1.2, 1.0])
    with left:
        st.subheader("Activity Tape (Terbaru)")
        tape = load_activity_tape(DB_PATH)
        st.dataframe(tape, use_container_width=True, hide_index=True)

    with right:
        st.subheader("Signal Funnel Minggu Ini")
        if DB_PATH.exists():
            funnel = StateManager(DB_PATH).get_funnel_stats(datetime.now(timezone.utc))
            st.dataframe(
                pd.DataFrame(
                    [{"Tahap": k, "Jumlah Bar M5": v} for k, v in funnel.items()]
                ),
                use_container_width=True,
                hide_index=True,
            )

    if BACKTEST_REPORT_JSON.exists():
        st.divider()
        st.subheader("Hasil Backtest Terakhir")
        try:
            bt = json.loads(BACKTEST_REPORT_JSON.read_text(encoding="utf-8"))
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Trade", bt.get("total_trades", 0))
            c2.metric("Win Rate", f"{bt.get('win_rate', 0.0):.1f}%")
            c3.metric("Profit Factor", f"{bt.get('profit_factor', 0.0):.2f}")
            c4.metric("Expectancy", f"{bt.get('expectancy_r', 0.0):.2f}R")
            c5.metric("Max Drawdown", f"{bt.get('max_drawdown_pct', 0.0):.2f}%")
            st.caption(
                f"Sumber: {bt.get('source', '-')} | Periode: {bt.get('date_range', '-')} | "
                f"Saldo: ${bt.get('initial_balance', 0):,.2f} -> ${bt.get('final_balance', 0):,.2f}"
            )
            if bt.get("news_coverage_note"):
                st.info(bt["news_coverage_note"])
            if bt.get("trades"):
                diag = compute_trade_diagnostics(bt)
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Recovery Factor", f"{diag['recovery_factor']:.2f}")
                d2.metric(
                    "Max Streak (W / L)",
                    f"{diag['max_win_streak']} / {diag['max_loss_streak']}",
                )
                d3.metric(
                    "Best / Worst (R)",
                    f"{diag['best_trade_r']:+.2f}R / {diag['worst_trade_r']:+.2f}R",
                )
                d4.metric(
                    "BUY / SELL Win Rate",
                    f"{diag['buy_win_rate']:.1f}% ({diag['buy_trades']}) / "
                    f"{diag['sell_win_rate']:.1f}% ({diag['sell_trades']})",
                )
                curve = build_backtest_equity_curve(
                    bt["trades"],
                    initial_balance=float(bt.get("initial_balance", 0.0)),
                    risk_pct=CONFIG.risk_per_trade_pct,
                )
                if not curve.empty:
                    chart_col, dd_col = st.columns(2)
                    with chart_col:
                        st.markdown("**Equity Curve (USD)**")
                        st.line_chart(curve.set_index("trade_no")[["equity"]])
                    with dd_col:
                        st.markdown("**Drawdown Curve (%)**")
                        st.area_chart(curve.set_index("trade_no")[["drawdown_pct"]])
            regime_df = build_regime_breakdown_df(bt.get("regime_breakdown") or {})
            if not regime_df.empty:
                st.markdown("**Breakdown 5-Tahunan (Regime Stability)**")
                st.dataframe(regime_df, use_container_width=True, hide_index=True)
            if bt.get("trades"):
                trades_df = pd.DataFrame(bt["trades"])
                st.markdown("**Daftar Trade Backtest**")
                st.download_button(
                    label="Unduh Trades CSV",
                    data=trades_df.to_csv(index=False).encode("utf-8"),
                    file_name="xauusd_sniper_backtest_trades.csv",
                    mime="text/csv",
                )
                st.dataframe(trades_df, use_container_width=True, hide_index=True)
        except Exception as exc:  # noqa: BLE001
            st.warning(f"Gagal memuat laporan backtest: {exc}")


def build_backtest_equity_curve(
    trades: List[Dict[str, Any]],
    initial_balance: float,
    risk_pct: float,
) -> pd.DataFrame:
    """Bangun kurva ekuitas & drawdown per trade dari payload trades backtest."""
    columns = [
        "trade_no",
        "exit_time_utc",
        "realized_r",
        "cumulative_r",
        "equity",
        "drawdown_pct",
    ]
    if not trades or initial_balance <= 0:
        return pd.DataFrame(columns=columns)

    equity = float(initial_balance)
    peak = equity
    cum_r = 0.0
    rows: List[Dict[str, Any]] = []
    for idx, trade in enumerate(trades, start=1):
        realized_r = float(trade.get("realized_r", 0.0))
        cum_r += realized_r
        # Compound per-trade P&L matching engine risk fraction on equity at entry
        equity = equity * (1.0 + realized_r * float(risk_pct))
        peak = max(peak, equity)
        dd_pct = ((peak - equity) / peak * 100.0) if peak > 0 else 0.0
        rows.append(
            {
                "trade_no": idx,
                "exit_time_utc": str(trade.get("exit_time_utc", "")),
                "realized_r": round(realized_r, 3),
                "cumulative_r": round(cum_r, 3),
                "equity": round(equity, 2),
                "drawdown_pct": round(dd_pct, 2),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def build_regime_breakdown_df(regime_breakdown: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Konversi ringkasan regime 5-tahunan menjadi DataFrame terurut siap tampil."""
    if not regime_breakdown:
        return pd.DataFrame(
            columns=["Periode", "Trades", "Win Rate (%)", "Profit Factor", "Expectancy (R)"]
        )
    rows: List[Dict[str, Any]] = []
    for period in sorted(regime_breakdown.keys()):
        metrics = regime_breakdown[period] or {}
        rows.append(
            {
                "Periode": period,
                "Trades": int(metrics.get("trades", 0)),
                "Win Rate (%)": round(float(metrics.get("win_rate", 0.0)), 2),
                "Profit Factor": round(float(metrics.get("profit_factor", 0.0)), 2),
                "Expectancy (R)": round(float(metrics.get("expectancy_r", 0.0)), 3),
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    render_streamlit_dashboard()
