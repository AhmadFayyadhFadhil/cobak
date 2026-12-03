"""Ekspor hasil backtest (`backtest_latest.json`) ke CSV trade log & laporan Markdown ringkas.

Dapat dijalankan langsung lewat CLI maupun diimpor oleh Dashboard Streamlit secara read-only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pandas as pd

from config import DATA_DIR


def _directional_stats(trades: List[Dict[str, Any]], direction: str) -> Tuple[int, float]:
    subset = [t for t in trades if str(t.get("direction", "")).upper() == direction]
    if not subset:
        return 0, 0.0
    wins = sum(1 for t in subset if float(t.get("realized_r", 0.0)) > 0.0)
    return len(subset), round(wins / len(subset) * 100.0, 2)


def compute_trade_diagnostics(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Hitung metrik diagnostik lanjutan (streak, best/worst R, recovery factor, arah)."""
    trades = list(payload.get("trades") or [])
    if not trades:
        return {
            "max_win_streak": 0,
            "max_loss_streak": 0,
            "best_trade_r": 0.0,
            "worst_trade_r": 0.0,
            "avg_win_r": 0.0,
            "avg_loss_r": 0.0,
            "recovery_factor": 0.0,
            "buy_trades": 0,
            "sell_trades": 0,
            "buy_win_rate": 0.0,
            "sell_win_rate": 0.0,
        }

    r_values = [float(t.get("realized_r", 0.0)) for t in trades]
    wins = [r for r in r_values if r > 0.0]
    losses = [r for r in r_values if r <= 0.0]

    max_win_streak = 0
    max_loss_streak = 0
    cur_win = 0
    cur_loss = 0
    for r in r_values:
        if r > 0.0:
            cur_win += 1
            cur_loss = 0
            max_win_streak = max(max_win_streak, cur_win)
        else:
            cur_loss += 1
            cur_win = 0
            max_loss_streak = max(max_loss_streak, cur_loss)

    initial = float(payload.get("initial_balance", 0.0) or 0.0)
    final = float(payload.get("final_balance", initial) or initial)
    max_dd_pct = float(payload.get("max_drawdown_pct", 0.0) or 0.0)
    total_return_pct = ((final - initial) / initial * 100.0) if initial > 0.0 else 0.0
    recovery_factor = (total_return_pct / max_dd_pct) if max_dd_pct > 0.0 else 0.0

    buy_trades, buy_win_rate = _directional_stats(trades, "BUY")
    sell_trades, sell_win_rate = _directional_stats(trades, "SELL")

    return {
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "best_trade_r": round(max(r_values), 3),
        "worst_trade_r": round(min(r_values), 3),
        "avg_win_r": round(sum(wins) / len(wins), 3) if wins else 0.0,
        "avg_loss_r": round(sum(losses) / len(losses), 3) if losses else 0.0,
        "recovery_factor": round(recovery_factor, 2),
        "buy_trades": buy_trades,
        "sell_trades": sell_trades,
        "buy_win_rate": buy_win_rate,
        "sell_win_rate": sell_win_rate,
    }


def render_markdown_report(payload: Dict[str, Any]) -> str:
    """Bangun laporan ringkas berformat GitHub Markdown dari payload backtest JSON."""
    diag = compute_trade_diagnostics(payload)
    total_trades = int(payload.get("total_trades", len(payload.get("trades") or [])))
    pf = float(payload.get("profit_factor", 0.0))
    exp_r = float(payload.get("expectancy_r", 0.0))
    max_dd = float(payload.get("max_drawdown_pct", 0.0))
    oos_passed = pf >= 1.3 and exp_r >= 0.2 and max_dd < 15.0 and total_trades >= 50

    lines = [
        "# XAUUSD Sniper — Backtest Report",
        "",
        f"- **Source:** `{payload.get('source', '-')}`",
        f"- **Date Range:** `{payload.get('date_range', '-')}`",
        f"- **Balance:** `${float(payload.get('initial_balance', 0.0)):,.2f}` -> `${float(payload.get('final_balance', 0.0)):,.2f}`",
        f"- **OOS Gate (PF>=1.3, Exp>=0.2R, DD<15%, N>=50):** `{'PASS' if oos_passed else 'FAIL'}`",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Total Trades | {total_trades} |",
        f"| Win Rate | {float(payload.get('win_rate', 0.0)):.2f}% |",
        f"| Profit Factor | {pf:.2f} |",
        f"| Expectancy | {exp_r:.3f}R |",
        f"| Max Drawdown | {max_dd:.2f}% |",
        f"| Recovery Factor | {diag['recovery_factor']:.2f} |",
        f"| Max Win / Loss Streak | {diag['max_win_streak']} / {diag['max_loss_streak']} |",
        f"| Best / Worst Trade | {diag['best_trade_r']:+.2f}R / {diag['worst_trade_r']:+.2f}R |",
        f"| BUY Trades (Win Rate) | {diag['buy_trades']} ({diag['buy_win_rate']:.1f}%) |",
        f"| SELL Trades (Win Rate) | {diag['sell_trades']} ({diag['sell_win_rate']:.1f}%) |",
    ]
    return "\n".join(lines) + "\n"


def export_backtest_artifacts(
    json_path: Path = DATA_DIR / "backtest_latest.json",
    csv_path: Path = DATA_DIR / "backtest_trades.csv",
    md_path: Optional[Path] = DATA_DIR / "backtest_report.md",
) -> Tuple[Path, Optional[Path]]:
    """Ekspor JSON hasil backtest menjadi file CSV trade log dan laporan Markdown."""
    payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
    trades_df = pd.DataFrame(payload.get("trades") or [])
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    trades_df.to_csv(csv_path, index=False)

    written_md: Optional[Path] = None
    if md_path is not None:
        written_md = Path(md_path)
        written_md.parent.mkdir(parents=True, exist_ok=True)
        written_md.write_text(render_markdown_report(payload), encoding="utf-8")
    return csv_path, written_md


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ekspor data/backtest_latest.json ke CSV trade log & laporan Markdown."
    )
    parser.add_argument("--input", default=str(DATA_DIR / "backtest_latest.json"))
    parser.add_argument("--csv", default=str(DATA_DIR / "backtest_trades.csv"))
    parser.add_argument("--md", default=str(DATA_DIR / "backtest_report.md"))
    args = parser.parse_args()

    out_csv, out_md = export_backtest_artifacts(
        json_path=Path(args.input),
        csv_path=Path(args.csv),
        md_path=Path(args.md) if args.md else None,
    )
    print(f"CSV exported: {out_csv}")
    if out_md:
        print(f"Markdown report exported: {out_md}")


if __name__ == "__main__":
    main()
