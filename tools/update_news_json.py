"""Utilitas CLI untuk memperbarui jadwal High Impact USD di data/news_events.json
agar pengaman fail-closed tidak memblokir bot karena jadwal kedaluwarsa (> 7 hari).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import CONFIG


def update_news_events(
    json_path: Path = CONFIG.news_events_json,
    event_time_utc: Optional[str] = None,
    event_title: Optional[str] = None,
    prune_past: bool = True,
    now_utc: Optional[datetime] = None,
) -> dict:
    """Tambah event High Impact USD dan/atau segarkan `updated_at_utc` secara atomik."""
    now_utc = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if json_path.exists():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    else:
        payload = {"source": "cli_updater", "events": []}

    events = list(payload.get("events", []))
    if prune_past:
        kept = []
        for ev in events:
            try:
                ev_dt = datetime.fromisoformat(str(ev["time_utc"]).replace("Z", "+00:00")).astimezone(timezone.utc)
                if ev_dt >= now_utc:
                    kept.append(ev)
            except Exception:
                continue
        events = kept

    if event_time_utc and event_title:
        # Validasi format ISO-8601 UTC sebelum menyimpan
        parsed = datetime.fromisoformat(event_time_utc.replace("Z", "+00:00")).astimezone(timezone.utc)
        events.append(
            {
                "time_utc": parsed.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "currency": "USD",
                "impact": "HIGH",
                "title": event_title.strip(),
            }
        )

    events.sort(key=lambda e: str(e.get("time_utc", "")))
    payload["updated_at_utc"] = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["events"] = events

    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Update jadwal High Impact USD di data/news_events.json")
    parser.add_argument("--time-utc", type=str, default=None, help="Waktu event dalam UTC, misal 2026-12-04T13:30:00Z")
    parser.add_argument("--title", type=str, default=None, help="Nama event, misal 'Non-Farm Employment Change'")
    parser.add_argument("--keep-past", action="store_true", help="Jangan hapus event yang sudah lewat")
    args = parser.parse_args()
    res = update_news_events(
        event_time_utc=args.time_utc,
        event_title=args.title,
        prune_past=not args.keep_past,
    )
    print(f"news_events.json diperbarui ({res['updated_at_utc']}), total event aktif: {len(res['events'])}")
