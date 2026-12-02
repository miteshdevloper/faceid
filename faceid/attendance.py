"""Automatic, time-aware attendance records built from face recognition.

One row per person per day. The first sighting decides the status:

* ``Present`` - first seen at or before the configured on-time cutoff;
* ``Late``    - first seen after the cutoff.

Every later sighting only refreshes ``last_seen``/``sightings``/``best_score``,
so the same person is never recorded twice in a day.
"""

from __future__ import annotations

import csv
import io
import sqlite3
import threading
from datetime import date as date_cls
from datetime import datetime, time as time_cls
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS attendance (
    day         TEXT NOT NULL,
    identity    TEXT NOT NULL,
    status      TEXT NOT NULL,
    first_seen  TEXT NOT NULL,
    last_seen   TEXT NOT NULL,
    sightings   INTEGER NOT NULL DEFAULT 1,
    best_score  REAL NOT NULL DEFAULT 0,
    source      TEXT NOT NULL DEFAULT 'camera',
    PRIMARY KEY (day, identity)
);
CREATE INDEX IF NOT EXISTS idx_attendance_day ON attendance(day);
"""


def parse_on_time(value: str | time_cls) -> time_cls:
    """Accept ``HH:MM`` (or ``HH:MM:SS``) and return a time."""
    if isinstance(value, time_cls):
        return value
    text = str(value).strip()
    for fmt in ("%H:%M", "%H:%M:%S"):
        try:
            return datetime.strptime(text, fmt).time()
        except ValueError:
            continue
    raise ValueError(f"on-time must look like HH:MM, got {value!r}")


class AttendanceStore:
    """SQLite-backed daily attendance ledger."""

    def __init__(
        self,
        path: str | Path,
        on_time: str | time_cls = "09:00",
        min_update_seconds: float = 15.0,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.on_time = parse_on_time(on_time)
        self.min_update_seconds = max(0.0, float(min_update_seconds))
        self._lock = threading.Lock()
        self._last_write: dict[tuple[str, str], datetime] = {}
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.executescript(SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------ write
    def status_for(self, moment: datetime) -> str:
        return "Present" if moment.time() <= self.on_time else "Late"

    def observe(
        self,
        identity: str,
        score: float = 0.0,
        source: str = "camera",
        now: datetime | None = None,
    ) -> dict:
        """Record a sighting. Returns the row; ``new`` is True on first check-in."""
        name = str(identity).strip()
        if not name:
            raise ValueError("identity is required")
        moment = now or datetime.now()
        day = moment.date().isoformat()
        stamp = moment.isoformat(timespec="seconds")
        key = (day, name)

        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM attendance WHERE day = ? AND identity = ?", (day, name)
            ).fetchone()

            if row is None:
                status = self.status_for(moment)
                self._conn.execute(
                    "INSERT INTO attendance"
                    " (day, identity, status, first_seen, last_seen, sightings, best_score, source)"
                    " VALUES (?, ?, ?, ?, ?, 1, ?, ?)",
                    (day, name, status, stamp, stamp, float(score), source),
                )
                self._last_write[key] = moment
                new = True
            else:
                new = False
                last = self._last_write.get(key)
                if last is None or (moment - last).total_seconds() >= self.min_update_seconds:
                    self._conn.execute(
                        "UPDATE attendance"
                        " SET last_seen = ?, sightings = sightings + 1,"
                        " best_score = MAX(best_score, ?)"
                        " WHERE day = ? AND identity = ?",
                        (stamp, float(score), day, name),
                    )
                    self._last_write[key] = moment
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM attendance WHERE day = ? AND identity = ?", (day, name)
            ).fetchone()

        record = self._record(row)
        record["new"] = new
        return record

    def mark(
        self,
        identity: str,
        when: datetime | None = None,
        source: str = "manual",
    ) -> dict:
        """Manual check-in (used by the dashboard)."""
        return self.observe(identity, score=1.0, source=source, now=when or datetime.now())

    # ------------------------------------------------------------------- read
    @staticmethod
    def _record(row: sqlite3.Row) -> dict:
        first = datetime.fromisoformat(row["first_seen"])
        last = datetime.fromisoformat(row["last_seen"])
        return {
            "identity": row["identity"],
            "date": row["day"],
            "status": row["status"],
            "first_seen": first.strftime("%H:%M:%S"),
            "last_seen": last.strftime("%H:%M:%S"),
            "sightings": int(row["sightings"]),
            "score": round(float(row["best_score"]), 3),
            "source": row["source"],
        }

    def records(self, day: str | date_cls | None = None) -> list[dict]:
        day = day.isoformat() if isinstance(day, date_cls) else (day or date_cls.today().isoformat())
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM attendance WHERE day = ? ORDER BY first_seen, identity", (day,)
            ).fetchall()
        return [self._record(row) for row in rows]

    def info(self, identity: str, day: str | date_cls | None = None) -> dict | None:
        """One person's record for a day, if they have checked in."""
        day = day.isoformat() if isinstance(day, date_cls) else (day or date_cls.today().isoformat())
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM attendance WHERE day = ? AND identity = ?", (day, str(identity))
            ).fetchone()
        return self._record(row) if row else None

    def snapshot(
        self,
        day: str | date_cls | None = None,
        roster: list[str] | None = None,
    ) -> dict:
        day = day.isoformat() if isinstance(day, date_cls) else (day or date_cls.today().isoformat())
        records = self.records(day)
        seen = {r["identity"] for r in records}
        names = sorted(set(roster or []) | seen)
        absent = sorted(set(names) - seen)
        present = sum(1 for r in records if r["status"] == "Present")
        late = sum(1 for r in records if r["status"] == "Late")
        return {
            "date": day,
            "on_time": self.on_time.strftime("%H:%M"),
            "records": records,
            "absent": absent,
            "summary": {
                "roster": len(names),
                "checked_in": len(records),
                "present": present,
                "late": late,
                "absent": len(absent),
            },
        }

    def export_csv(self, day: str | date_cls | None = None) -> str:
        snapshot = self.snapshot(day)
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(
            ["date", "identity", "status", "first_seen", "last_seen", "sightings", "best_score", "source"]
        )
        for r in snapshot["records"]:
            writer.writerow(
                [
                    r["date"],
                    r["identity"],
                    r["status"],
                    r["first_seen"],
                    r["last_seen"],
                    r["sightings"],
                    r["score"],
                    r["source"],
                ]
            )
        return out.getvalue()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
