from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from src.audit.ledger import AuditRecord
from src.clients.models import ClientProfile


class SQLitePortfolioRepository:
    """Zero-setup SQLite persistence with append-only hash-chained audit_log."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        cur = self._conn.cursor()
        cur.executescript(
            """
            PRAGMA journal_mode = WAL;
            PRAGMA synchronous = NORMAL;

            CREATE TABLE IF NOT EXISTS clients (
                client_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                account_type TEXT NOT NULL,
                risk_band TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                initial_cash_paise INTEGER NOT NULL,
                max_issuer_bps INTEGER NOT NULL,
                max_sector_bps INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                seq INTEGER PRIMARY KEY,
                market_day INTEGER NOT NULL,
                client_id TEXT NOT NULL,
                order_id TEXT NOT NULL,
                source_agent TEXT NOT NULL,
                approved INTEGER NOT NULL,
                violations_json TEXT NOT NULL,
                repaired_quantity INTEGER,
                prev_hash TEXT NOT NULL,
                entry_hash TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS daily_snapshots (
                market_day INTEGER NOT NULL,
                client_id TEXT NOT NULL,
                cash_paise INTEGER NOT NULL,
                nav_paise INTEGER NOT NULL,
                breach_count INTEGER NOT NULL,
                PRIMARY KEY (market_day, client_id)
            );
            """
        )
        self._conn.commit()

    def save_clients(self, clients: list[ClientProfile]) -> None:
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO clients (
                client_id, name, account_type, risk_band, horizon_days,
                initial_cash_paise, max_issuer_bps, max_sector_bps
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    c.client_id,
                    c.name,
                    c.account_type,
                    c.risk_band,
                    c.horizon_days,
                    c.initial_cash_paise,
                    c.max_issuer_bps,
                    c.max_sector_bps,
                )
                for c in clients
            ],
        )
        self._conn.commit()

    def save_audit_records(self, records: tuple[AuditRecord, ...]) -> None:
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO audit_log (
                seq, market_day, client_id, order_id, source_agent,
                approved, violations_json, repaired_quantity, prev_hash, entry_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.seq,
                    r.market_day,
                    r.client_id,
                    r.order_id,
                    r.source_agent,
                    1 if r.approved else 0,
                    json.dumps(list(r.violations)),
                    r.repaired_quantity,
                    r.prev_hash,
                    r.entry_hash,
                )
                for r in records
            ],
        )
        self._conn.commit()

    def save_daily_snapshots(self, rows: list[tuple[int, str, int, int, int]]) -> None:
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO daily_snapshots (
                market_day, client_id, cash_paise, nav_paise, breach_count
            ) VALUES (?, ?, ?, ?, ?)
            """,
            rows,
        )
        self._conn.commit()

    def summary_counts(self) -> dict[str, Any]:
        cur = self._conn.cursor()
        clients_cnt = cur.execute("SELECT COUNT(*) FROM clients").fetchone()[0]
        audit_cnt = cur.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]
        snap_cnt = cur.execute("SELECT COUNT(*) FROM daily_snapshots").fetchone()[0]
        return {
            "clients": int(clients_cnt),
            "audit_records": int(audit_cnt),
            "daily_snapshots": int(snap_cnt),
        }

    def close(self) -> None:
        self._conn.close()
