"""SQLite runtime store for live interaction events, impressions, feedback, and rules."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from src.config import EVENT_WEIGHTS, RUNTIME_DB_PATH
from src.rules import EligibilityPolicy


class RuntimeStore:
    """Manages persistent runtime state for dynamic testing, logging, and rule enforcement."""

    def __init__(self, db_path: Path = RUNTIME_DB_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS live_events (
                    event_id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    organization_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    quantity REAL,
                    unit_price_usd REAL,
                    total_usd REAL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS impressions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT NOT NULL,
                    organization_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    rank INTEGER NOT NULL,
                    score REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    anchor_item_id TEXT,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS feedback_actions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    request_id TEXT,
                    organization_id TEXT NOT NULL,
                    item_id TEXT NOT NULL,
                    action_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS policy_state (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS registered_orgs (
                    organization_id TEXT PRIMARY KEY,
                    authorized_user_id TEXT NOT NULL,
                    organization_type TEXT NOT NULL,
                    region TEXT NOT NULL,
                    size TEXT NOT NULL,
                    preferred_categories_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def register_organization(
        self,
        organization_id: str,
        organization_type: str,
        region: str,
        size: str,
        preferred_categories: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        oid = organization_id.strip().upper()
        auth_uid = f"U_{oid}"
        now_iso = datetime.now(timezone.utc).isoformat()
        cats_json = json.dumps(preferred_categories or [])
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO registered_orgs
                (organization_id, authorized_user_id, organization_type, region, size, preferred_categories_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(organization_id) DO UPDATE SET
                    organization_type = excluded.organization_type,
                    region = excluded.region,
                    size = excluded.size,
                    preferred_categories_json = excluded.preferred_categories_json
                """,
                (oid, auth_uid, organization_type, region, size, cats_json, now_iso),
            )
        return {
            "organization_id": oid,
            "authorized_user_id": auth_uid,
            "organization_type": organization_type,
            "region": region,
            "size": size,
            "preferred_categories": preferred_categories or [],
            "created_at": now_iso,
        }

    def get_registered_organizations(self) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM registered_orgs ORDER BY created_at ASC").fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["preferred_categories"] = json.loads(d.pop("preferred_categories_json", "[]"))
            results.append(d)
        return results

    def log_live_event(
        self,
        organization_id: str,
        item_id: str,
        event_type: str,
        date_str: Optional[str] = None,
        quantity: float = 1.0,
        unit_price_usd: float = 0.0,
    ) -> Dict[str, Any]:
        now_iso = datetime.now(timezone.utc).isoformat()
        event_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        event_id = f"LIVE_{uuid.uuid4().hex[:10].upper()}"
        total_usd = round(float(quantity) * float(unit_price_usd), 2) if event_type == "purchase" else None
        qty_val = float(quantity) if event_type == "purchase" else None
        price_val = float(unit_price_usd) if event_type == "purchase" else None

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO live_events
                (event_id, date, organization_id, item_id, event_type, quantity, unit_price_usd, total_usd, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (event_id, event_date, organization_id, item_id, event_type, qty_val, price_val, total_usd, now_iso),
            )
        return {
            "event_id": event_id,
            "date": event_date,
            "organization_id": organization_id,
            "item_id": item_id,
            "event_type": event_type,
            "quantity": qty_val,
            "unit_price_usd": price_val,
            "total_usd": total_usd,
            "created_at": now_iso,
        }

    def log_live_events_batch(
        self,
        organization_id: str,
        items: List[Dict[str, Any]],
        date_str: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Atomically insert multiple live events in a single SQLite transaction."""
        now_iso = datetime.now(timezone.utc).isoformat()
        event_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        created: List[Dict[str, Any]] = []
        rows_to_insert = []
        for entry in items:
            event_type = entry["event_type"]
            qty = float(entry.get("quantity", 1.0))
            price = float(entry.get("unit_price_usd", 0.0))
            event_id = f"LIVE_{uuid.uuid4().hex[:10].upper()}"
            total_usd = round(qty * price, 2) if event_type == "purchase" else None
            qty_val = qty if event_type == "purchase" else None
            price_val = price if event_type == "purchase" else None
            rows_to_insert.append(
                (event_id, event_date, organization_id, entry["item_id"], event_type, qty_val, price_val, total_usd, now_iso)
            )
            created.append(
                {
                    "event_id": event_id,
                    "date": event_date,
                    "organization_id": organization_id,
                    "item_id": entry["item_id"],
                    "event_type": event_type,
                    "quantity": qty_val,
                    "unit_price_usd": price_val,
                    "total_usd": total_usd,
                    "created_at": now_iso,
                }
            )
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO live_events
                (event_id, date, organization_id, item_id, event_type, quantity, unit_price_usd, total_usd, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
        return created

    def get_live_events_df(self, products: pd.DataFrame, organizations: pd.DataFrame) -> pd.DataFrame:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT rowid AS _live_rowid, * FROM live_events ORDER BY rowid ASC"
            ).fetchall()
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame([dict(r) for r in rows])
        df["date"] = pd.to_datetime(df["date"])
        df = df.merge(
            products[["item_id", "item_name", "category", "supplier_id", "reference_price_usd"]],
            on="item_id",
            how="left",
        )
        df = df.merge(
            organizations[["organization_id", "organization_type", "region", "size"]],
            on="organization_id",
            how="left",
        )
        df["organization_type"] = df["organization_type"].fillna("Hospital")
        df["region"] = df["region"].fillna("Unknown")
        df["size"] = df["size"].fillna("Medium")
        df["transaction_id"] = df["event_id"].where(df["event_type"] == "purchase", None)
        df["event_weight"] = df["event_type"].map(EVENT_WEIGHTS).fillna(1.0)
        return df

    def get_state_revision(self) -> tuple:
        """Return a lightweight fingerprint detecting any event or org-profile change."""
        with self._connect() as conn:
            ev_row = conn.execute(
                "SELECT COUNT(*) AS cnt, COALESCE(MAX(rowid), 0) AS mx FROM live_events"
            ).fetchone()
            org_rows = conn.execute(
                "SELECT organization_id, organization_type, region, size, preferred_categories_json "
                "FROM registered_orgs ORDER BY organization_id"
            ).fetchall()
        reg_sig = tuple(tuple(r) for r in org_rows)
        return (int(ev_row["cnt"]), int(ev_row["mx"]), reg_sig)

    def clear_live_events(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM live_events")
            return cur.rowcount

    def log_impressions(
        self,
        request_id: str,
        organization_id: str,
        items: List[Dict[str, Any]],
        model_version: str,
        mode: str = "dashboard",
        anchor_item_id: Optional[str] = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.executemany(
                """
                INSERT INTO impressions
                (request_id, organization_id, item_id, rank, score, model_version, mode, anchor_item_id, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        request_id,
                        organization_id,
                        item["item_id"],
                        idx + 1,
                        float(item["score"]),
                        model_version,
                        mode,
                        anchor_item_id,
                        now_iso,
                    )
                    for idx, item in enumerate(items)
                ],
            )

    def log_feedback(
        self,
        organization_id: str,
        item_id: str,
        action_type: str,
        request_id: Optional[str] = None,
    ) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO feedback_actions (request_id, organization_id, item_id, action_type, timestamp)
                VALUES (?, ?, ?, ?, ?)
                """,
                (request_id, organization_id, item_id, action_type, now_iso),
            )

    def get_recent_impressions(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM impressions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_feedback(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback_actions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]

    def get_policy(self) -> EligibilityPolicy:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT value_json FROM policy_state WHERE key = 'active_policy'"
            ).fetchone()
        if not row:
            return EligibilityPolicy()
        return EligibilityPolicy.from_dict(json.loads(row["value_json"]))

    def save_policy(self, policy: EligibilityPolicy) -> None:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO policy_state (key, value_json, updated_at)
                VALUES ('active_policy', ?, ?)
                ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json, updated_at = excluded.updated_at
                """,
                (json.dumps(policy.to_dict()), now_iso),
            )
