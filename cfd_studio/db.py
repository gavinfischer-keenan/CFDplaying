"""SQLite persistence layer for geometry library, base transform, and CFD runs."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import DB_PATH, ensure_dirs


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def init_db(db_path: Path = DB_PATH) -> None:
    ensure_dirs()
    with sqlite3.connect(db_path, timeout=15.0) as conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS parts (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                slug TEXT NOT NULL UNIQUE,
                role TEXT NOT NULL,           -- 'base' or 'mod'
                category TEXT NOT NULL,       -- 'body', 'roof_rack', 'top_box', 'fairing', 'sealing', 'other'
                original_filename TEXT NOT NULL,
                raw_path TEXT NOT NULL,
                stl_path TEXT NOT NULL,
                notes TEXT DEFAULT '',
                stats_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT DEFAULT '',
                preset TEXT NOT NULL,         -- 'quick_aero', 'eng_aero', 'whistle_hunter', 'roof_zoom_whistle'
                status TEXT NOT NULL,         -- 'queued', 'meshing', 'solving', 'postprocessing', 'completed', 'failed', 'cancelled'
                progress_pct REAL DEFAULT 0.0,
                stage_message TEXT DEFAULT '',
                part_ids_json TEXT NOT NULL,
                config_json TEXT NOT NULL,
                metrics_json TEXT DEFAULT '{}',
                case_dir TEXT NOT NULL,
                error_message TEXT DEFAULT '',
                pid INTEGER DEFAULT NULL,
                created_at TEXT NOT NULL,
                started_at TEXT DEFAULT NULL,
                finished_at TEXT DEFAULT NULL
            );
            """
        )
        # Seed default canonical base transform if absent
        cur = conn.execute("SELECT value FROM settings WHERE key = 'base_transform'")
        if cur.fetchone() is None:
            default_transform = {
                "unit_scale": 1.0,       # multiplier from raw file units -> meters
                "unit_label": "m",
                "yaw_deg": 0.0,          # rotation around Z so truck nose points toward -X
                "pitch_deg": 0.0,
                "roll_deg": 0.0,
                "ground_clip_m": 0.008,  # clip 8mm into Z=0 ground plane for clean tire contact patch
                "center_y": True,
                "shift_x_nose_to_zero": True,
                "origin_offset": [0.0, 0.0, 0.0],
                "auto_computed": False,
                "base_part_id": None,
            }
            conn.execute(
                "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)",
                ("base_transform", json.dumps(default_transform), utc_now()),
            )


@contextmanager
def get_conn(db_path: Path = DB_PATH):
    conn = sqlite3.connect(db_path, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def get_setting(key: str, default: Any = None) -> Any:
    with get_conn() as conn:
        row = conn.execute("SELECT value FROM settings WHERE key = ?", (key,)).fetchone()
        if not row:
            return default
        return json.loads(row["value"])


def set_setting(key: str, value: Any) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at
            """,
            (key, json.dumps(value), utc_now()),
        )


def list_parts() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM parts ORDER BY CASE WHEN role='base' THEN 0 ELSE 1 END, created_at ASC"
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["stats"] = json.loads(d.pop("stats_json"))
            out.append(d)
        return out


def get_part(part_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        r = conn.execute("SELECT * FROM parts WHERE id = ?", (part_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["stats"] = json.loads(d.pop("stats_json"))
        return d


def insert_part(part: dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO parts (id, name, slug, role, category, original_filename, raw_path, stl_path, notes, stats_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                part["id"],
                part["name"],
                part["slug"],
                part["role"],
                part["category"],
                part["original_filename"],
                part["raw_path"],
                part["stl_path"],
                part.get("notes", ""),
                json.dumps(part["stats"]),
                part.get("created_at", utc_now()),
            ),
        )


def delete_part(part_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM parts WHERE id = ?", (part_id,))
        return cur.rowcount > 0


def list_runs() -> list[dict[str, Any]]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["part_ids"] = json.loads(d.pop("part_ids_json"))
            d["config"] = json.loads(d.pop("config_json"))
            d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
            out.append(d)
        return out


def get_run(run_id: str) -> dict[str, Any] | None:
    with get_conn() as conn:
        r = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["part_ids"] = json.loads(d.pop("part_ids_json"))
        d["config"] = json.loads(d.pop("config_json"))
        d["metrics"] = json.loads(d.pop("metrics_json") or "{}")
        return d


def insert_run(run: dict[str, Any]) -> None:
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO runs (
                id, name, description, preset, status, progress_pct, stage_message,
                part_ids_json, config_json, metrics_json, case_dir, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run["id"],
                run["name"],
                run.get("description", ""),
                run["preset"],
                run.get("status", "queued"),
                run.get("progress_pct", 0.0),
                run.get("stage_message", "Queued"),
                json.dumps(run["part_ids"]),
                json.dumps(run["config"]),
                json.dumps(run.get("metrics", {})),
                run["case_dir"],
                run.get("created_at", utc_now()),
            ),
        )


def update_run(run_id: str, **fields: Any) -> None:
    if not fields:
        return
    cols = []
    vals = []
    for k, v in fields.items():
        if k in ("metrics", "config", "part_ids"):
            cols.append(f"{k}_json = ?")
            vals.append(json.dumps(v))
        else:
            cols.append(f"{k} = ?")
            vals.append(v)
    vals.append(run_id)
    with get_conn() as conn:
        conn.execute(f"UPDATE runs SET {', '.join(cols)} WHERE id = ?", vals)


def delete_run(run_id: str) -> bool:
    with get_conn() as conn:
        cur = conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        return cur.rowcount > 0
