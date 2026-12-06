"""SQLite persistence layer for CausalTwin datasets, telemetry, graphs, and interventions."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from backend.config import ALL_MODEL_COLUMNS, DEFAULT_DB_PATH


def _utc_now() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).isoformat()


class DatabaseError(RuntimeError):
    """Raised when a SQLite persistence operation fails."""


class CausalTwinDB:
    """Thread-safe SQLite repository for telemetry, causal graphs, and intervention logs."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise DatabaseError(f"Database operation failed: {exc}") from exc
        finally:
            conn.close()

    def _init_schema(self) -> None:
        """Create required SQLite tables and indexes if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS datasets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT NOT NULL,
                    source TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    failure_rate REAL NOT NULL,
                    columns_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sensor_readings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    reading_index INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    temperature REAL NOT NULL,
                    vibration REAL NOT NULL,
                    pressure REAL NOT NULL,
                    motor_speed REAL NOT NULL,
                    operating_hours REAL NOT NULL,
                    lubrication_quality REAL NOT NULL DEFAULT 84.0,
                    cooling_efficiency REAL NOT NULL DEFAULT 85.0,
                    machine_failure INTEGER NOT NULL,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_sensor_dataset
                    ON sensor_readings(dataset_id, reading_index);

                CREATE TABLE IF NOT EXISTS causal_graphs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    algorithm TEXT NOT NULL,
                    nodes_json TEXT NOT NULL,
                    edges_json TEXT NOT NULL,
                    comparison_json TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_graphs_dataset_version
                    ON causal_graphs(dataset_id, version DESC);

                CREATE TABLE IF NOT EXISTS interventions_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dataset_id INTEGER NOT NULL,
                    source_variable TEXT NOT NULL,
                    target_variable TEXT NOT NULL,
                    baseline_value REAL NOT NULL,
                    intervened_value REAL NOT NULL,
                    predicted_failure_delta REAL,
                    observed_failure_delta REAL,
                    evidence_type TEXT NOT NULL,
                    notes TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
                );
                """
            )
            # Lightweight schema migration for databases created prior to 7-sensor expansion
            existing_cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(sensor_readings)").fetchall()
            }
            if "lubrication_quality" not in existing_cols:
                conn.execute(
                    "ALTER TABLE sensor_readings ADD COLUMN lubrication_quality REAL NOT NULL DEFAULT 84.0;"
                )
            if "cooling_efficiency" not in existing_cols:
                conn.execute(
                    "ALTER TABLE sensor_readings ADD COLUMN cooling_efficiency REAL NOT NULL DEFAULT 85.0;"
                )

    def create_dataset(
        self,
        name: str,
        source: str,
        df: pd.DataFrame,
    ) -> int:
        """Persist a new telemetry dataset and all its sensor readings."""
        if df.empty:
            raise ValueError("Cannot store an empty dataset.")
        missing = [c for c in ALL_MODEL_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Dataset missing required columns: {missing}")

        now = _utc_now()
        failure_rate = float(df["machine_failure"].mean())
        columns_json = json.dumps(list(df.columns))

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO datasets (name, source, row_count, failure_rate, columns_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (name, source, int(len(df)), failure_rate, columns_json, now),
            )
            dataset_id = int(cursor.lastrowid)
            self._insert_readings(conn, dataset_id, df, start_index=0)
        return dataset_id

    def append_readings(self, dataset_id: int, df: pd.DataFrame) -> int:
        """Append new sensor rows to an existing dataset and update summary metadata."""
        if df.empty:
            raise ValueError("Cannot append an empty dataframe.")

        with self._connect() as conn:
            row = conn.execute(
                "SELECT row_count FROM datasets WHERE id = ?",
                (dataset_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"Dataset {dataset_id} not found.")

            start_index = int(row["row_count"])
            self._insert_readings(conn, dataset_id, df, start_index=start_index)

            stats = conn.execute(
                """
                SELECT COUNT(*) AS cnt, AVG(machine_failure) AS fail_rate
                FROM sensor_readings
                WHERE dataset_id = ?
                """,
                (dataset_id,),
            ).fetchone()

            conn.execute(
                """
                UPDATE datasets
                SET row_count = ?, failure_rate = ?
                WHERE id = ?
                """,
                (int(stats["cnt"]), float(stats["fail_rate"] or 0.0), dataset_id),
            )
            return int(stats["cnt"])

    def _insert_readings(
        self,
        conn: sqlite3.Connection,
        dataset_id: int,
        df: pd.DataFrame,
        start_index: int,
    ) -> None:
        now = _utc_now()
        timestamps = (
            df["timestamp"].astype(str).tolist()
            if "timestamp" in df.columns
            else [now] * len(df)
        )
        records = [
            (
                dataset_id,
                start_index + idx,
                timestamps[idx],
                float(row.temperature),
                float(row.vibration),
                float(row.pressure),
                float(row.motor_speed),
                float(row.operating_hours),
                float(row.lubrication_quality),
                float(row.cooling_efficiency),
                int(row.machine_failure),
            )
            for idx, row in enumerate(df.itertuples(index=False))
        ]
        conn.executemany(
            """
            INSERT INTO sensor_readings (
                dataset_id, reading_index, timestamp,
                temperature, vibration, pressure, motor_speed, operating_hours,
                lubrication_quality, cooling_efficiency, machine_failure
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )

    def list_datasets(self) -> List[Dict[str, Any]]:
        """Return all stored datasets ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM datasets ORDER BY id DESC"
            ).fetchall()
        return [
            {
                "dataset_id": int(r["id"]),
                "name": r["name"],
                "source": r["source"],
                "row_count": int(r["row_count"]),
                "failure_rate": float(r["failure_rate"]),
                "columns": json.loads(r["columns_json"]),
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def get_dataset_summary(self, dataset_id: int) -> Dict[str, Any]:
        """Return metadata for a specific dataset."""
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM datasets WHERE id = ?",
                (dataset_id,),
            ).fetchone()
        if r is None:
            raise KeyError(f"Dataset {dataset_id} not found.")
        return {
            "dataset_id": int(r["id"]),
            "name": r["name"],
            "source": r["source"],
            "row_count": int(r["row_count"]),
            "failure_rate": float(r["failure_rate"]),
            "columns": json.loads(r["columns_json"]),
            "created_at": r["created_at"],
        }

    def load_readings_df(
        self,
        dataset_id: int,
        limit: Optional[int] = None,
    ) -> pd.DataFrame:
        """Load telemetry rows for a dataset as a chronological pandas DataFrame."""
        query = (
            "SELECT reading_index, timestamp, temperature, vibration, pressure, "
            "motor_speed, operating_hours, lubrication_quality, cooling_efficiency, machine_failure "
            "FROM sensor_readings WHERE dataset_id = ? ORDER BY reading_index ASC"
        )
        params: tuple[Any, ...] = (dataset_id,)
        if limit is not None:
            query = (
                "SELECT * FROM ("
                "SELECT reading_index, timestamp, temperature, vibration, pressure, "
                "motor_speed, operating_hours, lubrication_quality, cooling_efficiency, machine_failure "
                "FROM sensor_readings WHERE dataset_id = ? ORDER BY reading_index DESC LIMIT ?"
                ") ORDER BY reading_index ASC"
            )
            params = (dataset_id, int(limit))

        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)
        if df.empty:
            raise KeyError(f"No sensor readings found for dataset {dataset_id}.")
        return df

    def save_causal_graph(
        self,
        dataset_id: int,
        algorithm: str,
        nodes: List[Dict[str, Any]],
        edges: List[Dict[str, Any]],
        comparison: List[Dict[str, Any]],
        notes: str = "",
    ) -> int:
        """Persist a new versioned causal graph snapshot and return its version number."""
        now = _utc_now()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT COALESCE(MAX(version), 0) AS max_ver FROM causal_graphs WHERE dataset_id = ?",
                (dataset_id,),
            ).fetchone()
            next_version = int(row["max_ver"]) + 1
            conn.execute(
                """
                INSERT INTO causal_graphs (
                    dataset_id, version, algorithm, nodes_json, edges_json, comparison_json, notes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    next_version,
                    algorithm,
                    json.dumps(nodes),
                    json.dumps(edges),
                    json.dumps(comparison),
                    notes,
                    now,
                ),
            )
        return next_version

    def get_latest_causal_graph(self, dataset_id: int) -> Optional[Dict[str, Any]]:
        """Fetch the latest causal graph snapshot for a dataset, or None if undiscovered."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM causal_graphs
                WHERE dataset_id = ?
                ORDER BY version DESC
                LIMIT 1
                """,
                (dataset_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "dataset_id": int(row["dataset_id"]),
            "version": int(row["version"]),
            "algorithm": row["algorithm"],
            "nodes": json.loads(row["nodes_json"]),
            "edges": json.loads(row["edges_json"]),
            "comparison": json.loads(row["comparison_json"]),
            "notes": row["notes"],
            "created_at": row["created_at"],
        }

    def list_graph_history(self, dataset_id: int) -> List[Dict[str, Any]]:
        """List version history metadata for causal graphs of a dataset."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT version, algorithm, notes, created_at, edges_json
                FROM causal_graphs
                WHERE dataset_id = ?
                ORDER BY version DESC
                """,
                (dataset_id,),
            ).fetchall()
        return [
            {
                "version": int(r["version"]),
                "algorithm": r["algorithm"],
                "edge_count": len(json.loads(r["edges_json"])),
                "notes": r["notes"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]

    def log_intervention(
        self,
        dataset_id: int,
        source_variable: str,
        target_variable: str,
        baseline_value: float,
        intervened_value: float,
        evidence_type: str,
        predicted_failure_delta: Optional[float] = None,
        observed_failure_delta: Optional[float] = None,
        notes: str = "",
    ) -> int:
        """Record a simulated or experimentally validated intervention."""
        now = _utc_now()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO interventions_log (
                    dataset_id, source_variable, target_variable,
                    baseline_value, intervened_value,
                    predicted_failure_delta, observed_failure_delta,
                    evidence_type, notes, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    source_variable,
                    target_variable,
                    float(baseline_value),
                    float(intervened_value),
                    predicted_failure_delta,
                    observed_failure_delta,
                    evidence_type,
                    notes,
                    now,
                ),
            )
            return int(cursor.lastrowid)

    def get_experimental_validations(self, dataset_id: int) -> List[Dict[str, Any]]:
        """Return all experimentally validated interventions for a dataset."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM interventions_log
                WHERE dataset_id = ? AND evidence_type = 'experimental'
                ORDER BY id DESC
                """,
                (dataset_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_interventions_history(self, dataset_id: int) -> List[Dict[str, Any]]:
        """Return all logged interventions (simulated + experimental) for a dataset."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM interventions_log
                WHERE dataset_id = ?
                ORDER BY id DESC
                """,
                (dataset_id,),
            ).fetchall()
        return [dict(r) for r in rows]
