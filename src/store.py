"""SQLite result store: the manifest discipline without the server.

One file, ``results.db``, one row per completed fit. What Postgres bought the
thesis was concurrent claiming by distributed cloud workers; this study runs
on one laptop, so what is kept is the record — every number on the map
traceable to a config, a seed and a git commit — and what is dropped is the
administration. The class is small and interface-shaped on purpose: if the
study ever outgrows one machine, a Postgres-backed twin is a drop-in.
"""
from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path


_SCHEMA = """
CREATE TABLE IF NOT EXISTS fits (
    run_id        TEXT NOT NULL,
    git_commit    TEXT NOT NULL,
    panel_seed    INTEGER NOT NULL,
    kappa         REAL NOT NULL,
    sigma         REAL NOT NULL,
    model_id      TEXT NOT NULL,
    used_params   INTEGER NOT NULL,
    train_seconds REAL NOT NULL,
    epochs_run    INTEGER NOT NULL,
    val_mse       REAL NOT NULL,
    test_mse_obs  REAL NOT NULL,
    test_mse_state REAL NOT NULL,
    attention_auc REAL,
    created_at    TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (panel_seed, kappa, sigma, model_id)
);
CREATE TABLE IF NOT EXISTS oracle (
    panel_seed    INTEGER NOT NULL,
    kappa         REAL NOT NULL,
    sigma         REAL NOT NULL,
    test_mse_obs  REAL NOT NULL,
    test_mse_state REAL NOT NULL,
    theoretical_floor REAL NOT NULL,
    PRIMARY KEY (panel_seed, kappa, sigma)
);
"""


@dataclass(frozen=True)
class FitRow:
    """One completed fit, exactly as stored."""

    run_id: str
    git_commit: str
    panel_seed: int
    kappa: float
    sigma: float
    model_id: str
    used_params: int
    train_seconds: float
    epochs_run: int
    val_mse: float
    test_mse_obs: float
    test_mse_state: float
    attention_auc: float | None


class ResultStore:
    """The one place fit results live. Resumability = a primary-key lookup."""

    def __init__(self, path: str | Path) -> None:
        self._conn = sqlite3.connect(str(path))
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def has_fit(self, panel_seed: int, kappa: float, sigma: float,
                model_id: str) -> bool:
        """True if this (cell, seed, model) already ran: the runner skips it."""
        cur = self._conn.execute(
            "SELECT 1 FROM fits WHERE panel_seed=? AND kappa=? AND sigma=? "
            "AND model_id=?", (panel_seed, kappa, sigma, model_id))
        return cur.fetchone() is not None

    def record_fit(self, row: FitRow) -> None:
        """Insert one fit; refuses silently overwriting an existing row."""
        self._conn.execute(
            "INSERT INTO fits (run_id, git_commit, panel_seed, kappa, sigma, "
            "model_id, used_params, train_seconds, epochs_run, val_mse, "
            "test_mse_obs, test_mse_state, attention_auc) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (row.run_id, row.git_commit, row.panel_seed, row.kappa, row.sigma,
             row.model_id, row.used_params, row.train_seconds, row.epochs_run,
             row.val_mse, row.test_mse_obs, row.test_mse_state,
             row.attention_auc))
        self._conn.commit()

    def record_oracle(self, panel_seed: int, kappa: float, sigma: float,
                      test_mse_obs: float, test_mse_state: float,
                      theoretical_floor: float) -> None:
        """Upsert the oracle's scores for one (cell, seed)."""
        self._conn.execute(
            "INSERT OR REPLACE INTO oracle VALUES (?,?,?,?,?,?)",
            (panel_seed, kappa, sigma, test_mse_obs, test_mse_state,
             theoretical_floor))
        self._conn.commit()

    def all_fits(self) -> list[tuple]:
        """Every fit row, for the analysis stage."""
        return list(self._conn.execute(
            "SELECT panel_seed, kappa, sigma, model_id, test_mse_obs, "
            "test_mse_state, attention_auc, val_mse, epochs_run, "
            "train_seconds, used_params FROM fits"))

    def all_oracle(self) -> list[tuple]:
        """Every oracle row, for the analysis stage."""
        return list(self._conn.execute(
            "SELECT panel_seed, kappa, sigma, test_mse_obs, test_mse_state, "
            "theoretical_floor FROM oracle"))

    def close(self) -> None:
        self._conn.close()
