"""The grid runner: every (cell, panel seed, model) fit, resumable.

Usage:
    python -m src.sweep --config configs/protocol.yaml
    python -m src.sweep --config configs/smoke.yaml

Resumability: a fit already present in results.db (primary key: panel seed,
kappa, sigma, model id) is skipped, so a killed run continues where it
stopped by re-issuing the same command. The oracle is recomputed per panel
regardless — it costs milliseconds and is idempotent by upsert.

The runner refuses to start unless the proof tests pass: the ablation
identities (P1/P2/P3) and the oracle/falsifier checks are what make the
grid's numbers interpretable, so an edit that breaks them must stop the
science before any compute is spent. Override only for debugging, never for
a recorded run.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import torch
import yaml

from src.generator import generate
from src.model import MODEL_GRID, build_model
from src.oracle import theoretical_floor
from src.store import FitRow, ResultStore
from src.training import Split, fit, oracle_test_mse


def git_commit() -> str:
    """The repo's HEAD, recorded on every row; 'uncommitted' when dirty.

    A dirty tree is allowed to run (smoke tests, development) but its rows
    say so, which keeps the provenance rule honest: a clean recorded run has
    a commit hash, and only those rows belong in the report.
    """
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent.parent
                              ).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"],
                               capture_output=True, text=True, check=True,
                               cwd=Path(__file__).resolve().parent.parent
                               ).stdout.strip()
        return head + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "uncommitted"


def run_proof_tests() -> None:
    """The gate: no grid without passing proofs. See module docstring."""
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-q", "-x"],
        cwd=Path(__file__).resolve().parent.parent)
    if result.returncode != 0:
        raise SystemExit("proof tests failed; the grid will not run")


def model_seed(panel_seed: int, model_id: str) -> int:
    """Deterministic parameter-init seed per (panel, model).

    Same panel seed -> same shared initial weights across the graph rows
    (proof P3 relies on this); different panels -> fresh initialisations.
    """
    return panel_seed * 100 + int(model_id[1])


def run(config: dict[str, Any], skip_tests: bool = False) -> None:
    """Execute the full grid described by one config."""
    if not skip_tests:
        run_proof_tests()

    proto = config["protocol"]
    train_cfg = config["training"]
    run_id = uuid.uuid4().hex[:8]
    commit = git_commit()
    store = ResultStore(config["output"]["results_db"])
    split = Split(train_end=proto["train_steps"],
                  val_end=proto["train_steps"] + proto["val_steps"])
    n_steps = proto["train_steps"] + proto["val_steps"] + proto["test_steps"]

    todo = [(k, s, seed) for k in proto["kappas"] for s in proto["sigmas"]
            for seed in proto["panel_seeds"]]
    print(f"run {run_id} at {commit}: {len(todo)} panels x "
          f"{len(MODEL_GRID)} models")

    for kappa, sigma, seed in todo:
        panel = generate(
            n_series=proto["n_series"], n_steps=n_steps,
            k_neighbours=proto["k_neighbours"], rho=proto["rho"],
            kappa=kappa, sigma=sigma, seed=seed, q=proto["q"],
            burn_in=proto["burn_in"])

        mse_obs, mse_state = oracle_test_mse(panel, split, proto["window"])
        store.record_oracle(seed, kappa, sigma, mse_obs, mse_state,
                            theoretical_floor(panel))

        dump_cfg = config.get("attention_dump", {})
        for model_id in MODEL_GRID:
            if store.has_fit(seed, kappa, sigma, model_id):
                continue
            # Attention frames for the interactive viewer: latent models
            # only, and only the configured seeds. Pure observation during
            # the scoring pass; results are untouched either way.
            dump_path = None
            if (dump_cfg.get("enabled") and model_id in
                    dump_cfg.get("model_ids", []) and seed in
                    dump_cfg.get("panel_seeds", [])):
                from pathlib import Path as _P
                dump_path = (_P(dump_cfg.get("dir", "output/attention")) /
                             f"attn_k{kappa}_s{sigma}_seed{seed}_{model_id}.npz")
            model = build_model(
                model_id, num_series=proto["n_series"],
                abar=torch.from_numpy(panel.abar).to(torch.float32),
                window=proto["window"], d_model=proto["d_model"],
                num_heads=proto["num_heads"],
                seed=model_seed(seed, model_id))
            result = fit(model, panel, split,
                         learning_rate=train_cfg["learning_rate"],
                         max_epochs=train_cfg["max_epochs"],
                         patience=train_cfg["patience"],
                         chunk=train_cfg["chunk"],
                         grad_clip=train_cfg["grad_clip"],
                         attention_dump=dump_path,
                         attention_stride=dump_cfg.get("stride", 20))
            store.record_fit(FitRow(
                run_id=run_id, git_commit=commit, panel_seed=seed,
                kappa=kappa, sigma=sigma, model_id=model_id,
                used_params=result.used_parameters,
                train_seconds=result.train_seconds,
                epochs_run=result.epochs_run, val_mse=result.val_mse,
                test_mse_obs=result.test_mse_obs,
                test_mse_state=result.test_mse_state,
                attention_auc=result.attention_auc))
            print(f"  k={kappa:<5} s={sigma:<5} seed={seed} {model_id}: "
                  f"test {result.test_mse_obs:.4f}  "
                  f"({result.epochs_run} epochs, "
                  f"{result.train_seconds:.0f}s)")
    store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--skip-proof-tests", action="store_true",
                        help="debugging only; never for a recorded run")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        run(yaml.safe_load(handle), skip_tests=args.skip_proof_tests)


if __name__ == "__main__":
    main()
