"""The map: turning results.db into the Section 9 quantities.

Usage:
    python -m src.analysis --db results.db --out output

Per (kappa, sigma) cell, averaged over panel seeds with the seed as the unit:

  available gain    G_avail = MSE(M1) - MSE(M3)   (window column)
  recovered gain    G_rec   = MSE(M1) - MSE(M5)
  recovery fraction G_rec / G_avail, where G_avail is meaningfully positive
  memory value      MSE(Mk window) - MSE(Mk memory), per graph row
  model-class slack MSE(M4) - oracle
  structure AUC     time-averaged attention vs the true wiring (latent rows)

Every quantity is written to one tidy CSV plus two heatmap figures. The
claims of the study are about the SHAPE of these maps, not any single cell,
which is why the outputs are per-cell means with per-cell seed spreads and
no multiplicity machinery.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.store import ResultStore

FIT_COLS = ["panel_seed", "kappa", "sigma", "model_id", "test_mse_obs",
            "test_mse_state", "attention_auc", "val_mse", "epochs_run",
            "train_seconds", "used_params"]
ORACLE_COLS = ["panel_seed", "kappa", "sigma", "test_mse_obs",
               "test_mse_state", "theoretical_floor"]


def load(db_path: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every fit and oracle row into dataframes."""
    store = ResultStore(db_path)
    fits = pd.DataFrame(store.all_fits(), columns=FIT_COLS)
    oracle = pd.DataFrame(store.all_oracle(), columns=ORACLE_COLS)
    store.close()
    return fits, oracle


def cell_quantities(fits: pd.DataFrame, oracle: pd.DataFrame) -> pd.DataFrame:
    """One row per (kappa, sigma): the map's quantities, mean and sd over seeds."""
    wide = fits.pivot_table(index=["panel_seed", "kappa", "sigma"],
                            columns="model_id", values="test_mse_obs")
    wide = wide.join(oracle.set_index(["panel_seed", "kappa", "sigma"])
                     [["test_mse_obs", "theoretical_floor"]]
                     .rename(columns={"test_mse_obs": "oracle"}))
    auc = (fits[fits.model_id.isin(["M5", "M6"])]
           .pivot_table(index=["panel_seed", "kappa", "sigma"],
                        columns="model_id", values="attention_auc")
           .rename(columns={"M5": "auc_M5", "M6": "auc_M6"}))
    wide = wide.join(auc)

    per_seed = pd.DataFrame({
        "g_avail_window": wide["M1"] - wide["M3"],
        "g_rec_window": wide["M1"] - wide["M5"],
        "g_avail_memory": wide["M2"] - wide["M4"],
        "g_rec_memory": wide["M2"] - wide["M6"],
        "memory_value_none": wide["M1"] - wide["M2"],
        "memory_value_true": wide["M3"] - wide["M4"],
        "memory_value_latent": wide["M5"] - wide["M6"],
        "slack_M4": wide["M4"] - wide["oracle"],
        "above_floor_M6": wide["M6"] - wide["theoretical_floor"],
        "auc_M5": wide["auc_M5"], "auc_M6": wide["auc_M6"],
        "oracle": wide["oracle"], "floor": wide["theoretical_floor"],
        **{m: wide[m] for m in ["M1", "M2", "M3", "M4", "M5", "M6"]},
    })

    grouped = per_seed.groupby(level=["kappa", "sigma"])
    out = grouped.mean().add_suffix("_mean").join(
        grouped.std(ddof=1).add_suffix("_sd"))
    # Recovery fraction from cell-mean gains, reported only where the
    # available gain is positive beyond its own seed spread: a ratio of two
    # near-zero numbers is noise wearing a percentage sign.
    avail, avail_sd = out["g_avail_window_mean"], out["g_avail_window_sd"].fillna(0)
    out["recovery_fraction_window"] = np.where(
        avail > avail_sd, out["g_rec_window_mean"] / avail, np.nan)
    availm = out["g_avail_memory_mean"]
    out["recovery_fraction_memory"] = np.where(
        availm > out["g_avail_memory_sd"].fillna(0),
        out["g_rec_memory_mean"] / availm, np.nan)
    return out.reset_index()


def heatmap(cells: pd.DataFrame, value: str, title: str, path: Path) -> None:
    """One kappa x sigma heatmap. Sequential single hue, per the house rules."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kappas = sorted(cells.kappa.unique())
    sigmas = sorted(cells.sigma.unique())
    grid = np.full((len(sigmas), len(kappas)), np.nan)
    for _, row in cells.iterrows():
        grid[sigmas.index(row.sigma), kappas.index(row.kappa)] = row[value]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap="Blues")
    ax.set_xticks(range(len(kappas)), [str(k) for k in kappas])
    ax.set_yticks(range(len(sigmas)), [str(s) for s in sigmas])
    ax.set_xlabel("coupling κ")
    ax.set_ylabel("observation noise σ")
    ax.set_title(title)
    for (i, j), v in np.ndenumerate(grid):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="results.db")
    parser.add_argument("--out", default="output")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fits, oracle = load(args.db)
    cells = cell_quantities(fits, oracle)
    cells.to_csv(out / "map_quantities.csv", index=False)
    heatmap(cells, "recovery_fraction_window",
            "Share of the available graph gain the latent graph recovers",
            out / "map_recovery_fraction.png")
    heatmap(cells, "memory_value_latent_mean",
            "Value of memory on the latent row (MSE reduction)",
            out / "map_memory_value.png")
    print(f"wrote {out / 'map_quantities.csv'} and two heatmaps "
          f"({len(cells)} cells)")


if __name__ == "__main__":
    main()
