# thesis-synthetic

When do a learnt latent graph and a persistent memory pay for themselves in
node-level forecasting? A two-dial synthetic conditions map with an exact
Kalman floor.

Companion to the CSE5001 thesis (the equity study is the motivating
real-world case); design in `synthetic_experiment_maths_and_design.md` in the
thesis folder, taught on the "The Two Dials" page.

## The design in one paragraph

A linear-Gaussian panel generator with known wiring and two independent
dials: coupling `kappa` (creates the information a graph method could use;
provably worthless at 0) and observation noise `sigma` (creates the need for
memory; provably worthless at 0). One forecaster composed of a GraphStrategy
(none / true wiring / latent attention, the attention module carried verbatim
from Tier 3 at training-pipeline commit 76ae398) and a StateStrategy
(window / GRU memory) gives the six models M1..M6. The exact Kalman filter,
run with the true parameters, is the floor no model can beat; the map reports
what fraction of the attainable gain each learnt mechanism recovers at every
dial setting.

## Proofs before compute

`pytest tests` must pass before `src.sweep` will run a grid:

- P1/P2: latent with its mixing forced to zero / to the true wiring is
  bit-identical to the none / true model, under both state backbones.
- P3: initial parameters identical across graph rows from one seed.
- P4: the carried attention equals Tier 3's maths recomputed by hand.
- F1..F5: oracle MSE matches the theoretical floor; sigma=0 gives gain I and
  floor q^2; kappa=0 decouples everything; the generator is stable and
  deterministic; the design document's worked example reproduces to 4 dp.

## Run

    pip install -e ".[dev]"
    pytest tests                                   # the proofs
    python -m src.sweep --config configs/smoke.yaml     # ~5 min end-to-end
    python -m src.sweep --config configs/protocol.yaml  # the recorded grid
    python -m src.analysis --db results.db --out output

The sweep is resumable: re-issue the same command after an interruption and
completed (cell, seed, model) fits are skipped. Results land in SQLite
(`results.db`), one row per fit with commit hash and timings; the analysis
writes `map_quantities.csv` and the heatmaps.

## Pre-registration

`preregistration.md` records the predicted shape of the map per region and is
committed BEFORE the recorded grid runs. Hits and misses both get reported.
