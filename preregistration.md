# Pre-registration: predicted shape of the conditions map

Status: DRAFT — to be finalised and committed before the recorded grid runs.
Protocol frozen in `configs/protocol.yaml`; predictions refer to test MSE on
the observation target, seeds averaged, per the analysis definitions.

1. Available graph gain (M1 - M3) is indistinguishable from 0 at kappa = 0
   and increases monotonically in kappa at every sigma.
2. Memory value (window - memory, per graph row) is indistinguishable from 0
   at sigma = 0 and increases in sigma.
3. Recovery fraction (window column) is highest at high kappa with moderate
   sigma, and degrades as sigma grows: fog makes structure harder to find.
4. Attention AUC against the true wiring is at chance (~0.5) at kappa = 0,
   rises with kappa, falls with sigma.
5. No learnt model beats the oracle beyond seed noise, anywhere.
6. Model-class slack (M4 - oracle) is positive everywhere and grows with
   sigma: the class pays more for its approximations when filtering is hard.

Falsifier lines 1-2 and prediction 5 are lie detectors: a violation stops the
study and indicts the harness, not the science.

Signed: Tim Vos, ____ September 2026 (date on the commit that freezes this).
