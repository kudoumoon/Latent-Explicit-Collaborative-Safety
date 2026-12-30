# J5 • Does the winning source hide learned information?

Final development contrast after J3/J4. The stationary score f is invariant to
the three histories. With max, a correct ranking by the moving score a can be
invisible. Test u = f + (1 − f) a. For a conditional interpretation the target
of the second component is active danger given no fixed penetration. No
independence is required for the chain identity. The model is not presumed
calibrated. It has restricted inputs and other objectives.

* Use J3's training script, folds, budget and both components. Change only
  composition and masking. Keep J3 source (max, marginal), new maskmax
  (max, conditional), product (smooth, marginal, independence control)
  and primary chain (smooth, conditional). Retrain chain_geo, chain_mean,
  chain_roll and chain_sever. Seven arms times 12 fits on GPU 1. Same 28,400
  MiB request and 480 s estimate. Do not retune.
* Mask only the auxiliary active BCE, normalize per eligible example. Fixed
  contact remains eligible. Across F3, 54 positives among 1,035 eligible.
  Each fold uses training parents only. Save batch counts. All labels,
  including 42 simultaneous dangers, still supervise total risk and source
  objectives as applicable.
* Independent reviewer j_arch requested a frozen J3 composition check.
  Report the component and fused rankings separately. With no refitting,
  the new composition can only raise scores and remove ties. An increase in
  ranking accuracy alone is insufficient. Verify the stationary score stays
  invariant. Report term-specific errors, original requests, contact,
  stable-action controls and literal threshold crossings. A threshold crossed
  with neither component above threshold can arise within a single seed.
* For paid transfer update the second component only with the fixed H5
  non-centre term, then compose per seed and protect as in I. This is an
  uncalibrated transfer test. No extra samples or change to localization.
  Reject as a replacement if it loses warnings or buys safety with excess
  legal warnings. Scope remains offline. Stop at the comparison regardless
  of direction.
