# E4.68-J • Evidence use before deployment

Locked before J1 training. Development only, F3_13_joint_v2 train. The 13 parents are
the units of comparison, with three motion histories and 34 actions each. No new data,
no held-out access, no new sensing, no deployment or execution labels. Reuse the
G4 folds, training-only labels, same-fold frozen alignment and actual HY B9/B21/H
taps. No weights fitted to pooled out-of-fold predictions.

## J1 • Grounding or reading?

The intervention reviewer noted that removal of an entire event tests neither a
selected patch nor its cause. The architecture reviewer noted that G4 already has
an auxiliary contrast restricted to concordant reversals. A third proposal posits
a common motion state across the action bank. Test a simpler change first. At a
fixed local observation, supervise what changes under action and history variation
before averaging. Preserve two outputs and the all-action, all-history risk loss.

* Replay G4 from initialization. Cross old two-moment reader vs marginal reader,
  and old losses vs additional grounding. Names in that order are replay, reader,
  binding, joint. Joint is the candidate, not the best of six after scoring.
* Marginal event = logit of mean sigmoid(vote) under softmax(site), evaluated in
  log space. A signed event statistic, not a calibrated probability. Same parameter
  creation, old two pool weights bypassed. Geometry prior and background unchanged.
* Grounding adds .35 times the mean of balanced signed logistic loss, all measured
  positive-vs-clear action pairs in one history at one patch, and same-action
  across-history pairs not already covered by G4. Normalize each over its valid
  examples per batch. No applicable comparison contributes zero. Keep terms and
  denominators. Only slot 48 sparse synchronized samples (5,728 positive, 158,484
  clear). Local clear only concerns sampled points. Never convert an unknown into
  a negative. Same pixel is not necessarily the same material.
* Retrain joint with geometry-only map and zero hidden input, and spatial mean
  at each time with the HY map (retains map information). Seeds 6801–03, 4 outer
  parent folds, 10 epochs, 3 parent batches per epoch, G4 optimizer and precision.
  Card 1 under project manager, estimate 420 s and 27500 MiB for 72 fits. Fail
  explicitly on bad identities, nonfinite gradients or incomplete folds.
* Preseal probabilities and all five-slot proposals before scoring. Fixed .5.
  Score all 1326, 39 original requests separately, 90 history flips, 208 equal
  length action comparisons, 62 comparisons with a stable alternative. Report
  misses, free and contact warnings, Brier, hit and joint hit. Keep 143 in the
  denominator. Contrast raw with equal frozen H5 corrections and I protection.
  Compare across seeds and parents and distinguish localization from prewarning.
* Test whether the risk uses selected content by exchanging other-history
  features of the same parent with the receiving geometry and links fixed. Keep
  nomination indices fixed. Separate fixed-site votes from joint site and vote.
  Compare non-nominated controls and equal-length stable actions at the same
  addresses. Check signed changes, not just sensitivity. Local use requires
  improvement over global or geometric explanations. No execution benefit inferred.

Independent preflight j_arch approved development conditional on the local label
semantics, controls and loss specification above. Negative findings stay in scope.
