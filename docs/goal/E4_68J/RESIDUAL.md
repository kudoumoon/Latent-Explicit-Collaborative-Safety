# J4 • Motion-conditioned residual from a frozen representation

J3 gave two seeds where the fixed source erased all motion contrasts. Reopen
the learned content at the same place without changing either old score.
Lock primary arm local, compare with I8 at the same 156 prepaid tickets and with
centre-only I at zero additional samples. Native probabilities are the G4
ones, no change of proposals. Keep the original I eligibility condition.
Fit only an additive term conditional on the available physical motion.

Read G4's raw multilevel projection and fold-specific alignment from its own
checkpoint, then the action gate, skipping the geometric context summand in
this value v. q is the learned proposal distribution restricted to time 48 and
includes geometry. m is the nonnegative H5 centre support at a given sign
and half of the action. A = max m. Use A times

    E_q[m v] / E_q[m] - E_q[v]

with the whole term zero for no motion. With the same regularization fit
uncentered conditional content (paired), weighted marginal (average),
displaced content, geometric distance weights and a geometric content control
(depth, ray, time and action arrival, 17 rather than 24 channels). Freeze
q, motion, physical correction and G4 score to change only the content under
three negative edits of local. Donors supply their own contextualized features
including learned correspondence, not the original receiver transport.

For each seed, budget and outer fold, keep the H5 physical logit correction at
the corresponding train-fold coefficients. Use that correction plus the H5
geometry fitting offset and H5's same logistic objective over examples and
paired differences (unit L2). At scoring apply each residual to the frozen
correction on top of G4. Evaluate ensemble by averaging the three resulting
probabilities. No sibling feeds a real prediction. G4 reads training parents
in-sample and the test parents out of sample under the same fold. No stacked
training on an out-of-fold table. No inner cross-fitting. This is exploratory.
Compare misses, free/contact costs, Brier, history and stable contrasts, original
commands, directions across seeds and parents. Require a stable tradeoff and
separation from competing controls before any replacement. Frozen physical
costs do not imply identical compute. Estimated 180 s on card 1, 23552 MiB,
144 convex fits. Independent design review j3_review.
