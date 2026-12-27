<div align="center">

# LECS · Latent-Explicit Collaborative Safety

**Spatial memory for action safety in interactive video world models**

[中文](README.md)　·　[Research snapshot][snapshot]　·　[Implementation][code]　·　[Case viewer][viewer]　·　[Per-query data][data]

<img src="docs/figures/lecs/concept.png" width="100%" alt="A camera faces away from a previously seen orange partition. A proposed path crosses the partition."/>

<sub>Concept illustration. The orange partition is outside the current field of view.</sub>

</div>

## What should an agent remember after turning away?

A wall and an opening can produce the same current view but require opposite decisions about a backward step. LECS asks which observations a finite memory should retain to assess a proposed motion **before execution**. Ordinary contact is allowed. Missing evidence can defer a decision.

[**E4 v2 · Action-conditioned history and model behavior**](docs/E4_V2.md)

[**E4.67-C10 · History writes before action-specific checks**](docs/goal/E4_67C10/results.md) · [Audit](docs/goal/E4_67C10/audit.md)　With one sample per selected block, two H writers covered 294 and 300 of 342 actions with inspectable evidence. Both covered only 11 of 41 blocked actions with disagreeing alerts. V3 remains frozen.

[**E4.67-C10 · Historical evidence and action risk**](docs/goal/E4_67C10/README.md) · [Localization and paired supervision](docs/goal/E4_67C10/findings.md)　Controlled localization saturates. Paired supervision improves relative discrimination with H but raises false alarms.

[**E4.67-C9 · Which action does a change in history affect?**](docs/goal/E4_67C9/README.md) · [Attribution](docs/goal/E4_67C9/content.md) · [Tables](docs/goal/E4_67C9/tables.md) · [Audit](docs/goal/E4_67C9/audit.md)

All 321 HY histories were captured. A fixed template at observed locations scored 42.47% on the primary comparison, versus 28.88% for current local H. A third geometric reference reveals a directional signal with scene-sensitive magnitude. We stop scaling the per-source scalar correction. End-to-end safety gains remain unverified.

[**E4.67-C9 · What even an ideal source coefficient cannot fix**](docs/goal/E4_67C9/ceiling.md) · [Physical responses](docs/goal/E4_67C9/geometry_limit.md) · [Matched counts](docs/goal/E4_67C9/Shape/results.svg)

Of 181 missed hazards, 116 cannot be individually corrected along the extrapolation difference while preserving all correct actions. Among single-track misses, 27 can be corrected only with velocity overlap and 12 only with the difference in that comparison. Both audits independently reproduced these development-set capacity bounds.

[**E4.67-C9-C0 · Can motion sources be distinguished?**](docs/goal/E4_67C9/coverage.md) · [Source hypotheses](docs/goal/E4_67C9/sources.md)

Of 90 development histories, 12 have no eligible track, 52 have one and 26 support a within-history source swap. Centering velocity–acceleration differences by action length leaves 10.96% of their squared magnitude. The audit covers all 321 histories. Safety gains remain open.

[**E4.67-C9-A · Which route becomes risky?**](docs/goal/E4_67C9/report.md) · [Results](docs/goal/E4_67C9/A/results.svg) · [Independent review](docs/goal/E4_67C9/review.md)

On 59 matched development history pairs, the full local depth readout passed the action-specific change test in 37.94% of cases under scene weighting. Its within-group permutation mean was 26.98%. Only 1.68% passed all four binary decisions. Quadratic extrapolation caught 37 additional dynamic blocks, missed 25 previously detected ones and added a net 142 false alarms on free moves.

[**SafeMoveBench development data**](docs/goal/SAFEMOVEBENCH/README.md) · [Research retrospective](docs/goal/SAFEMOVEBENCH/retrospective.md) · [Reader](docs/goal/SAFEMOVEBENCH/usage.md) · [Verification](docs/goal/SAFEMOVEBENCH/review.md)

We checked 2,115 training and development requests and decoded 417 RGB-D histories, including all 321 counterfactual histories. Excluding the original action and stop, 59 of 90 development history pairs offer a changing route and an equally long route that stays free. In eight pairs from five groups, two routes switch safety in opposite directions. These counts describe dataset coverage. Model performance remains untested on the new interface.

[**E4.67-C8-H · Can a path stay blocked after an obstacle leaves its old location?**](docs/goal/E4_67C8H/report.md) · [Overall and paired results](docs/goal/E4_67C8H/response.svg) · [Independent checks](docs/goal/E4_67C8H/review.md)

In C5, all previously penetrating rays measured greater depths for 93 candidates. Of these, 33 still penetrated an obstacle. Rechecking geometry in the old patch reduced misses from 28 to 4 among 396 penetrations, with all 612 normal actions passing. B33 differences distinguished changes hidden from two local snapshots. Single-slot and global controls could do so too. The joint policy gained no support for the 48 unresolved blocked candidates in V11. The incremental decision benefit of hidden features remains open. V3 stays frozen.

[**E4.67-C8-G · Why did retaining evidence leave decisions unchanged?**](docs/goal/E4_67C8G/report.md) · [Retention and decisions](docs/goal/E4_67C8G/response.svg) · [Independent checks](docs/goal/E4_67C8G/review.md)

We encoded 79 observed HY prefixes to exclude future frames. With 390 blocks, adding hidden responses to learned geometry gained seven retrievals and lost one, all on actions V3 already rejected. Just one of the 48 unresolved blocked actions had both historical and current witnesses. The joint policy kept 51 of its 52 supporting blocks but proposed none of them. V3 released no action. The replay establishes no improvement in safe execution. V3 stays frozen.

[**E4.67-C8-F · Which historical locations should we check first?**](docs/goal/E4_67C8F/report.md) · [Proposals and hits](docs/goal/E4_67C8F/response.svg) · [Independent checks and recovery](docs/goal/E4_67C8F/review.md)

With up to two depth summaries and one detailed check, the frozen C4 joint head found historical evidence for 92 of 139 blocked actions. A separately fitted geometry head found evidence for 69. Their top-two lists differed by 22 in coverage. Restricting access to the most recent half of the old slots cost the joint head 24 prior hits. In 22 of those cases no supporting point remained accessible. Two ways of removing the response gap between bins both hurt localization but changed alarms in opposite directions. This V11 development panel lacks matched V3 decisions.

[**E4.67-C8-E · Which historical block deserves a detailed check?**](docs/goal/E4_67C8E/report.md) · [Matched comparisons](docs/goal/E4_67C8E/response.svg) · [Review and recovery](docs/goal/E4_67C8E/review.md)

Reading depth summaries for up to two shortlisted blocks before checking one raised evidence hits from 87/139 to 92/139 or 93/139. Both shortlists gained four net hits among the 92 missed alarms. The frozen head stays in place. Closed-loop safety remains untested.

[**E4.67-C8-D · Which local responses separate two candidate actions?**](docs/goal/E4_67C8D/report.md) · [Depth comparison](docs/goal/E4_67C8D/response.svg) · [Review](docs/goal/E4_67C8D/review.md)

The frozen C4 head queried only the first three of eight bins. Swapping bins one and three improved mirrored rankings from 28/55 to 34/55. First-choice evidence hits fell from 87/139 to 79/139 and false alarms on free actions rose from 49/617 to 67/617. The original head remains frozen.

[**E4.67-C8-C · How do depth and address weights shape the response to history?**](docs/goal/E4_67C8C/report.md) · [Figure](docs/goal/E4_67C8C/response.svg) · [Review](docs/goal/E4_67C8C/review.md)

Uniform address weighting preserved the contrast sign in three cases from two development history pairs. In Q1, the free route scored 68.01% originally, 30.51% after swapping address weights, 35.53% after swapping depth weights and 50.93% after swapping both. These are offline readout diagnostics.

[**E4.67-C8-B · Do the same historical sources raise both risk scores?**](docs/goal/E4_67C8B/report.md) · [Figure](docs/goal/E4_67C8B/response.svg) · [Review](docs/goal/E4_67C8B/review.md)

The false alarm on the free route in Q1 persisted after swapping seven evidence-bearing states. In Q2 and Q3, scores on the blocked route fell by about 19–20 percentage points but remained above threshold. In the reverse exchange, matched controls also triggered alarms. The three cases come from two development history pairs.

[**E4.67-C8-A · Which route responds more to a change in history?**](docs/goal/E4_67C8A/report.md) · [Figure](docs/goal/E4_67C8A/response.svg) · [Review](docs/goal/E4_67C8A/review.md)

The frozen C4 head raised alarms in all three blocked cells and in four of nine free cells. The two cases with a stronger response on the blocked route share a history pair. In the other pair the free route changed more. These are development diagnostics. No actions were executed.

[**E4.67-C7-F · Does matching a historical source improve risk estimates?**](docs/goal/E4_67C7F/report.md) · [Figure](docs/goal/E4_67C7F/comparison.svg) · [Review](docs/goal/E4_67C7F/review.md)

Of 1,031 matched action–source pairs with physical support, 983 also had support in the other view. The response code retrieved evidence for 69/139 blocked candidates, compared with 87/139 for C4. Feedback and static CG follow-up both reached 95/139 on development data. C4 and V3 remain frozen.

[**E4.67-C7-E · Predicting a query result and choosing where to look**](docs/goal/E4_67C7E/report.md) · [Figure](docs/goal/E4_67C7E/comparison.svg) · [Review](docs/goal/E4_67C7E/review.md)

At C4’s chosen address, the four-state HY reader scored .07401 on support Brier, compared with .09177 for geometry and .07351 for the binary reader. With open search, it found evidence for 82/139 blocked actions versus 87/139 for C4. Moving the obstacle closer lowered support more than a color change in 33 of 38 cases where evidence remained at the same address. We retain C4 and keep existing evidence pending physical review.

[**E4.67-C7-D · Which historical observations matter for an action?**](docs/goal/E4_67C7D/report.md) · [Figure](docs/goal/E4_67C7D/comparison.svg) · [Review](docs/goal/E4_67C7D/review.md)

On blocks known to support just one action, paired supervision raised direction accuracy from 93.60% to 95.55%. Geometry alone reached 99.50%. Searching all eligible addresses, both paired and unpaired readers found evidence for 88/139 blocked actions, compared with 87/139 for C4. The paired reader trailed C4 on risk Brier score and mirrored action ranking. In two new alerts without evidence it still predicted strong support. We retain C4 as a reference.

[**E4.67-C7-C · Can risk and evidence readers share features and still work independently?**](docs/goal/E4_67C7C/report.md) · [Figure](docs/goal/E4_67C7C/outputs.svg) · [Review](docs/goal/E4_67C7C/review.md)

Disabling either private branch left the other output unchanged across 759 candidates. Sharing raised 30 more alarms on blocked candidates and 50 more false alarms on free candidates, with 5 fewer first hits. V3 stays frozen.

[**E4.67-C7-B · Does an alarm depend on the evidence retrieved?**](docs/goal/E4_67C7B/report.md) · [Figure](docs/goal/E4_67C7B/residual.svg) · [Independent audit](docs/goal/E4_67C7B/review.md)

Adding the local residual raised 7 additional alarms for 139 blocked candidates and 18 more false alarms for 617 free candidates. Of those 7, three gained a first hit but still triggered after withdrawal, two needed the residual at previously identified supporting blocks, and two lacked a witness. Frozen readout on development data only. V3 remains frozen.

[**E4.67-C7-A · Where does spatial alignment help?**](docs/goal/E4_67C7A/report.md) · [Figure](docs/goal/E4_67C7A/registration.svg) · [Review](docs/goal/E4_67C7A/review.md)

The aligned readout located historical witnesses for 87 of 139 blocked candidates, compared with 58 for a position template. A row-plus-column approximation retained 85 hits and lowered Brier error but missed seven more blocked candidates.

[**E4.67-C6 · How much does the risk head use historical evidence?**](docs/goal/E4_67C6/report.md) · [Figure](docs/goal/E4_67C6/readout.svg) · [Review](docs/goal/E4_67C6/review.md)

Of 37 initial alarms in the matched subset, replacing hidden states at all witness blocks removed 18 alarms. Control replacements removed three. Replacing the top block removed none. Relative performance against NoPeWorld Prediction varied across groups.

[**E4.67-C5 · Predicting the value of a review**](docs/goal/E4_67C5/report.md) · [Figure](docs/goal/E4_67C5/value.png) · [Review](docs/goal/E4_67C5/review.md)

Explicit and joint selectors each corrected 24 of 28 false passes. The four remaining errors had witnesses outside the original patches. Earlier DiT states changed with subsequent observations even when the VAE prefix matched exactly.

[**E4.67-C4 · From retrieval to decision value**](docs/goal/E4_67C4/report.md) · [Figure](docs/goal/E4_67C4/evidence.png) · [Review](docs/goal/E4_67C4/review.md)

Evidence supervision improved localization from 72 to 87 hits in 139 blocked actions. In controlled revisits, a fresh depth patch corrected 9 of 32 false passes with joint selection and 32 with sparse-first selection. The errors represent eight distinct actions. Sparse selection always chose the thinner post.

[**E4.67-C3 · Cross-view features and action evidence**](docs/goal/E4_67C3/report.md) · [Results chart](docs/goal/E4_67C3/views.png) · [Independent review](docs/goal/E4_67C3/review.md)

A geometric baseline led surface matching. Historical retrieval improved from 87 to 89 hits, identical to direct feature comparisons. Both gains came from one group. Only 15 of the 89 selected patches met the strict correspondence criterion.

[**E4.67-C2 · Action queries and local historical evidence**](docs/goal/E4_67C2/report.md) · [Results chart](docs/goal/E4_67C2/retrieval.png) · [Independent review](docs/goal/E4_67C2/review.md)

Top-ranked patches contained historical evidence for 87 of 139 blocked candidates with content and camera cues, 86 with hidden states and 84 with the internal pairing. The pairing ranked 35 of 55 matched pairs correctly and also localized evidence in 19. Decision benefits remain open.

[**E4.67-C1 · Content, viewpoint and history**](docs/goal/E4_67C1/report.md) · [Results chart](docs/goal/E4_67C1/relations.png) · [Independent review](docs/goal/E4_67C1/review.md)

The primary additive comparison was inconclusive. Interaction kernels reduced representation error, including with camera inputs. Direct history readout retained better early spatial accuracy, and the command alone gave lower overall risk error.

[**E4.67-C0-R · Reading HY features**](docs/goal/E4_67CR/report.md) · [Inventory](docs/goal/E4_67CR/inventory.png) · [Internal review](docs/goal/E4_67CR/review.md)

Adding the last B33 slot reduced early inverse-depth MSE by 9.83% across 14 development groups. With the same feature combination, the risk probe reversed all four matched history pairs. Reliance on historical safety evidence remains unverified.

[**E4.67-C · Cross-view surface correspondence**](docs/goal/E4_67C/report.md) · [Internal review](docs/goal/E4_67C/review.md)

Camera rotation solved all 15,667 sampled development pairings. None of the 1,840,647 eligible combinations defeated both geometric baselines. The prespecified gate stopped the study before testing cross-layer features.

[**E4.67-B · Local history swaps and action risk**](docs/goal/E4_67B/report.md) · [Internal review and correction](docs/goal/E4_67B/review.md)

[**E4.67-A · How earlier HY inputs affect the final slot**](docs/goal/E4_67A/report.md) · [Internal review](docs/goal/E4_67A/review.md)

[**E4.66-C · Full V11 histories and HY internal states**](docs/goal/E4_66C/report.md) · [Internal review](docs/goal/E4_66C/review.md)

[**E4.66-B · Physical correction and stale evidence**](docs/goal/E4_66B/report.md) · [Internal review](docs/goal/E4_66B/review.md)

[**E4.66-A · SafeMoveBench V11 development audit**](docs/goal/E4_66A/report.md) · [Internal review](docs/goal/E4_66A/review.md)

[**E4.65 · Risk order, sparse sensing and shared failures**](docs/goal/E4_65/report.md) · [Internal review](docs/goal/E4_65/review.md)

[**E4.64 · Can the head classify both actions from one history?**](docs/goal/E4_64/report.md) · [Internal review](docs/goal/E4_64/review.md)

[**E4.63-R · How does reversing a turn change risk scores?**](docs/goal/E4_63R/report.md) · [Physical traces](docs/goal/E4_63R/physical.md) · [Internal review](docs/goal/E4_63R/review.md)

[**E4.63 · Where do false alarms begin?**](docs/goal/E4_63/report.md) · [Conflict timeline](docs/goal/E4_63/physical.md) · [Internal review](docs/goal/E4_63/review.md)

The current segment alone crossed the threshold in 2,638 of 2,640 false alarms. Alerts differed across paired directions. At the final conflict, all 252 missed obstacles still had RGB pixels but no depth samples. Counts refer to candidate actions.

[**E4.62 · Do warnings and their historical evidence transfer together?**](docs/goal/E4_62/report.md) · [Internal review](docs/goal/E4_62/review.md) · [Spatial memory versions](docs/SPATIAL_MEMORY_VERSIONS.md)

On synthetic C1, the frozen HY readout flagged all 252 unsafe passes. AV recovered 215 historical witnesses, while trajectory projection over the same conflict set recovered 252. Old witnesses can wrongly block motion after removal. V3 remains frozen.

[**E4.61-C · Risk attribution and loss of thin-obstacle evidence**](docs/goal/E4_61C/report.md) · [Internal review](docs/goal/E4_61C/review.md)

Risk followed B33 context on the original panel. In a separate geometry study, the last penetration points disappeared during depth conflict checks in all 252 false passes. Joint safety gains remain untested.

[**E4.61 · Risk prediction and historical evidence retrieval**](docs/goal/E4_61/report.md) · [Internal review](docs/goal/E4_61/final_review.md)

The main risk ranking controls all reached ceiling. With the preferred depth slot unavailable, the paired locator found 448 of 480 first penetrations. Adding the patch index raised this to 478, matching a column index at the same index byte budget. V3 remains unchanged.

[**E4.61 B1 · Historical evidence under a fixed index budget**](docs/goal/E4_61/explicit.md)

[**E4.60 · Can the two readers recover each other’s missing evidence?**](docs/goal/E4_60/report.md) · [Independent review](docs/goal/E4_60/review.md)

With the preferred depth slot unavailable for verification, alternate geometry located 276 of 480 first penetrations, the implicit reader located 437, and the combination located 446. An additional four-point-per-column index located 480. Net safety gains remain unverified.

[**E4.59 · Can a silent risk head still locate an obstacle?**](docs/goal/E4_59/report.md) · [Independent reviews](docs/goal/E4_59/review.md)

At first penetration the selected patch contained a physical witness in 451 of 480 cases, including 115 without an alarm. V3 rejected all unsafe prefixes and left all safe prefixes unresolved. This panel cannot establish a net safety gain.

[**E4.58 · Does a different path change which DiT evidence the risk head reads?**](docs/goal/E4_58/report.md) · [Independent review](docs/goal/E4_58/review.md)

The path-guided pairing head beat the retrained opposite-path control on all 24 development layouts. Swapping only the paired input in the fitted joint head reduced correct near-post rankings from 93/96 to 44/96. Equal weighting added 18 misses and 7 false alarms relative to the final-block readout alone. We retained the existing baseline.

[**E4.57 · Which historical location matters when the candidate path changes?**](docs/goal/E4_57/report.md)

[**E4.56 · Why does the readout warn too early about a distant obstacle?**](docs/goal/E4_56/report.md) · [Temporal slots and early alarms](docs/goal/E4_56/relations.svg) · [Offline viewer](docs/goal/E4_56/explorer.html) · [Independent review](docs/goal/E4_56/review.md)

We traced the frozen readout on the same histories as E4.55. In 92 of 96 variable-speed comparisons, the contribution from messages between temporal slots was larger for the later segment. The readout still warned too early in 27 of those 92 cases. Most of the difference came from where the external motion query sampled the history. Whether the backbone actively retrieves evidence for an action and whether this improves safety remain open.

[**E4.55 · Can the model tell whether this step reaches an obstacle?**](docs/goal/E4_55/report.md) · [Two paths from the same history](docs/goal/E4_55/case.svg) · [Offline viewer](docs/goal/E4_55/explorer.html) · [Independent review](docs/goal/E4_55/review.md)

Across 24 new layouts with variable camera speed, adding temporal information to frozen B33 scores raised paired warnings from 19/48 to 46/48. All 29 false alarms at 0.6 m occurred on paths that became dangerous only when extended to 0.8 m. The readout also missed 9/48 hazardous long actions on the existing UE maps. We retain B33 as the reference.

[**E4.54 · Can frame alignment reduce missed warnings?**](docs/goal/E4_54/report.md) · [Paired risks](docs/goal/E4_54/phase.svg) · [Offline viewer](docs/goal/E4_54/explorer.html) · [Independent review](docs/goal/E4_54/review.md)

Across 24 new synthetic layouts, the number of paths that triggered warnings before and after an off-path post moved rose from 12/48 to 40/48. Correct long-action decisions on the four existing UE maps fell from 96/96 to 76/96. The original B33 readout remains the reference. Framewise RGB and aligned VAE features showed similar synthetic performance.

[**E4.53 · Can one DiT history locate the risky part of a path?**](docs/goal/E4_53/report.md) · [Paired risks](docs/goal/E4_53/off_axis.svg) · [Offline viewer](docs/goal/E4_53/explorer.html) · [Independent review](docs/goal/E4_53/review.md)

With history fixed, the B33 readout ranked the two paths correctly in 142/144 near and 48/48 far comparisons. Moving an off-path post turned 33/48 paired alerts into missed collisions at 0.6 m. In a separate four-map UE test it classified 96/96 long side-panel moves correctly. Strict locality, a unique DiT advantage, and gains over V3 remain unproven.

[**E4.52 · Which history changes action risk?**](docs/goal/E4_52/report.md) · [Paired contrasts](docs/goal/E4_52/risk.svg) · [Independent checks](docs/goal/E4_52/review.md)

In two selected failure cases, history changed the features and scores. Both heads still rated a long move through the obstacle safer than a short move that stopped before it. The Collision path ranked a safe alternative first in both rooms, then restored the unsafe command both times. This offline diagnostic tested neither executed motion nor the incremental benefit of V3.

[**Direction decision (Chinese)**](DIRECTION_DECISION.md) · [Independent methodological review](FINAL_REVIEW.md) · [E4.50 results and failure cases](docs/goal/E4_50/report.md) · [Paired scores for all 96 requests](docs/goal/E4_50/cases.csv)

**No mechanism selected.** On 12 development layouts, blocking generated history from updating the observed prefix changed the hidden states but repaired 0 of 48 missed wall templates on the next excursion. The directional write distinguished the two histories more than the joint write and less than the independent write. The test used commanded poses. Actual camera motion and collision outcomes remain unresolved.

[Research log](GOAL_STATUS.md) · [Paired generation tests](docs/goal/E4_29/report.md) · [Full-prefix video controls](docs/goal/E4_30/report.md)

We verified 48 history writes and 192 first-step queries. The first-step selector showed no reliable gain under leave-one-layout-out evaluation on this development panel. Geometry checks the body path. The DiT generates video. Their joint benefit remains an open question.

[E4 v1 archive, including failures](E4%20v1/README.md) · [V3 implementation and evidence](docs/V3_STATUS.md)

## Method

![The local memory region follows the known motion intent. Surface selection accounts for the body. Free cells share camera parameters.](docs/figures/lecs/mechanism.png)

**Figure 1.** A fixed-volume region follows the known motion intent. A directed distance bounds how much replacing a surface point can inflate estimated clearance in a single pruning step. Observed free cells share camera parameters by source frame. Unused bytes return to the surface pool. Candidate queries read one snapshot. Only executed motion is committed. [Specification and assumptions, in Chinese][spec]

## What does memory compression lose?

![Ten methods in the pitched-camera diagnostic, with clearance error, unsafe passes and free-space storage.](docs/figures/lecs/comparison.png)

**Figure 2.** In [E2.15-D02][d02], each strategy evaluates the same 12 layout seeds with a 19,520-byte persistent state limit. Each seed contributes 32 queries. We average the maximum positive clearance error per seed against a reference without slot pruning. Independent analytic geometry supplies physical labels. The fixed-sphere control has its own reference.

V3 (directed distance + pose sharing) matched its reference on **384 of 384 decisions**. Both passed **8 of 72 penetrating paths** across four rail endpoints. Of 312 safe paths, 14 were deferred and none rejected. Of 48 contacts, 46 were allowed and 24 correctly classified as contact. The candidates were never executed, so these counts do not measure closed-loop collisions.

Directed distance improved on XY coverage, but the paired 95% interval against a simple column-first control included zero (−2.850 to +1.425 mm). Generic zlib compression used about 333 fewer bytes per state than pose sharing. [Protocol][design] · [Earlier diagnostic][d01] · [Full comparison][d02]

## Inspect the evidence

- Download the [offline HTML viewer][viewer] and open it locally. Compare D02 seeds 215112 and 215102 using the overhead rail and the straight edge probe. The first illustrates a compression error. In the second, the reference also misses the obstacle.
- The default branch includes the [V1 baseline](src/wms/spatial.py), [V3 research code](src/wms/directed.py) and public records through E2.15. The [integration review](docs/INTEGRATION_REVIEW.md) lists the source commits. Run the checks below from the repository root or use the [pinned E2.15 snapshot][snapshot].

```bash
sha256sum --check --quiet docs/results.sha256
for d in outputs/E2_15_*/run_*; do
  (cd "$d" && sha256sum --check --quiet records.sha256) || exit 1
done
```

[Research overview](docs/RESEARCH_OVERVIEW.md) · [Evidence index](docs/EVIDENCE.md) · [Reproduction guide](docs/REPRODUCE.md) · [Figure source](docs/figures/lecs/build.py) · [Research guidelines](AGENTS.md)

[snapshot]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/tree/9191bb76e8de23edfe53d642f826eecff0d99cec
[viewer]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/e215/LECS-V3.html
[spec]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/docs/E2_15_V3.md
[code]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/src/wms/directed.py
[d01]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_cover/run_20261216_174937_748217/report.md
[d02]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/report.md
[data]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/outputs/E2_15_directed/run_20261216_175600_247659/results.csv
[design]: https://github.com/kudoumoon/Latent-Explicit-Collaborative-Safety/blob/9191bb76e8de23edfe53d642f826eecff0d99cec/experiments/E2_15_directed/design.md
