<div align="center">

# LECS · Latent-Explicit Collaborative Safety

**Spatial memory for action safety in interactive video world models**

[中文](README.md)　·　[Research snapshot][snapshot]　·　[Implementation][code]　·　[Case viewer][viewer]　·　[Per-query data][data]

<img src="docs/figures/lecs/concept.png" width="100%" alt="A camera faces away from a previously seen orange partition. A proposed path crosses the partition."/>

<sub>Concept illustration. The orange partition is outside the current field of view.</sub>

</div>

## What should an agent remember after turning away?

A wall and an opening can produce the same current view but require opposite decisions about a backward step. LECS asks which observations a finite memory should retain to assess a proposed motion **before execution**. Ordinary contact is allowed. Missing evidence can defer a decision.

[E4.25 · Which candidate should be checked first?](outputs/E4_25_pairs/run_20261217_141102_965803/report.md)　Both paths were free in all 307 remaining forward pairs. This panel cannot distinguish a better ranker.

[E4.24 · What can the body’s past motion establish?](outputs/E4_24_body/run_20261217_140339_214628/report.md)　Under an independent clearance assumption, 49 recorded positions account for 28 of the 30 extra passes obtained with the full path.

[E4.23 · Can a second look resolve uncertainty?](outputs/E4_23_view/run_20261217_134450_360826/report.md)　Of 2,616 unresolved free paths, three passed the eight-view visibility screen. None passed after simulated remeasurement.

[E4.21 · Can an unseen pedestrian change the route?](outputs/E4_21_lyon/run_20261217_132344_644110/report.md)　Median joint tolerance was 1.81 cm across 52 pairs from nine sites. No DiT inference on these tracks.

[E4.20 · Can we act without predicting a sudden stop?](outputs/E4_20_decision/run_20261217_130959_980371/report.md)　Motion extrapolation avoided 48 penetrations and left 48 empty-scene requests unresolved.

[E4.18 · Full denoising and controlled final step](outputs/E4_18_denoise/run_20261217_122405_752599/report.md)　The matching action produced a stronger effect in 6/12 rooms at the endpoint and 4/12 with fixed input to the final step. [When is another query worthwhile?](docs/E4_ACTION_READOUT.md)

[E4.17 · Recorded trajectories in 44 scenes](outputs/E4_17_trajectory/run_20261217_121556_882776/report.md)　Only past measurements witnessed 28 of 111 penetrations. V1 passed just 7 of 2,623 free proposals.

[E4.15 · GPU revisit test](outputs/E4_15_revisit/run_20261217_114216_342296/report.md) · Only 5 of 12 rooms showed a larger projection toward the reference for the matching action. [Criteria for added value](docs/E4_VALUE.md)

[E4.16 · Same path, different arrival times](outputs/E4_16_timing/run_20261217_115238_308559/report.md) · Extrapolation caught 48 penetrations and raised 48 false alarms after unobservable stops.

[E4.14 · Material and cart extent](outputs/E4_14_material/run_20261217_113541_488289/report.md) · Coarse spectra recovered all 96 missed penetrations in the main group. All 96 remained undetected with identical surfaces.

**[E4 evidence review](docs/E4_DECISIONS.md)** · Earlier history affects intermediate DiT states. With identical action codes and endpoints, [longer excursions toward the wall](outputs/E4_11_return/run_20261217_104953_388160/report.md) reduced the final-slice contrast in all 12 layout averages, opposite to the prediction. A safety gain over inexpensive explicit memory remains unproven.

<details>
<summary>Explore E4 experiments, counterexamples and controls</summary>

[E4.13 · Association after occlusion](outputs/E4_13_association/run_20261217_105608_246411/report.md) resolved 192/192 proposals from two depth views with distinct loads. Indistinguishable loads left all 192 proposals unresolved, including 96 penetrations.

[E4.10 · Temporal intervention](outputs/E4_10_temporal/run_20261217_102556_652516/report.md) preserved a positive paired mid-block contrast in 12/12 layouts after replacing both final-position sources. Block 53 was positive in 4/12.

[Offscreen ends of moving objects](outputs/E4_12_extent/run_20261217_104253_890742/report.md) required information from separated observations. Two depth frames resolved all 384 primary proposals but falsely flagged 11 of 24 contacts.

[Stale free-space records](outputs/E4_09_recheck/run_20261217_102301_284317/report.md) affected 168 of 480 queried cells. An initial-position shortcut matched the aggregate ceiling but located neither blind outcome exactly in 48 proposals.

[Historical K/V interventions](outputs/E4_07_paths/run_20261217_095402_427847/report.md) preserved a positive mid-block directional contrast in 12/12 layouts when the ProPE rows came from the empty room. Current camera computation remained active.

[Single-frame retrieval](outputs/E4_08_retrieval/run_20261217_100521_740564/report.md) found 163 of 178 penetrations with a four-point column index, matching all archived point witnesses. Two unsafe passes and 13 unresolved penetrations remained.

[Range intervention](outputs/E4_04_range/run_20261217_092705_699226/report.md) · [Single-proposal clearance](outputs/E4_06_margin/run_20261217_095103_512760/report.md) · [Cross-host audit](outputs/E4_05_portability/run_20261217_095220_768549/report.md)

The endpoint contrast increased in all 12 layouts. The boundary test did not pass. Adding a block 27 query changed same-side error from 93.71 to 94.82 mm.

[E4.05 · Depth replay](outputs/E4_05_witness/run_20261217_093722_137480/report.md) recovered 8/8 missed penetrations at four endpoints. It still missed 22 of 48 contact labels.

[Motion interventions](outputs/E4_02_movement/run_20261217_090544_991605/report.md) reverse the mid-block contrast when the discrete direction is swapped. The final prediction is inconclusive. In a separate [spinning-ball test](outputs/E4_03_spin/run_20261217_091553_870624/report.md), a calibrated two-frame RGB-D model resolved all 96 candidate labels. DiT-specific value remains open.

[E4.02 · Off-screen history and candidate motion](outputs/E4_02_history/run_20261217_084948_071640/report.md) tests 12 paired rooms. Both the block 27 write state and a 12-byte RGB contrast identified all 36 histories. Candidate queries missed hazards. An advantage over cheap history remains unproven.

[E4.01](outputs/E4_01_dit/run_20261217_075947_674762/report.md) captures six hidden layers of the full HY-WorldPlay backbone. A single replay shows sensitivity to reordered visual history. Safety semantics remain untested. Whether historical DiT representations provide complementary evidence remains open. V1 is the engineering baseline. V3 is a research candidate.

</details>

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
