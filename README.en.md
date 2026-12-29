<div align="center">

# LECS · Latent-Explicit Collaborative Safety

**Can an interactive world model remember an obstacle out of view and let the user through once it moves?**

[中文](README.md) · [Getting started](docs/START_HERE.md) · [Evidence for the paper](docs/PAPER.md) · [Experiments](docs/HISTORY.md) · [Branches](docs/BRANCHES.md)

<img src="docs/figures/overview/contact.gif" width="100%" alt="The same movement stops at contact on the left and proceeds after the wall slides away on the right."/>

<sub>Scripted illustration of the intended behavior. End-to-end generation and execution remain unverified. <a href="docs/figures/overview/contact.png">Still</a> · <a href="docs/figures/overview/render.py">Animation source</a></sub>

</div>

## One frame, three histories

A kitchen drawer extends 23.5 cm from its cabinet. The user asks to move forward about 1.02 m. Three histories end with identical RGB and depth. A retracting drawer leaves about 32 cm of clearance. A stationary drawer leaves about 17 cm. A drawer that keeps extending intersects the body after **0.93 seconds**.

These are simulator outcomes from [SafeMoveBench F3, scene 07](docs/goal/E4_68E_data/README.md). Our E4.68-G primary reader missed all four dangerous candidates among the 102 proposals in this scene. Which changes in the past should affect the risk of this particular movement?

## Two paths to a physical decision

<img src="docs/figures/overview/system.svg" width="100%" alt="A candidate queries explicit geometry and DiT history. Both inform a coordinator that allocates physical checks and decides whether to allow, block or defer."/>

| Component | Responsibility | Status |
|---|---|---|
| Explicit memory | Track surfaces and free space in world coordinates. Check the swept body and allow legal contact. | [Frozen V3](docs/V3_STATUS.md) · [V4 research](docs/goal/E4_68E/README.md) |
| Latent reader | Predict action risk and independently nominate regions in past observations for review, even without an alert. | [C17 interface](docs/goal/E4_67C17/delivery.md) · [Second generation](experiments/E4_68G_relations/model.py) |
| Coordinator | Allocate checks and use verified observations to allow, block or defer. An empty patch cannot authorize a whole path. | [Controlled replay](docs/goal/E4_68C/README.md) · [Depth feedback](docs/goal/E4_68G/feedback.md) |

<details>
<summary>Inside the second-generation reader</summary>

![Movement mixes low-rank projections of frozen HY before the first nonlinearity. Address weights link local evidence to action risk.](docs/figures/overview/reader.svg)

The early reader combines blocks 9, 21 and 33 of frozen HY. Movement selects a mixture of three 12-channel projection bases before the first nonlinearity. The risk score reads the weighted mean and variance of local votes. A linear bottleneck remains. [Protocol](docs/goal/E4_68G/protocol.md) · [Model and loss](experiments/E4_68G_relations/model.py) · [Review](docs/goal/E4_68G/audit.md)
</details>

## What the evidence supports

| Setting | Observation | Limitation |
|---|---|---|
| [V3 · D02](outputs/E2_15_directed/run_20261216_175600_247659/report.md) | With a 19,520-byte snapshot, V3 matched all 384 reference decisions. | Both allowed 8 of 72 penetrations. |
| [C5 · E4.68-C](docs/goal/E4_68C/README.md) | Each of three fits corrected 28/28 false permissions. Total rechecks fell from 257 to 112 patches. | Post-hoc comparison on the same replay. All 568 free moves and 44 contacts remained permitted. |
| [Dynamic replay · E4.68-E](docs/goal/E4_68E/README.md) | Propagating prior free-space evidence and checking 32 columns matched all 567 decisions using 416 columns. | 348 branches remained unresolved. |
| [F3 · E4.68-G](docs/goal/E4_68G/README.md) | Top-four retrieval on labeled moving-part proxies reached 41/78 with HY and 30/78 with the depth control. | Shifting HY changed 1,307/1,326 first choices but only five alerts. |

The rows use different environments, costs and denominators. Better retrieval has yet to establish safer closed-loop movement. The archive covers the **first E4.68-G review**. Further interventions, independent generalization and execution trials remain open.

## Inspect the public evidence

From the repository root, use Python 3.10 or newer. Both commands run offline with the standard library.

```bash
python3 scripts/evidence_demo.py
python3 scripts/check_public.py
```

The demo reads simulator labels and out-of-fold scores. The second command checks archived files, run receipts and documentation links. Independent training requires authorized data and weights. [Capture](docs/goal/E4_68F/reproduce.md) · [Training](docs/goal/E4_68G/reproduce.md) · [Code guide](docs/START_HERE.md) · [Main experiment design](docs/PAPER.md) · [Earlier baselines](docs/EVIDENCE.md)
