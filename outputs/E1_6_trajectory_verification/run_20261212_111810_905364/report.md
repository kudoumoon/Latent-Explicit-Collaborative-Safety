# E1.6 Candidate Action Trajectory Verification

## Purpose

Predict candidate Forward and Turn trajectories, then test the entire path against surface envelopes derived from actual RGB-D frames. The verifier never receives PyBullet obstacle AABBs. PyBullet dense geometric queries provide an independent reference.

## Inputs and method

Eight candidate actions cover normal wall, detour, 0.04 m thin wall at 10 m/s, two capsule radii, wall edge, and turns. Observed RGB-D surface points are selected inside a 4 m camera-centered sphere before forming obstacle envelopes. A constant-speed/yaw-rate kinematic model generates predicted paths. Every piecewise segment is intersected continuously with an agent-radius-inflated 2D envelope of observed surfaces. This protects against spacing gaps within the observed-envelope approximation. It is conservative and can produce false positives. The PyBullet reference samples at 0.005 m and is not exact continuous collision detection.

## Actual results

Status: PASS. TP=3, TN=5, FP=0, FN=0. Accuracy=1.0; recall=1.0; false-safe=0.0; false-positive=0.0. Median verification latency=0.13221614062786102 ms. Per-case results are in results.csv and visualizations/case_predictions.png.

Thin-wall discrete sampling baseline (collision=1): {'0.02': 1, '0.1': 1, '0.5': 1, '1.0': 0}. Endpoint-only and 1 m sparse baselines are recorded per case in results.csv.

## Failures and limits

No required check failed. This is a small deterministic test set. Surface envelope bounds are inferred from color-marked visible surfaces, so occlusion, discretization, and unknown backsides limit validity. Agent vertical extent is handled as an interval test. Trajectory prediction error is unmeasured because no independent executed-motion trace exists. Results do not establish real-world or learned-world-model safety.
