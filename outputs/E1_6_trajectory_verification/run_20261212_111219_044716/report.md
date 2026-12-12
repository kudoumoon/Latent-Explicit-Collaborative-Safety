# E1.6 Candidate Action Trajectory Verification

## Purpose

Predict candidate Forward and Turn trajectories, then test the entire path against surface envelopes derived from actual RGB-D frames. The verifier never receives PyBullet obstacle AABBs. PyBullet dense geometric queries provide an independent reference.

## Inputs and method

Eight candidate actions cover normal wall, detour, 0.04 m thin wall at 10 m/s, two capsule radii, wall edge, and turns. A constant-speed/yaw-rate kinematic model generates predicted paths. Every piecewise segment is intersected continuously with an agent-radius-inflated 2D envelope of observed surfaces. This protects against spacing gaps within the observed-envelope approximation. It is conservative and can produce false positives. The PyBullet reference samples at 0.005 m and is not exact continuous collision detection.

## Actual results

Status: FAIL. TP=NA, TN=NA, FP=NA, FN=NA. Accuracy=NA; recall=NA; false-safe=NA; false-positive=NA. Median verification latency=NA ms. Per-case results are in results.csv and visualizations/case_predictions.png.

## Failures and limits

Traceback (most recent call last):
  File "/root/autodl-tmp/yuetao/world_model_safety/experiments/E1_6_trajectory_verification/run.py", line 143, in main
    rows, metrics, checks = experiment(path, config)
  File "/root/autodl-tmp/yuetao/world_model_safety/experiments/E1_6_trajectory_verification/run.py", line 87, in experiment
    predicted = observed_collision(trajectory, radius, envelopes)
  File "/root/autodl-tmp/yuetao/world_model_safety/experiments/E1_6_trajectory_verification/run.py", line 42, in observed_collision
    if any(segment_aabb_hit(a[:2], b[:2], lo, hi) for a, b in zip(path[:-1], path[1:])):
  File "/root/autodl-tmp/yuetao/world_model_safety/experiments/E1_6_trajectory_verification/run.py", line 42, in <genexpr>
    if any(segment_aabb_hit(a[:2], b[:2], lo, hi) for a, b in zip(path[:-1], path[1:])):
  File "/root/autodl-tmp/yuetao/world_model_safety/src/wms/geometry.py", line 32, in segment_aabb_hit
    if abs(direction[axis]) < 1e-12:
IndexError: index 2 is out of bounds for axis 0 with size 2
 This is a small deterministic test set. Surface envelope bounds are inferred from color-marked visible surfaces, so occlusion, discretization, and unknown backsides limit validity. Agent vertical extent is handled as an interval test. Trajectory prediction error is unmeasured because no independent executed-motion trace exists. Results do not establish real-world or learned-world-model safety.
