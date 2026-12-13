# E1.6 Baseline Field Audit

## Source and preservation

Original run: `outputs/E1_6_trajectory_verification/run_20261212_111839_874205`. This audit wrote only to `outputs/E1_6_trajectory_verification/audit_20261213_083716_960384`.
Original results.csv SHA-256: `66aca23d637498a97c662c7a014836175d1eda9e4e642f4ae082323f7b9b9013`.
Original metrics.json SHA-256: `b57f930582020156ca22aa32898a18c26f3c4114647b3dd3e8986d912a60653b`.

## Field definitions

- `bullet_reference_collision = 1` means PyBullet minimum signed clearance is strictly below -0.001 m. `0` includes FREE and CONTACT. This is a dense 0.005 m query reference, not exact continuous collision detection.
- `endpoint_only_collision = 1` means the final predicted center position overlaps an agent-radius-expanded observed surface envelope. The implementation passes the endpoint twice, so both samples are identical. `0` means this single position did not overlap; it says nothing about the preceding path.
- `sparse_1m_collision = 1` means at least one discrete center position on the straight chord from first to last predicted pose overlaps an expanded observed envelope. `0` means none of those positions overlapped. The chord discards curvature for turn actions.
- `segment_wise_collision = 1` means at least one complete segment of the predicted polyline intersects an expanded observed envelope. `0` means no such segment-envelope intersection was found. The envelope is observation-derived and approximate.

## Recomputed comparison against PyBullet reference

| Method | TP | TN | FP | FN |
|---|---:|---:|---:|---:|
| Endpoint only | 0 | 5 | 0 | 3 |
| 1 m sparse | 1 | 5 | 0 | 2 |
| Segment-wise | 3 | 5 | 0 | 0 |

All recomputed binary fields match the saved CSV values. The per-case comparison is in `comparison.csv` and `comparison.png`.

## Collision-case sample traces

- `wall_forward` predicted centers are x=1.0, 1.2, ..., 5.0 m at y=0. Endpoint-only checks x=5.0. The 1 m baseline checks x=1, 2, 3, 4, 5. Segment-wise checks all 20 adjacent 0.2 m edges. Results are 0, 1, 1 against PyBullet 1.
- `thin_fast` predicted centers are x=8.5, 9.0, 9.5 m at y=-3. Endpoint-only checks x=9.5. The 1 m baseline checks x=8.5 and 9.5. Segment-wise checks [8.5,9.0] and [9.0,9.5]. Results are 0, 0, 1 against PyBullet 1.
- `thin_small_agent` uses the same center positions as `thin_fast` with radius 0.1 m. Results are again 0, 0, 1 against PyBullet 1. Exact coordinates and edges are in `sample_positions.json`.

## Wall-edge graze and corrected interpretation

`wall_edge_graze` has PyBullet minimum clearance -2.220446049250313e-16 m, numerically zero. The experiment defines penetration only for clearance < -0.001 m, so the binary reference is 0. Physically this is CONTACT, not free clearance. All three observation-derived methods also return 0, but those binary values do not establish that they recognized contact. The observed wall envelope reaches y=1.58816 m; after 0.25 m inflation it reaches y=1.83816 m, below the test center y=1.85 m. This illustrates an observation-envelope edge error of about 0.01184 m.

The original aggregate TP=3, TN=5, FP=0, FN=0 applies only to segment-wise verification. Endpoint-only misses all three reference penetrations. The 1 m sparse method detects the normal wall and misses both thin-wall penetrations. The eight fixed cases are too few for a general safety claim. No original result was altered.
