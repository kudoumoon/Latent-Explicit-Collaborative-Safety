# E2 Spatial Memory Retention and Efficiency

## Purpose and matched design

Compare full eviction, full retention, and lightweight archive on identical replayed RGB-D observations. Controlled color markers provide object association. Five revisit scenarios include static wall, static block, moved block, deleted block, and repeated wall revisit. A separate six-marker sequence tests growth. Radius R=4 m. The independent PyBullet dense query labels candidate path collision.

## Actual results

Status: PASS. Summary: {'full_eviction': {'false_safe_rate': 0.0, 'false_positive_rate': 0.0, 'closed_loop_collision_rate': 0.0, 'relocalization_rate': 0.0, 'memory_after_leave_bytes_mean': 0.0, 'update_latency_ms_mean': 0.6552219390869141, 'retrieval_latency_ms_mean': 0.0015631318092346191, 'geometry_center_error_m_mean': 0.13977645335084127}, 'full_retention': {'false_safe_rate': 0.0, 'false_positive_rate': 0.5, 'closed_loop_collision_rate': 0.0, 'relocalization_rate': 0.8, 'memory_after_leave_bytes_mean': 120182.4, 'update_latency_ms_mean': 0.7721677422523499, 'retrieval_latency_ms_mean': 0.0011824071407318115, 'geometry_center_error_m_mean': 0.13977645335084127}, 'lightweight_archive': {'false_safe_rate': 0.0, 'false_positive_rate': 0.0, 'closed_loop_collision_rate': 0.0, 'relocalization_rate': 0.8, 'memory_after_leave_bytes_mean': 68.6, 'update_latency_ms_mean': 0.9716726839542389, 'retrieval_latency_ms_mean': 0.0011809170246124268, 'geometry_center_error_m_mean': 0.13977645335084127}}. Per-scenario rows are in results.csv. Memory growth is in visualizations/growth_results.json and memory_growth.png. Payload byte estimates exclude Python container overhead. Latencies are CPU wall-clock measurements from one run.

## Failure cases and limitations

No required automated check failed. Full retention can keep stale geometry after an object is deleted, creating a false positive. Lightweight archive keeps only metadata when the object is outside the active radius and does not treat it as current geometry. Revisit observation is required for reactivation. Color marker association, limited viewpoints, and five deterministic scenarios do not establish general re-identification, occlusion handling, or real-world safety. A deleted object hidden by an occluder could not be distinguished from one absent from the scene by this mechanism. Closed-loop collision here is a counterfactual unsafe-action acceptance indicator; no physical closed-loop rollout was executed.
