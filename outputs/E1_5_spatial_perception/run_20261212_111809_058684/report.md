# E1.5 Camera-centered Spatial Perception

## Purpose and hypothesis

Test RGB-D backprojection, world alignment, view visibility, and Euclidean camera-centered selection. Depth is axial while sphere radius uses Euclidean camera distance.

## Inputs and method

Three actual PyBullet camera observations, including a rotated view looking away from the wall. 320×240 RGB-D, 4-pixel sampling stride, radii 2, 4, and 8 m. Backprojection uses only depth, camera intrinsics, pose, and rendered RGB colors. Simulator geometry is accessed only by the independent evaluation ray queries and wall-plane check. Color markers are a controlled association aid, not general object recognition.

## Results

Status: PASS. Checks: 20/20. Maximum median distance to independent PyBullet ray hits: 0.003484182542167686 m. Minimum observed-pixel hit rate against independent rays: 0.9851116625310173. Wall surface x medians in two front views: [3.8499989862818094, 3.84733156834408]. Detailed counts, latencies and memory updates are in results.csv, metrics.json and visualizations/memory_events.json; the plot is in visualizations/selection.png.

## Failure cases and limitations

No required check failed. A camera-axis threshold can retain points outside an Euclidean sphere. Only visible surfaces enter the point cloud; hidden backsides are not reconstructed. Geometry completeness here is limited to sampled visible rays, and this scene does not establish accuracy in real RGB-D data. Latencies are CPU wall-clock measurements for this run, not benchmarks across hardware.
