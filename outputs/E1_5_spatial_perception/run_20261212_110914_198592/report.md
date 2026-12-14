# E1.5 Camera-centered Spatial Perception

## Purpose and hypothesis

Test RGB-D backprojection, world alignment, view visibility, and Euclidean camera-centered selection. Depth is axial while sphere radius uses Euclidean camera distance.

## Inputs and method

Three actual PyBullet camera observations, including a rotated view looking away from the wall. 320×240 RGB-D, 4-pixel sampling stride, radii 2, 4, and 8 m. Backprojection uses only depth, camera intrinsics, pose, and rendered RGB colors. Simulator geometry is accessed only by the independent evaluation ray queries and wall-plane check. Color markers are a controlled association aid, not general object recognition.

## Results

Status: FAIL. Checks: 0/0. Maximum median distance to independent PyBullet ray hits: unavailable m. Wall surface x medians in two front views: unavailable. Detailed counts and latencies are in results.csv; the plot is in visualizations/selection.png.

## Failure cases and limitations

Traceback (most recent call last):
  File "/root/autodl-tmp/yuetao/world_model_safety/experiments/E1_5_spatial_perception/run.py", line 111, in main
    rows, metrics = experiment(path, config)
  File "/root/autodl-tmp/yuetao/world_model_safety/experiments/E1_5_spatial_perception/run.py", line 52, in experiment
    raise RuntimeError("No independent ray oracle hits")
RuntimeError: No independent ray oracle hits
 A camera-axis threshold can retain points outside an Euclidean sphere. Only visible surfaces enter the point cloud; hidden backsides are not reconstructed. Geometry completeness here is limited to sampled visible rays, and this scene does not establish accuracy in real RGB-D data. Latencies are CPU wall-clock measurements for this run, not benchmarks across hardware.
