# C13-D · 单个时刻的独立刚体表面距离

[来源审查](provenance.md)指出，供应方的动作级标签无法直接定位相交时段。本工具在独立评分端计算某时刻直立胶囊轴段或指定点到刚体三角面的最短距离。未调用供应方的距离程序。合成测试只能验证此步骤，无法核准运动参数、资产版本、像素身份或动作标签。没有执行候选动作。

## 输入与范围

[Python 接口](../../../experiments/E4_67C13_applicability/surface.py)与 [C++ 内核](../../../experiments/E4_67C13_applicability/surface.cpp)使用同一刚体局部坐标系，单位米，z 轴向上。调用者负责用同一时刻的物体姿态转换查询。轴段接口假设变换保持竖直方向和高度基准。对有俯仰、翻滚或垂直位移的物体，须先核实这一假设。

```python
from experiments.E4_67C13_applicability import surface

binary = surface.build(run_dir)
axis_m = surface.distance(tri, q)
point_m = surface.point_distance(tri, xyz)
```

- `tri` 为 M × 3 × 3，每行列出一个三角形的三顶点。两侧等价。重复顶点和共线面按其点、边处理。M 必须大于零。
- `q` 为 N × 2，每行给出水平坐标，轴段高度闭区间为 [0.7, 1.3]。返回 N 个 FP64 无符号欧氏距离，未扣半径。需要胶囊间隙时由评分者另扣半径。`xyz` 为 N × 3，返回 N 个点到表面的距离。
- 计算使用完整的三角面。封闭网格内部的点也可能与表面相距较远。仅凭距离不能判断内外、首次穿透时刻或遮挡。离散时点均有间距不能证明连续时间内无相交。行人的水平圆盘代理另算。
- Linux 下 `build` 在已有运行目录中新建独立子目录，用 `g++ -std=c++17 -O3 -ffp-contract=off -fPIC -shared` 编译并加载，返回二进制路径以便留存校验值。未显式调用时，首次非空查询在私有临时目录完成编译。每批只建一次树。同一网格可合并各动作和时点的查询。输入不合规、编译错误、浮点范围异常或计算失败时整批报错。

## 几何依据

对每个三角形，先求轴段上到所在平面最近的点。异侧两端之间可直接求交，同侧选距离较小的端点。若垂足在面内，就达到平面距离下界。否则最近点在边界上。平行时若有一段投影进入面内而所选端点投影在外，投影也必先经过边界。退化面直接检查三边。

沿一条边令点为 `a + t(b − a)`，t 取 [0, 1]。它到轴段的距离平方等于水平距离平方加高度到 [0.7, 1.3] 的距离平方。这是连续可微的分段二次函数。分别用下端点、上端点和水平投影求极小参数，裁入 [0, 1]，每次都以真实的点到轴段距离计值。水平投影为一点时，上下端点已覆盖平坦最小区。点查询等同于零长轴段。按三角形质心中位数二分建树，轴对齐包围盒给出距离下界，优先检查较近子树。只有下界已无法改进当前最小值时才可剪枝。解析求解仍有 FP64 舍入误差，未进行区间算术认证。

## 合成复核

[8 项单元测试](../../../tests/test_c13_surface.py)全部通过。面内相交、平行轴段、斜边、端帽、退化面、封闭网格内外、临近 0.199 米与非法输入均有检查。独立对照把三顶点分别减去查询端点，在所得差向量的凸包上求原点距离。枚举至多四个顶点的子集，以最小二乘求仿射投影并检查凸系数。24 个随机面各测 5 条轴段、5 个点，240 次与内核一致，绝对与相对容差均为 1e−12。另用 137 个面逐面穷举，与树查询的 64 条轴段和 64 个点逐值相同。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src python -B -m unittest discover -s tests -p test_c13_surface.py -v
```

本地单线程合成计时于 2026-12-27 15:47:11 至 15:47:12 UTC 进行，研究分支基点 `116a2746`，新增内核未提交。Intel Core i7-14650HX，g++ 11.4.0，Python 3.10.12，NumPy 1.26.4。编译加载 0.458 秒。同一份一万面网格分 90 批，每批重建索引并查 4,114 次，共 370,260 次。轴段 0.803 秒，点 0.518 秒。各计一次，无预热。面形状和包围盒重叠程度会影响耗时，不能外推实际数据吞吐。复核时用相同线程设置。

```python
import tempfile
import time
import numpy as np
from experiments.E4_67C13_applicability import surface

rng = np.random.default_rng(6713)
with tempfile.TemporaryDirectory() as directory:
    start = time.perf_counter()
    surface.build(directory)
    print("build", time.perf_counter() - start)
    faces = rng.uniform([-1, -1, 0], [1, 1, 2], (10000, 1, 3))
    faces = faces + rng.normal(0., .03, (10000, 3, 3))
    queries = rng.uniform([-2, -2, 0], [2, 2, 2], (90, 34 * 121, 3))
    for dims, fn in ((2, surface.distance), (3, surface.point_distance)):
        start = time.perf_counter()
        d = np.stack([fn(faces, q[:, :dims]) for q in queries])
        print(fn.__name__, time.perf_counter() - start, d.shape, d.min(), d.mean(), d.max())
```

|输出|最小值（米）|均值（米）|最大值（米）|
|---|---:|---:|---:|
|轴段|0|0.41769900810522786|1.4016625930408313|
|点|0.0000019537645959184245|0.4435179147398896|1.4390789497384289|
