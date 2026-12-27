# C10-J　同一条轨迹对清单来源有多敏感

这是对 [已封存的 49 个跨动作矩阵](J/runs.csv) 的事后逐例核对。令 T[i, a, b] 是第 i 段历史用来源动作 b 的清单，按目标动作 a 的几何复核后，实际命中的旧点数。只问 T 是否大于零。若某个 b 能命中，另一个 b 无法命中，则目标动作对提名来源敏感。无须对清单排序，不能把数值不变解释为地址严格相同。

|输入|一点敏感候选|四点敏感候选|
|---|---:|---:|
|H|6、0|11、8|
|Z|131、155|154、179|
|RGB|11、30|8、63|
|频率先验|301|300|
|贪心先验|302|307|

分母为 2,970。全图缺证者不可能敏感，也可相对于 342 个有证动作理解。每格两个数字按种子 1051、2027 排列。H 一点第二种子 33 个锚动作均命中 300 次。上表进一步说明该种子同一目标的命中集合逐项相同。RGB 也能有较低敏感度，且恒不命中的方法敏感度为零。应结合 [F](F/summary.json) 的覆盖与 [J](J/summary.json) 的复用结果一起解释。

服务器复核可在持有 J 私有输出的授权环境运行下式。列出全部读法，避免筛选只支持某个解释的条件。

```python
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

p = Path(sys.argv[1])
meta = json.loads((p / "done.json").read_bytes())
assert hashlib.sha256((p / "cases.npz").read_bytes()).hexdigest() == meta["cases"]
with np.load(p / "cases.npz", allow_pickle=False) as f:
    for key in sorted(k for k in f if k.startswith("cross_")):
        x = f[key] > 0
        assert x.shape == (90, 33, 33)
        print(key, int(np.sum(x.any(2) != x.all(2))))
```
