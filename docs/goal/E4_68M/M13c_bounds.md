# M13c 审查补充　风险标定能否单独解释漏警

[结果与预案](M13c.md) · [训练回执](results/m68planefit1.run.json) · [评分回执](results/m68planescore1.run.json)

这是冻结结果后的代数审查，不用于选阈值。固定危险概率为 \(f\)，活动支持为 \(s\)。每个种子分别计算 \(f+(1-f)\sigma(w_0s+b_0)\)，最后取均值。斜率非负。只有第一个条件分支参与总风险，另一个分支影响来源解释。

在 HY 的 12 份标定中，若令 \(s=1\)，没有固定危险条件下的活动危险概率上限介于 .364449 与 .453753。但保留各自实际的固定分支输出后，54 个纯活动危险的总风险上限都超过 .5。用标定单独解释全部漏警不成立。

**改变上限约束，结论也会改变。** 允许任一有效中心判穿时，最大支持为该中心集合中最大的活动身份概率。若进一步限定在真实界限能证明穿透的中心，未覆盖部分没有支持。三种情形下，54 条中的报警不可达数分别为 0、1 和 4。每个种子都允许事后选择，表中数值不可作实测精度。最后一种限制有意排除了间接预警，不能将其强加给整个系统。

| 历史 / 动作 | 有直接证明的中心数 | 实际风险 | 任一中心上限 | 只用可证穿透中心的上限 |
|---|---:|---:|---:|---:|
| 1 / 0 | 2 | .317432 | .590605 | .590605 |
| 4 / 0 | 28 | .280432 | .583465 | .572457 |
| 7 / 5 | 0 | .591749 | .591803 | .297859 |
| 10 / 16 | 2 | .435410 | .450614 | .434584 |
| 10 / 17 | 40 | .503751 | .510013 | .496436 |
| 13 / 0 | 12 | .497192 | .534625 | .514160 |
| 28 / 0 | 22 | .342785 | .614065 | .614022 |
| 34 / 0 | 18 | .298343 | .558621 | .558545 |
| 35 / 10 | 13 | .497436 | .504132 | .497436 |

列出全部七条实际漏警与两条只能依靠核验集合外支持才能报警的候选。未获证明的位置可能缺测，不能直接归为分离。七条漏警中，历史 1、4、28、34 的原指令在三个种子均没有活动支持，表中四行用可证集合仍有机会越线。历史 13 的原指令已有正支持，选择更高身份支持的可证位置在代数上仍有机会。历史 10 动作 16 和历史 35 动作 10 在可证集合内的上限仍低于 .5。上述分解没有把每个中心假设可达视为真实运动。

## 复核方法

在已核验摘要和版本的服务器使用训练目录与评分目录作为两个参数，运行以下 Python。初次核对混合 FP32 原支持与 FP64 重建值时，严格逐位不等式没有通过。最大偏差 3.21×10⁻⁸。按原评分代码的 10⁻⁶ 一致性容限重算，同时逐条核对阈值判断完全一致。未改变报警阈值或预测。

```python
from pathlib import Path
import numpy as np
import sys
import torch


def sigmoid(x):
    return 1. / (1. + np.exp(-x))


def audit(folder, scored, arm):
    z = np.load(scored / 'cases.npz')
    code = z['code']
    active = code == 2
    ceilings, conditional = [], []
    for seed in range(6801, 6804):
        with np.load(folder / f'{arm}_{seed}.npz') as pred:
            p = sigmoid(pred['fixed'].astype(float))
            ident = sigmoid(pred['source'].astype(float)) * pred['valid']
            local = z['local'] == 1
            same_site = np.max(ident[:, None] * local, axis=-1)
            any_site = np.broadcast_to(ident.max(-1, keepdims=True), p.shape)
            support = np.stack((np.ones_like(p), any_site, same_site, pred['support'].max(-1)))
            table = np.full_like(support, np.nan)
            for k in range(4):
                ck = torch.load(folder / f'{arm}_{seed}_{k}.pt', weights_only=True, map_location='cpu')
                j = np.array(ck['test'])
                w = float(ck['readout']['weight'][0, 0])
                bias = float(ck['readout']['bias'][0])
                assert w >= 0 and np.isnan(table[:, j]).all()
                table[:, j] = p[j] + (1-p[j])*sigmoid(w*support[:, j] + bias)
                conditional.append(sigmoid(w+bias))
            assert np.isfinite(table).all() and (table[0] >= table[1]).all()
            assert (table[1] >= table[2]).all()
            # Saved FP32 support and FP64 reconstruction differ by rounding.
            assert (table[1] + 1.e-6 >= table[3]).all()
            print('max FP32 overshoot', (table[3]-table[1]).max())
            np.testing.assert_allclose(table[3], pred['risk'], atol=1.e-6, rtol=0)
            ceilings.append(table)
    scores = np.mean(ceilings, axis=0)
    assert np.array_equal(scores[-1] >= .5, z[f'{arm}_mean_risk'] >= .5)
    print(arm, min(conditional), max(conditional))
    print('below threshold among active-only', (scores[:, active] < .5).sum(axis=1))
    for h, a in np.argwhere(active & ((scores[-1] < .5) | (scores[2] < .5))):
        print(h, a, scores[:, h, a].round(6), 'certified', int(local[h, a].sum()))


if __name__ == '__main__':
    for arm in ('hy', 'geometry', 'shifted', 'rgb'):
        audit(Path(sys.argv[1]), Path(sys.argv[2]), arm)
```

### 独立复核后的三种不同情形

审查人独立核对 48 份训练检查点和 35,802 项标定后风险，报警判定一致。保留固定分支后的三个上限分别有 0、1、4 条纯活动危险无法报警，其中与 7 条实漏重合的分别是 0、1、2 条。

- 历史 7 动作 5 的三个首位是 446、446、498，净空界限均跨过零。没有确定证据，仍保留间接预警的研究价值。
- 历史 10 动作 17 的三个最高支持位置均为 710，真实间隙界限 +23.03 至 +33.86 mm。已有 40 处可证穿透位置，模型却靠一处已证分离的位置越线。正确报警与正确依据出现分离。
- 历史 35 动作 10 的首位分别为 706、550、862，均为可证穿透位置内的最高身份支持，仍然漏警。仅改善运动对应无法在当前支持定义下补回这一例。

三者的区别说明需要保留独立预警。身份概率只反映来源归属，仍需验证它是否适合作为动作危险证据强度的天花板。
