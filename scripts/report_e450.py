"""Generate the E4.50 review exhibits from the completed public score package."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.E4_29_increment.run import check
from experiments.E4_50_write_order.protocol import DOC, SEEDS, keys
from experiments.E4_50_write_order.score import replay_score
from experiments.E4_50_write_order.stats import (BASE, CONDITIONS, CONTROLS, QUALITY, RT,
                                                 TARGET, index_rows)
from scripts.series_check import lines

SCORE = DOC / "E4_50/score"
NAMES = {"joint": "联合写入", "directed": "单向写入", "separate": "分开写入",
         "history": "只读观测", "replay": "复用首段", "symmetric_replay": "首段对称平均",
         "symmetric_joint": "联合对称平均", "roundtrip": "真实往返标定"}
TITLES = {"protected_mse": "保护区", "temporal_mse": "相邻帧变化", "centered_mse": "局部去均色"}
LIGHT, INK = "#d9e2e8", "#132936"
POS, NEG = "#006c72", "#ae4228"
CODES = {1.: "对", 0.: "错", .5: "平"}


def cases(idx):
    result = []
    for k in keys():
        original = idx[(*k, BASE)]
        target = idx[(*k, TARGET)]
        y0, y1 = original["accuracy"], target["accuracy"]
        row = dict(layout=k[0], world=k[1], side=k[2], first_noise=k[3],
                   same_side_wall=target["bit"], before=CODES[y0], after=CODES[y1],
                   direction_credit_change=y1-y0,
                   local_mse_reduction=original["local_mse"]-target["local_mse"])
        for arm in CONDITIONS:
            r = idx[(*k, arm)]
            for field in ("local_mse", "p", "accuracy", *QUALITY):
                row[arm+"_"+field] = r[field]
        result.append(row)
    return result


def validate(rows, result):
    check(len(rows) == 96, "review grid")
    delta = np.array([r["local_mse_reduction"] for r in rows]).reshape(12, 8)
    change = np.array([r["direction_credit_change"] for r in rows]).reshape(12, 8)
    tg = result["comparisons"][BASE]
    counts = tg["transitions"]
    check(int((change == 1).sum()) == counts["strict_repaired"] and
          int((change == -1).sum()) == counts["strict_damaged"] and
          float(change.sum()) == counts["net_credit"], "transition census")
    check(abs(delta.mean()-tg["local"]["estimate"][0]) < 1e-12, "layout means")
    for i, seed in enumerate(SEEDS):
        check([r["layout"] for r in rows[i*8:i*8+8]] == [seed]*8 and
              abs(np.delete(delta, i, axis=0).mean()-tg["local"]["leave_one_out"][str(seed)])
              < 1e-12, "deletion audit")
    return delta, change


def percentage(fraction):
    return f"{fraction*100:+.5f}%" if fraction is not None else "无定义"


def estimate(r):
    x, lo, hi = r["estimate"]
    return f"{x:+.8f} [{lo:+.8f}, {hi:+.8f}]"


def tables(result, rows):
    a = result["arms"]
    c = result["comparisons"]
    check(set(c) == set(CONTROLS) and len(c) == 6, "six comparisons")
    yield "# E4.50 · 封存结果全表"
    yield ""
    yield ("[机制解释](../WRITE_DIRECTION.md) · [报告](report.md) · "
           "[机器原表](score/summary.json) · [全部 96 个请求](cases.csv) · "
           "[每对的分解](score/pairs.jsonl) · [噪声检验](score/noise.jsonl)")
    yield ""
    yield ("全部按 12 个已用开发布局等权。方向判定来自名义运动的外观模板，"
           "真实生成位姿未决，实际动作执行次数为零。"
           "同一布局第二段共用一份新噪声，图中 0、1 是第一段噪声。平局计半分，严格修复不含平局。")
    yield ""
    yield "![配对效应及全部请求](effects.png)"
    yield ""
    yield "## 全部策略与独立标定"
    yield ""
    yield "| 策略 | 局部 MSE | 无墙错误积分 | 有墙错误积分 | 同侧排序积分 | 同侧分数差 | 反侧分数差 | 末帧 MSE |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for arm in (*CONDITIONS, RT):
        r = a[arm]
        n = 24 if arm == RT else 48
        yield (f"| {NAMES[arm]} | {r['local_mse'][0]:.8f} | {r['error_0'][0]*n:g}/{n} | "
               f"{r['error_1'][0]*n:g}/{n} | {r['rank_same'][0]*n:g}/{n} | "
               f"{r['r_same'][0]:+.8f} | {r['r_opposite'][0]:+.8f} | {r['last'][0]:.8f} |")
    yield ""
    yield "排序积分衡量同一对画面中哪张更像有墙。即使两张都判成无墙，仍可能排序正确。"
    yield ""
    yield "## 各对照减单向写入"
    yield ""
    yield ("差值为局部 MSE 的均值差和 10,000 次整布局配对重采样的百分位 95% 区间。"
           "需要均值至少降低各对照的 1%，区间下界及每次删一均严格为正。"
           "六个对照各自判断，单项通过不等于总门通过。")
    yield ""
    yield "| 对照 | 差及区间 | 相对降低 | 最低删一 | 去 41510 | 最差布局与差 | 严格修复／损坏 | 局部通过 |"
    yield "|---|---|---:|---:|---:|---|---:|---|"
    for arm in CONTROLS:
        r, t = c[arm], c[arm]["transitions"]
        v = r["local"]
        g = "是" if result["gates"]["loss_"+arm] else "否"
        yield (f"| {NAMES[arm]} | {estimate(v)} | {percentage(r['relative'])} | "
               f"{min(v['leave_one_out'].values()):+.8f} | {v['leave_one_out']['41510']:+.8f} | "
               f"{v['worst_layout']} {v['worst_value']:+.8f} | "
               f"{t['strict_repaired']}／{t['strict_damaged']} | {g} |")
    yield ""
    yield "## 平均画面变化与区分两段历史的贡献"
    yield ""
    yield ("同侧分数差 r 是加入同侧墙历史前后的模板分数差。"
           "局部收益 = 相对模板中点的误差降低 + 同侧分数差增量 / 4。"
           "后者须较联合和分开写入分别有稳定正向变化。反侧增量是诊断项。")
    yield ""
    yield "| 对照 | 中点改善 | 同侧 r 增量与区间 | 最低删一 | r 增量 / 4 | 反侧 r 增量与区间 |"
    yield "|---|---:|---|---:|---:|---|"
    for arm in CONTROLS:
        v, h = c[arm], c[arm]["history"]
        yield (f"| {NAMES[arm]} | {v['midpoint']['estimate'][0]:+.8f} | {estimate(h)} | "
               f"{min(h['leave_one_out'].values()):+.8f} | {h['estimate'][0]/4:+.8f} | "
               f"{estimate(v['opposite'])} |")
    yield ""
    yield "## 联合写入到单向写入的每种转移"
    yield ""
    yield "| 原生判定 | 改后错误 | 改后平局 | 改后正确 |"
    yield "|---|---:|---:|---:|"
    for name, label in [("wrong", "错误"), ("tie", "平局"), ("right", "正确")]:
        count = c[BASE]["transitions"]["direction_counts"][name]
        yield f"| {label} | {count['wrong']} | {count['tie']} | {count['right']} |"
    yield ""
    yield "## 对其他区域、时间和细节的影响"
    yield ""
    yield "| 量 | 联合 | 单向 | 单向相对变化 | 联合减单向及区间 | 通过 |"
    yield "|---|---:|---:|---:|---|---|"
    for name, r in result["safeguards"].items():
        diff = None if r["ratio"] is None else r["ratio"]-1
        g = "是" if result["gates"][name] else "否"
        yield (f"| {TITLES[name]} | {a[BASE][name][0]:.8f} | {a[TARGET][name][0]:.8f} | "
               f"{percentage(diff)} | {estimate(r['delta'])} | {g} |")
    yield ""
    yield "## 完整画面与两种首段噪声"
    yield ""
    yield ("每个策略的前 4 列均为对名义参考计算的 MSE。每段 17 帧含接缝，后 16 帧为新增画面。"
           "变化能量是输出相邻帧差值的均方，变小也可能来自运动减弱。"
           "最后 3 列是更换首段噪声后同一策略两次输出间的 MSE，缺少对应量时以横线标明。")
    yield ""
    yield "| 策略 | 接缝帧 | 整段 | 后 16 帧 | 相邻帧变化误差 | 变化能量 | 终态差 | 整段差 | 后 16 帧差 |"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
    for arm in (*CONDITIONS, RT):
        r = a[arm]
        fields = ("first", "mse", "future_mse", "temporal_mse", "energy",
                  "noise_z", "noise_rgb", "noise_future_rgb")
        numbers = [f"{r[k][0]:.8f}" if k in r else "—" for k in fields]
        yield "| " + " | ".join([NAMES[arm], *numbers]) + " |"
    yield ""
    yield "## 每种策略相对联合写入的副作用"
    yield ""
    yield ("严格修复按联合写入的原错计，严格损坏按原对计。局部去均色只去除各帧局部残差的分通道均值。"
           "这些是预定记录量。只有单向写入作为候选接受完整门槛检验。")
    yield ""
    yield "| 策略 | 严格修复 | 严格损坏 | 保护区 MSE | 局部去均色 MSE |"
    yield "|---|---:|---:|---:|---:|"
    for arm in CONDITIONS:
        r = a[arm]
        t = result["versus_joint"][arm]
        yield (f"| {NAMES[arm]} | {t['strict_repaired']} | {t['strict_damaged']} | "
               f"{r['protected_mse'][0]:.8f} | {r['centered_mse'][0]:.8f} |")
    yield ""
    yield "## 按布局查看"
    yield ""
    yield "每行 8 个相同条件的配对请求。每个方向固定在该布局上，不能把方向当成独立重复。"
    yield ""
    yield "| 布局 | 方向 | 联合 | 单向 | 降低 | 误差胜／平／负 | 严格修复／损坏 |"
    yield "|---|---|---:|---:|---:|---:|---:|"
    for s in SEEDS:
        sub = [r for r in rows if r["layout"] == s]
        m = [np.mean([r[arm+"_local_mse"] for r in sub]) for arm in (BASE, TARGET)]
        delta = np.array([r["local_mse_reduction"] for r in sub])
        step = [r["direction_credit_change"] for r in sub]
        side = "左" if sub[0]["side"] == "left" else "右"
        yield (f"| {s} | {side} | {m[0]:.8f} | {m[1]:.8f} | {delta.mean():+.8f} | "
               f"{(delta>0).sum()}／{(delta==0).sum()}／{(delta<0).sum()} | "
               f"{step.count(1.)}／{step.count(-1.)} |")
    yield ""
    yield ("图表使用封存的逐请求数据，完整判据见 [汇总](score/summary.json)，复算方式见 "
           "[脚本](../../../scripts/report_e450.py)。无权重、私有视频、真实动作或额外模型调用。")


def plot(folder, result, delta, rows):
    """A single shared scale per panel, with signed numbers on every observed cell."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    font = font_manager.FontProperties(family="Noto Sans CJK SC")
    font_manager.findfont(font, fallback_to_default=False)
    plt.rcParams.update({"font.family": "Noto Sans CJK SC", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})
    fig = plt.figure(figsize=(12, 12), facecolor="white")
    fig.text(.055, .965, "LECS    /    E4.50      ·      HY-WorldPlay 8B AR Distilled", color=POS,
             size=11, weight="bold")
    fig.text(.055, .925, "保护旧观测的单向写入，对下一次生成有多大影响？",
             size=21, weight="bold")
    fig.text(.055, .891, "12 个开发布局    /    96 个配对请求    /    仅衡量名义运动下的画面表现", size=12)
    fig.text(.055, .838, "01    各对照减单向写入的局部误差", size=15, weight="bold")
    fig.text(.055, .812, "点和横线为均值差与 95% 整布局配对区间，橙色竖线标出各自 1% 的最低收益要求。", size=11)
    ax = fig.add_axes([.192, .584, .57, .206])
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=LIGHT, lw=.65)
    ax.axvline(0., color=INK, lw=.95)
    ax.set_yticks(range(len(CONTROLS)), [NAMES[k] for k in CONTROLS])
    ax.tick_params(axis="both", length=0, pad=8, labelsize=11)
    ax.set_ylim(len(CONTROLS)-.5, -.5)
    for i, arm in enumerate(CONTROLS):
        c = result["comparisons"][arm]
        center, low, high = np.asarray(c["local"]["estimate"])*10000
        color = POS if center > 0 else NEG if center < 0 else INK
        ax.plot([low, high], [i, i], color=color, linewidth=2.5, solid_capstyle="round")
        ax.plot(center, i, marker="o", markersize=8, color=color, markeredgecolor="white")
        ax.plot(result["arms"][arm]["local_mse"][0]*100., i, marker="|", color="#cb7a17",
                markersize=15, markeredgewidth=2.1)
        ax.text(1.058, i, percentage(c["relative"]), transform=ax.get_yaxis_transform(),
                ha="left", va="center", size=11, color=color)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.set_xlabel("局部 MSE 差 × 10⁴    ·    正值有利于单向写入", size=11, labelpad=7)
    fig.text(.795, .793, "相对降幅", size=10)
    fig.text(.055, .49, "02    每个请求的误差与判定转移", size=15, weight="bold")
    fig.text(.055, .465, "数字为联合写入减单向写入的局部 MSE 差 × 10⁴。右侧标记为两种策略对模板的判定。", size=11)
    grid = fig.add_axes([.133, .115, .821, .302])
    palette = LinearSegmentedColormap.from_list("effect", ["#f5b5a2", "#f6f8f9", "#81ccc4"])
    bound = float(np.max(np.abs(delta)))
    if bound > 0:
        grid.imshow(delta, cmap=palette, aspect="auto", vmin=-bound, vmax=bound,
                    interpolation="none")
    else:
        grid.set_facecolor("#f6f8f9")
    grid.set_xlim(-.5, 7.5)
    grid.set_ylim(11.5, -.5)
    grid.set_xticks(range(8), ["空 0", "空 1", "左 0", "左 1", "右 0", "右 1", "双 0", "双 1"])
    grid.set_yticks(range(12), [str(s)+("  左" if s % 2 else "  右") for s in SEEDS])
    grid.xaxis.tick_top()
    grid.tick_params(length=0, pad=6, labelsize=10)
    grid.set_xticks(np.arange(-.5, 8), minor=True)
    grid.set_yticks(np.arange(-.5, 12), minor=True)
    grid.tick_params(which="minor", length=0)
    grid.grid(which="minor", color="white", linewidth=1.5)
    for r, case in enumerate(rows):
        i, j = divmod(r, 8)
        d = 10000*delta[i, j]
        v = f"{d:+.2f}" if abs(d) >= .005 else ("0" if d == 0 else ("+ε" if d > 0 else "−ε"))
        grid.text(j-.107, i, v, ha="center", va="center", size=9, color=INK)
        flags = case["before"]+case["after"]
        grid.text(j+.27, i, flags, ha="center", va="center", size=8.2, color=INK,
                  weight="bold" if flags[0] != flags[1] else "normal")
    fig.text(.055, .078, "行是布局与运动方向。列是墙所在的一侧及第一段噪声编号。“错错”表示联合和单向均判错。", size=10)
    fig.text(.055, .053, "蓝绿色代表局部误差下降，橘红色代表误差上升。ε 表示绝对值低于显示精度的非零差。", size=10)
    fig.text(.055, .027, "判定基于两张参考模板。相机实际位姿、穿透、正常接触与真实推进均未判定。", size=10)
    with (folder/"effects.png").open("xb") as f:
        fig.savefig(f, format="png", dpi=180, facecolor="white")
    plt.close(fig)


def add_collection(directory, temporary):
    """Make the SC faces in a local Noto collection visible to Matplotlib."""
    from fontTools.ttLib import TTCollection
    from matplotlib import font_manager
    for weight in ("Regular", "Bold"):
        src = directory/f"NotoSansCJK-{weight}.ttc"
        with TTCollection(src, lazy=True) as group:
            face, = [f for f in group.fonts if f["name"].getDebugName(1) == "Noto Sans CJK SC"]
            output = Path(temporary)/f"SC-{weight}.otf"
            face.save(output)
        font_manager.fontManager.addfont(str(output))


def render(folder):
    result = replay_score(SCORE)
    rows = cases(index_rows(lines(SCORE / "scores.jsonl")))
    delta, _ = validate(rows, result)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("cases.csv", "effects.png", "tables.md"):
        check(not (folder/name).exists(), "use a new output directory")
    with (folder/"cases.csv").open("x", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    plot(folder, result, delta, rows)
    with (folder/"tables.md").open("x", encoding="utf-8") as f:
        print("\n".join(tables(result, rows)), file=f)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--noto-ttc", type=Path, help="Directory containing Noto Sans CJK collections")
    args = cli.parse_args()
    from tempfile import TemporaryDirectory
    with TemporaryDirectory() as temp:
        if args.noto_ttc is not None:
            add_collection(args.noto_ttc, temp)
        render(args.folder)
