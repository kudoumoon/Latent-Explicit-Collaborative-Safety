"""WSL one-shot analysis of a single pinned E4.27–29 chain. Never starts a GPU job."""
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


# This code runs over SSH. It reads only summaries and the pinned job's small ledgers.
REMOTE = r"""
from collections import Counter
import json
from pathlib import Path
import re
import sys

base = Path.home()/'yuetao/World Model Safety'
track = base/'workspace/incoming/prefix27_1a823f0279'
rev = '1a823f027930f8a803f3b0935078a789fcf61fbd'


def check(valid, reason):
    if not valid:
        raise ValueError(reason)


def rows(folder, name):
    p = folder/'data'/name
    check(not p.is_symlink() and p.stat().st_size < 8000000, 'unexpected file')
    return list(map(json.loads, p.read_bytes().splitlines()))


def collect():
    if not (track/'end').exists():
        return dict(state='pending')
    code = int((track/'exit').read_text())
    if code:
        return dict(state='stopped', exit=code)
    stages = ['E4_27_binding', 'E4_27_binding', 'E4_28_read', 'E4_29_increment']
    runs = list(map(Path, (track/'runs').read_text().splitlines()))
    check(len(runs) == len(set(runs)) == 4, 'run count')
    for path, stage in zip(runs, stages):
        check(path.resolve().parent == (base/'E4 v2/outputs'/stage).resolve()
              and re.fullmatch(r'run_[0-9_]+', path.name), 'run path')
        check((path/'commit').read_text().strip() == rev and
              (path/'exit').read_text().strip() == '0', 'run version or exit')
    official, features, reader, increment = runs
    snapshots = rows(official, 'events.jsonl')
    check([x['case'] for x in snapshots] == list(range(38)) and
          all(x['stage'] == 'official' and x['action'] and
              x['same'] == dict(logits=True, risk=True, intent=True) for x in snapshots),
          'head drift')
    ledger = rows(features, 'events.jsonl')
    link = features/'data/resume.json'
    if link.exists():
        from hashlib import sha256
        info = json.loads(link.read_bytes())
        source = base/'E4 v2/outputs/E4_27_binding'/info['source']
        check(source.name == 'run_20261220_061450_146861' and
              source.resolve().parent == (base/'E4 v2/outputs/E4_27_binding').resolve() and
              (source/'exit').read_text().strip() == '1' and
              (source/'commit').read_text().strip() == info['revision'] ==
              '1a823f027930f8a803f3b0935078a789fcf61fbd', 'prior source')
        check(sha256((source/'data/events.jsonl').read_bytes()).hexdigest()
              == info['source_sha256'], 'prior digest')
        start, stop = info['start'], info['stop']
        count = len(info['reused'])
        check(0 < count < 12 and start == 51 and stop == 67+20*count and
              info['reused']+info['recomputed'] == list(range(41501, 41513))
              and len(info['files']) == 43*count, 'prior seeds')
        ledger = ledger[:start]+rows(source, 'events.jsonl')[start:stop]+ledger[start:]
    stages = Counter(x.get('stage') for x in ledger)
    check(ledger[-1]['stage'] == 'end' and stages['write'] == 48 and
          stages['query'] == 192 and stages['reverse'] == 16, 'replay')
    check(len(rows(features, 'joined.jsonl')) == 48 and len(rows(features, 'spread.jsonl')) == 48,
          'binding')
    b = json.loads((reader/'data/summary.json').read_bytes())
    c = json.loads((increment/'data/summary.json').read_bytes())
    check(b['panel'] == 'B' and sum(b['truth']) == 9888 and
          len(rows(reader, 'truth.jsonl')) == 48 and len(rows(reader, 'predictions.jsonl')) == 120
          and len(rows(reader, 'swaps.jsonl')) == 96, 'reader census')
    check(c['mode'] == 'full' and c['audit']['layouts'] == 12 and
          len(rows(increment, 'labels.jsonl')) == 192 and
          len(rows(increment, 'pairs.jsonl')) == 96 and
          len(rows(increment, 'predictions.jsonl')) == 1728, 'increment census')
    return dict(state='complete', revision=rev, runs=[p.name for p in runs], reader=b, increment=c)


try:
    print(json.dumps(collect(), allow_nan=False))
except (KeyError, OSError, TypeError, ValueError) as error:
    print(json.dumps(dict(state='invalid', kind=type(error).__name__)))
"""

PROMPT = """只做一次中文科研初审，直接输出 Markdown 报告。不要调用工具、启动实验、发布或改文件。
仅分析下面的数值表，严格保留负结果。E4.27 原生 HY 54 层复现，38 例官方头、48 写、
192 查询、16 反序和地址登记已通过脚本核对。E4.28 B 是 12 个已用开发布局留一，
四世界 × 两侧 × 103 长度，9888 行并非独立样本。混淆矩阵行是真值，列是预测，
顺序为自由、接触、穿透。早融合 early 给同侧加 1、异侧减 1，与空槽竞争，
late 仅取消这个偏置。比较穿透、接触召回、方向排序及配对区间，区分 V3 地址、内容与几何。
E4.29 在独立渲染参考下计算全潜码 MSE，96 对短动作共用 12 对噪声。
比较 B33 平均误差预测及 B27 的选样收益、最强简单对照、区间和去中心化差分。
正 gain 表示相对随机减少误差，双噪声付出两次前向。不能推论物理安全或生成因果。
给出可支持的结论、未通过的主张、下一项有区分力的建议。标明仅为汇总初审，未重新审计私有张量。
"""


def report_input(packet):
    b, c = packet['reader'], packet['increment']
    def subset(data, keys):
        return {k: data[k] for k in keys.split()}
    models = {k: subset(b['models'][k], 'wins ties pairs correct confusion') for k in
              'early late rgb vae address geometry witness combined current action'.split()}
    arms = {k: subset(c['models']['arms'][k],
                      'mean_mse gain order delta_mse centered_delta_mse same_dd_mse') for k in
            'mean current b33 b27 noise v clean residual joint_controls'.split()}
    data = dict(reader=models, paired=subset(b, 'error_reduction ranking_gain unknown'),
                swaps=subset(b['models']['early'], 'relevant unrelated localization'),
                audit=subset(c['audit'], 'loss random_to_oracle common_energy_fraction'),
                arms=arms, comparison={k: subset(c['models']['versus'][k], 'gain_difference ci95')
                                       for k in arms if k != 'b27'},
                gates=subset(c['models'], 'selection source_screen'))
    def numeric(x):
        if isinstance(x, dict):
            return all(map(numeric, x.values()))
        if isinstance(x, list):
            return all(map(numeric, x))
        return x is None or isinstance(x, (int, float))
    if not numeric(data):
        raise ValueError('non-numeric model input')
    return PROMPT+json.dumps(data, allow_nan=False)


def fetch():
    ssh = ['ssh', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10',
           'songping', 'python3 -']
    try:
        result = subprocess.run(ssh, input=REMOTE, text=True, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        return dict(state='disconnected')
    if result.returncode == 255:
        return dict(state='disconnected')
    result.check_returncode()
    return json.loads(result.stdout)


def listen(out):
    out.mkdir(mode=0o700, exist_ok=True, parents=True)
    with (out/'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out/'terminal.json').exists():
            return
        while True:
            packet = fetch()
            state = packet['state']
            print(time.strftime('%FT%TZ', time.gmtime()), state, flush=True)
            if state not in ('disconnected', 'pending'):
                break
            time.sleep(300)
        with (out/'terminal.json').open('x') as file:
            json.dump(packet, file, allow_nan=False)
        if state != 'complete':
            return
        prompt = report_input(packet)
        cli = shutil.which('codex')
        if not cli:
            raise RuntimeError('no Codex CLI')
        with (out/'analysis.started').open('x') as marker:
            marker.write(time.strftime('%FT%TZ', time.gmtime()))
        result = subprocess.run([cli, 'exec', '--sandbox', 'read-only', '--ephemeral',
                                 '--color', 'never', '-o', str(out/'analysis.md'), '-'],
                                input=prompt, text=True, timeout=1200, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL)
        with (out/'analysis.exit').open('x') as file:
            print(result.returncode, file=file)
        result.check_returncode()


if __name__ == '__main__':
    os.umask(0o077)
    listen(Path(sys.argv[1]).resolve())
