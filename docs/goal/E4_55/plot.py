"""Offline SVG and interactive nine-state viewer, generated only from verified CSVs."""
from html import escape
import json
from pathlib import Path
import sys

from recount import BASE, MAIN, METHODS, PANELS, index, layout_keys, read, verify

NAMES = dict(zip(METHODS, (
    "仅动作", "原 B33", "B 减半", "减半 + 对齐 A", "减半 + 均值 G", "减半 + 反序 R",
    "减半 + 残差 C", "原权重 + 对齐 A", "原权重 + 均值 G", "原权重 + 残差 C",
    "冻结 B · 时间残差 C", "冻结 B · 均值 G", "冻结 B · 对齐 A", "冻结 B · 重拟合反序",
    "冻结 B · 重拟合错一帧", "冻结 B · 测试反序", "冻结 B · 测试错一帧", "原 VAE",
    "VAE + 对齐", "仅末帧", "分组 RGB", "逐帧 RGB", "原版 Prediction",
    "冻结 B · RGB 残差", "冻结 VAE · VAE 残差"), strict=True))
FIELDS = ("qq", "qr", "qX", "rq", "rr", "rX", "Xq", "Xr", "XX")


def figure():
    ci = index(read("intervals"), "panel", "left", "right", "metric")
    ue = read("ue_by_map")
    pairs = read("pairs")
    order = (BASE, "thin", "thin_a", "full_a", "thin_g", "full_g", "thin_c", "full_c",
             MAIN, "offset_a", "offset_g", "offset_reverse", "offset_shift", "frozen_reverse",
             "frozen_shift", "offset_rgb", "offset_vae", "prediction")
    ink, muted, teal, rust = "#122c42", "#445a6c", "#006b60", "#a93925"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="906" viewBox="0 0 1240 906">',
           '<title>E4.55 变速布局、配对匀速布局与既有 UE 四图</title>',
           '<desc>每行一个方法。主图给出近段分离量及区间，右侧分列双报警、九格全对和长动作错误。</desc>',
           '<rect width="100%" height="100%" fill="#fff"/>',
           '<g font-family="Inter,Arial,Microsoft YaHei,Noto Sans CJK SC,sans-serif">']

    def label(x, y, msg, size=16, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(msg))}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    def pos(x):
        return 425+float(x)*160

    label(28, 40, "E4.55    |    保留原判断，时间信息能补上哪些缺口？", 26, ink, 700)
    label(28, 73, "同一批 24 个新布局，逐一改变组内速度。每种速度各 48 对，两种速度不相加。", 17, muted)
    for x, msg in ((427, "变速 · 风险分离 M"), (712, "变速 · 48 对"), (924, "匀速 · 48 对"),
                   (1128, "UE 长动作 · 96 条")):
        label(x, 112, msg, 17, ink, 700, "middle")
    label(28, 144, "风险读出", 16, ink, 700)
    for i in (-1, 0, 1):
        label(pos(i), 144, str(i), 14, muted, 400, "middle")
    columns = (658, 767, 870, 974, 1077, 1174)
    for x, msg in zip(columns, ("双报警", "九格全对", "双报警", "九格全对", "漏放 / 48", "误拒 / 48")):
        label(x, 144, msg, 15, muted, 400, "middle")
    line(28, 157, 1211, 157, "#c8d3dc")
    for j, name in enumerate(order):
        y = 181+j*34
        key = name == MAIN
        if key or name == BASE:
            tint = "#e1f4ef" if key else "#edf3f7"
            svg.append(f'<rect x="20" y="{y-23}" width="1196" height="33" fill="{tint}"/>')
        elif j in (8, 15):
            line(28, y-23, 1211, y-23, "#c8d3dc")
        for x in (265, 425, 585, 608, 818, 1026):
            line(x, y-23, x, y+11, "#a5b9c8" if x == 425 else "#e1e8ec")
        sm = ci["warp", name, "", "margin"]
        lo, x, hi = (pos(sm[k]) for k in ("lo", "estimate", "hi"))
        color = teal if key else ink
        label(28, y, NAMES[name], 16, color, 700 if key or name == BASE else 400)
        line(lo, y-6, hi, y-6, color, 2)
        for i in (lo, hi):
            line(i, y-10, i, y-2, color, 1.3)
        svg.append(f'<circle cx="{x}" cy="{y-6}" r="4.5" fill="{color}"/>')
        value = f'{float(sm["estimate"]):+.2f}'
        if hi > 525:
            label(lo-10, y, value, 14, color, 500, "end")
        else:
            label(hi+10, y, value, 14, color, 500)
        counts = [sum(int(r[k]) for r in pairs if r["method"] == name and r["panel"] == p)
                  for p in ("warp", "uniform") for k in ("double", "nine")]
        counts += [sum(int(r[k]) for r in ue if r["method"] == name and r["label"] == "body"
                       and r["family"] == "A" and float(r["end_m"]) == .92)
                   for k in ("false_safe", "false_block")]
        for i, (u, num) in enumerate(zip(columns, counts)):
            label(u, y, num, 17, rust if i >= 4 and num else color, 700 if key else 400, "middle")
    line(28, 773, 1211, 773, "#c8d3dc")
    label(28, 804, "M 取两种危险状态的较低风险，减去四种安全状态的最高风险。横线是按布局重采样的 95% 区间。", 16, muted)
    label(28, 835, "双报警只检查两种危险状态。九格全对还要正确识别另一个危险状态和六个安全状态。两者均在 0.6 m 计算。", 16, muted)
    label(28, 866, "UE 使用原来的四图、A 族 0.92 m 身体标签。原版 Prediction 沿用安全概率门。完整 25 种读出可在交互页查看。", 16, muted)
    return "\n".join(svg+["</g></svg>"])


def viewer():
    pairs = index(read("pairs"), "panel", "layout", "path", "method")
    data = {p: {name: [[float(pairs[p, i, q, name][k]) for k in FIELDS]
                        for i in layout_keys(p) for q in "UV"] for name in METHODS} for p in PANELS}
    flags = {p: {name: [[int(pairs[p, i, q, name][k]) for k in ("double", "nine")]
                         for i in layout_keys(p) for q in "UV"] for name in METHODS} for p in PANELS}
    return (HTML.replace("@DATA@", json.dumps(data, separators=(",", ":")))
            .replace("@FLAGS@", json.dumps(flags, separators=(",", ":")))
            .replace("@NAMES@", json.dumps(NAMES, ensure_ascii=False)))

HTML = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>LECS · E4.55 九状态对照</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#18334a;background:#f4f7f9;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1150px;padding:24px;margin:auto}h1{font-size:clamp(23px,3vw,32px);margin:6px 0}
p{margin:6px 0 12px}.hint{color:#52667b}
.panel,.toolbar{display:flex;gap:12px;align-items:center;flex-wrap:wrap}button,select{font:inherit;color:inherit;
background:white;border:1px solid #bbcbd7;border-radius:6px;padding:6px 12px;max-width:100%;cursor:pointer}
button:hover{border-color:#006b60}button[aria-pressed=true]{background:#18334a;color:white}
header{border-bottom:1px solid #cfdae2;margin-bottom:18px}section,article{background:white;
border:1px solid #d5e0e7;border-radius:9px;padding:16px}section{margin:14px 0}.toolbar{justify-content:space-between}
#keys{display:grid;grid-template-columns:repeat(24,1fr);gap:4px;margin-top:12px}
#keys button{font-size:12.5px;padding:4px 0;font-weight:600}#case{font-size:19px;font-weight:700}
#grids{display:grid;gap:14px;grid-template-columns:repeat(3,minmax(0,1fr))}
h2{font-size:18px;margin:0}table{width:100%;font-size:15px;border-collapse:collapse}
th,td{font-variant-numeric:tabular-nums;text-align:right;padding:5px 8px;border-bottom:1px solid #dee6ec;white-space:nowrap}
th:first-child,td:first-child{text-align:left}td:first-child button{font:inherit;padding:0;border:none;text-decoration:underline;text-underline-offset:3px;background:transparent}
.grid{table-layout:fixed;margin:8px 0;border-collapse:separate;border-spacing:3px}
.grid td,.grid th{padding:4px 1px;text-align:center;border:none;font-size:13.5px}
.grid th{color:#52667b}.grid td{border-radius:4px;font-size:15px;font-weight:650}
.grid td span{display:block;font-size:12px;font-weight:500}.ok{background:#e4f5f0;color:#005950}
.bad{background:#ffece5;color:#992f1e}.focus{background:#e4f5f0}.scroll{overflow:auto}
.tag{font-size:13px;letter-spacing:.07em;font-weight:700;color:#006b60}.label{font-size:14px}
.summary{margin-top:8px;font-size:14px}.nav{display:flex;gap:6px}
@media(max-width:945px){#grids{grid-template-columns:1fr}#keys{grid-template-columns:repeat(12,1fr)}}
@media(max-width:580px){main{padding:12px}section,article{padding:12px}#keys{grid-template-columns:repeat(6,1fr)}
.panel,.toolbar{gap:8px}body{font-size:15px}.toolbar button{padding:6px 9px}.nav{width:100%}.nav button{flex:1}}
</style><main>
<header><div class="tag">LECS &nbsp; / &nbsp; E4.55 &nbsp; · &nbsp; 离线证据浏览</div>
<h1>改动路外远柱，本路判断会跟着变吗？</h1>
<p class="hint">逐格显示 0.6 m 累计风险。每张表代表同一布局和同一条候选路径。颜色标记判断对错，数值保留四位，判定用未取整的分数。</p></header>
<div class="panel"><label>历史 <select id="panel"><option value="warp">变速 · 主检验</option>
<option value="uniform">匀速 · 同布局</option><option value="old">上轮 · 旧布局</option></select></label>
<label>对照 <select id="method"></select></label></div>
<section><div class="toolbar"><div id="case" aria-live="polite"></div>
<div class="nav"><button id="prev">上一条</button><button id="next">下一条</button></div></div>
<div id="keys"></div></section>
<p class="label" id="legend"></p><div id="grids"></div>
<section><h2>全部 25 种读出</h2><p class="label">点击方法名可替换第三张表。双报警要求近柱在本路，远柱在两路外和另一路时都报警。M 大于零表示两种危险状态均排在四个指定安全状态之前。</p>
<div class="scroll"><table><thead><tr><th>方法</th><th>本例 M</th><th>双报警</th><th>九格全对</th>
<th>整组双报警</th><th>整组九格全对</th></tr></thead><tbody id="rows"></tbody></table></div></section>
<p class="hint">本页只展示合成历史，变速和匀速共享同一批布局。旧布局只作回归。原版 Prediction 以安全概率低于 0.8 报警，其余方法以风险达到 0.5 报警。这些候选均未执行。</p></main>
<script>
const data=@DATA@, flags=@FLAGS@, names=@NAMES@;
const el=k=>document.getElementById(k), ref='b33', main='offset_c';
let i=0;
for(const [value,label] of Object.entries(names)){el('method').add(new Option(label,value))}
el('method').value='thin_a';
const margin=v=>Math.min(v[1],v[2])-Math.max(v[4],v[5],v[7],v[8]);
const verdict=v=>v?'是':'否';
const setIdx=j=>{i=(j+48)%48;draw()};
for(let j=0;j<48;j++){
 const x=document.createElement('button');x.textContent=(1+(j>>1))+'UV'[j%2];x.onclick=()=>setIdx(j);
 el('keys').appendChild(x)
}
function draw(){
 const p=el('panel').value,n=el('method').value,q='UV'[i%2],r='VU'[i%2];
 const id=(p==='old'?454101:455101)+(i>>1);
 el('case').textContent='布局 '+id+' · 路径 '+q+'　'+(i+1)+' / 48';
 [...el('keys').children].forEach((b,j)=>b.setAttribute('aria-pressed',j===i));
 el('legend').textContent='行看近柱，列看远柱。'+q+' 为本路，'+r+' 为另一路，X 为两路外。只有第一行的三种状态会在 0.6 m 内穿透。';
 const grids=[];
 for(const [j,m] of [ref,main,n].entries()){
  const v=data[p][m][i], labels=[q,r,'X'];
  let h='<article><div class="tag">'+['原基线','主方法','自选对照'][j]+'</div><h2>'+names[m]+'</h2>';
  h+='<table class="grid"><tr><th>近 / 远</th>'+labels.map(a=>'<th>'+a+'</th>').join('')+'</tr>';
  for(let k=0;k<3;k++){
   h+='<tr><th>'+labels[k]+'</th>';
   for(let l=0;l<3;l++){
    const x=v[3*k+l],call=m==='prediction'?1-x<.8:x>=.5,hit=k===0,ok=hit===call;
    h+='<td class="'+(ok?'ok':'bad')+'" title="'+x+'">'+x.toFixed(4)+'<span>'+
       (hit?(call?'报警':'漏放'):(call?'误拒':'放行'))+'</span></td>'
   }
   h+='</tr>'
  }
  h+='</table><div class="summary">M '+margin(v).toFixed(4)+'　双报警 '+verdict(flags[p][m][i][0])+
     '　九格全对 '+verdict(flags[p][m][i][1])+'</div></article>';
  grids.push(h)
 }
 el('grids').innerHTML=grids.join('');
 el('rows').innerHTML=Object.keys(names).map(m=>{
  const scores=flags[p][m],f=scores[i],count=k=>scores.reduce((a,b)=>a+b[k],0);
  return '<tr class="'+(m===n?'focus':'')+'"><td><button data-method="'+m+'">'+names[m]+
    '</button></td><td>'+margin(data[p][m][i]).toFixed(4)+'</td><td>'+verdict(f[0])+
    '</td><td>'+verdict(f[1])+'</td><td>'+count(0)+' / 48</td><td>'+count(1)+' / 48</td></tr>'
 }).join('');
}
el('prev').onclick=()=>setIdx(i-1);el('next').onclick=()=>setIdx(i+1);
el('panel').onchange=el('method').onchange=draw;
el('rows').onclick=e=>{const m=e.target.dataset.method;if(m){el('method').value=m;draw();
 el('grids').scrollIntoView({block:'start'})}};
draw();
</script></html>"""


if __name__ == "__main__":
    verify()
    folder = Path(sys.argv[1])
    for name, content in (("evidence.svg", figure()), ("explorer.html", viewer())):
        with (folder/name).open("x", encoding="utf-8") as f:
            print(content, file=f)
