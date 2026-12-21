"""Offline views of all prespecified pairs. Reads only the published CSVs."""
from html import escape
from pathlib import Path
import json
import sys

from recount import KEYS, TAGS, read

LABELS = ("原 B33", "B33 + 对齐", "B33 + 均值", "B33 + 反序", "冻结后换均值", "冻结后换反序",
          "动作 + 对齐项", "VAE", "VAE + 对齐", "VAE + 均值", "VAE + 反序", "动作", "末帧",
          "分组 RGB", "逐帧 RGB", "B33 + 逐帧 RGB", "原版 Prediction")
NAMES = dict(zip(TAGS, LABELS, strict=True))


def bank():
    raw = {(int(v["layout"]), v["path"], v["method"]): v for v in read("pairs")}
    assert len(raw) == len(TAGS)*48
    return {m: [[float(raw[i, q, m][k]) for k in ("qX", "qr", "XX", "Xr", "rX", "rr")]
                for i in KEYS for q in "UV"] for m in TAGS}


def figure(data):
    navy, red, teal, gold, text = "#162F45", "#AD3825", "#007469", "#8C5A11", "#425B70"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="716" viewBox="0 0 1200 716">',
           '<title>固定本路近柱，改变路外远柱后的累计风险</title>',
           '<desc>六种读出各展示全部 48 对，每个点对应一条路径。两轴均为 0.6 米累计风险。</desc>',
           '<rect width="1200" height="716" fill="#fff"/>',
           '<g font-family="Arial, Microsoft YaHei, Noto Sans CJK SC, sans-serif">']

    def label(x, y, words, size=15, ink=navy, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{ink}" font-weight="{weight}" '
                   f'text-anchor="{anchor}">{escape(words)}</text>')

    def line(x, y, u, v, stroke, dash="none"):
        svg.append(f'<path d="M{x} {y}L{u} {v}" fill="none" stroke="{stroke}" stroke-dasharray="{dash}"/>')

    label(33, 40, "同一条危险路径，移动路外远柱后还能报警吗？", 26, navy, 700)
    label(33, 73, "横轴为远柱在两路外时的风险，纵轴为远柱在另一路时的风险。每图 24 个布局 × 两路，点可重叠。", 16, text)
    for j, m in enumerate(("b33", "b33_align", "b33_mean", "b33_reverse", "vae_align", "rgb_exact")):
        x = 53+392*(j % 3)
        y = 135+274*(j//3)
        w = 185
        label(x, y-15, NAMES[m], 18, navy, 700)
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{w}" fill="#F6F9FB" stroke="#CAD7E1"/>')
        for off, light in ((0, "#E4F6F0"), (w/2, "#FCECE8")):
            svg.append(f'<rect x="{x+w/2}" y="{y+off}" width="{w/2}" height="{w/2}" fill="{light}"/>')
        line(x, y+w/2, x+w, y+w/2, "#7590A4", "3 3")
        line(x+w/2, y, x+w/2, y+w, "#7590A4", "3 3")
        line(x, y+w, x+w, y, "#93A7BB")
        for tick in [0, .5, 1]:
            label(x+w*tick, y+w+17, f"{tick:g}", 12, text, anchor="middle")
            label(x-9, y+w*(1-tick)+4, f"{tick:g}", 12, text, anchor="end")
        count = [0]*4
        clean = 0
        delta = 0
        for a, b, *low in data[m]:
            category = (2 if a < .5 else 0)+(1 if b < .5 else 0)
            count[category] += 1
            clean += int(min(a, b) >= .5 > max(low))
            delta += (min(a, b)-max(low))/48
            color = (teal, red, gold, text)[category]
            svg.append(f'<circle cx="{x+a*w:.3f}" cy="{y+(1-b)*w:.3f}" r="3.35" '
                       f'fill="{color}" fill-opacity=".64" stroke="white" stroke-width=".4"/>')
        for k, (name, color) in enumerate(zip(("双报警", "转为漏放", "转为报警", "双漏放"),
                                               (teal, red, gold, text))):
            label(x+205, y+22+k*27, name, 14, color)
            label(x+326, y+22+k*27, str(count[k]), 16, color, 700, "end")
        line(x+204, y+119, x+328, y+119, "#D1DDE6")
        label(x+205, y+145, "六项全对", 14, text)
        label(x+326, y+145, str(clean), 15, navy, 700, "end")
        label(x+205, y+173, "平均 M", 14, text)
        label(x+326, y+173, f"{delta:+.3f}", 15, navy, 700, "end")
    line(33, 636, 1168, 636, "#D1DDE6")
    label(33, 667, "虚线为 0.5 报警门槛。对角线下方表示分数下降，红色区域表示从报警变为漏放。", 16, text)
    label(33, 694, "M 取两种危险历史的较低风险，减去四种安全历史的最高风险。六项全对还要求同一门槛正确分隔二者。", 16, text)
    svg.append("</g></svg>")
    return "\n".join(svg)+"\n"

def explorer(data):
    body = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LECS · E4.54 逐对核查</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f8;color:#172f46;font:16px/1.6 system-ui,"Microsoft YaHei",sans-serif}
main{margin:auto;max-width:1150px;padding:30px 22px}header{display:flex;align-items:center;justify-content:space-between;color:#006e64;font-weight:650}
h1{font-size:clamp(23px,4vw,34px);line-height:1.25;margin:20px 0 10px}p{margin:9px 0 16px;color:#405b73}
section{padding:18px 22px;background:white;border:1px solid #d8e2e9;border-radius:14px;margin:15px 0}
button,select{border:1px solid #b8c9d4;padding:6px 10px;border-radius:6px;background:white;font:inherit;color:#162f46;cursor:pointer}
button:hover,button:focus-visible,select:focus-visible{border-color:#00766b;outline:2px solid #c9e9df}button{font-weight:600}
nav{display:flex;align-items:center;gap:10px;flex-wrap:wrap}label{color:#435d75}strong{color:#006d64}
#keys{display:grid;grid-template-columns:repeat(12,1fr);gap:5px;margin-top:14px}
#keys button{font:600 14px/1.6 system-ui;padding:6px 0;border:0}
#keys [aria-current=true]{outline:2px solid #183046;outline-offset:-2px}
.h0{background:#d8f0e8;color:#00594c}.h1{background:#ffe1d7;color:#932814}.h2{background:#faeccc;color:#805205}.h3{background:#e6ebf0;color:#3e556a}
h2{font-size:20px;margin:0 0 6px}.sm{font-size:14px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px;text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
td,th{padding:8px 9px;border-bottom:1px solid #e0e8ed}td:first-child,th:first-child{text-align:left}
td:last-child{font-weight:650}th{color:#405b73;font-weight:500}tr.focus{background:#ecf7f4;font-weight:600}
.neg{color:#aa3926}.pos{color:#007167}.tag{padding:4px 8px;border-radius:5px;display:inline-block;margin-right:6px}
@media(max-width:710px){main{padding:16px 10px}section{padding:14px 10px}#keys{grid-template-columns:repeat(6,1fr)}td,th{padding:7px 6px}header{font-size:14px}}
@media(max-width:510px){
h1{text-wrap:balance}nav{display:grid;grid-template-columns:1fr 1fr;gap:8px}
nav label{grid-column:1;grid-row:1}nav select{grid-area:1 / 1 / 2 / 3;margin-left:48px;min-width:0}
#summary{display:grid;grid-template-columns:1fr 1fr;gap:5px}.tag{text-align:center;margin:0}
th:first-child,td:first-child{position:sticky;left:0;background:#fff}tr.focus td:first-child{background:#ecf7f4}
}
</style>
<main><header><span>LECS　/　E4.54</span><span>24 个布局　·　48 对</span></header>
<h1>一根路外远柱，能改变本路的危险预警吗？</h1>
<p>固定本路近柱，选一个布局和路径，对照远柱在两路外、移到另一路时的 0.6 m 累计风险。在这两种状态下，本路都应报警。</p>
<section><nav><label for="method">读出</label><select id="method"></select>
<button id="prev">上一对</button><button id="next">下一对</button></nav>
<p id="summary" aria-live="polite"></p><div id="keys"></div>
<p class="sm">01–24 对应种子 454101–454124。U 和 V 是同一历史中的两条候选路。选中任意一格可查看全部方法。</p></section>
<section><h2 id="case"></h2><p id="explain"></p>
<div class="scroll" tabindex="0" aria-label="各方法的六种状态风险和分离量，可横向滚动"><table><thead><tr id="head"></tr></thead><tbody id="rows"></tbody></table></div>
<p class="sm">状态首字母代表近柱，第二个字母代表远柱，X 表示两路之外。前两列为危险历史，后四列为安全历史。红字表示按该方法门槛判错，绿色表示判对。M 为危险最低分减安全最高分，正值仅表示分数可分。</p>
<p class="sm">原版 Prediction 展示 1 − 安全概率，原安全概率低于 0.8 时报警。其余方法按累计风险达到 0.5 报警。颜色和计数使用舍入前的精确数值。此页仅用于合成样本回看。</p></section></main>
<script>
const data=PAYLOAD, names=LABELS, el=id=>document.getElementById(id), method=el('method');
let pick=0;
for(const [key,v] of Object.entries(names)){method.add(new Option(v,key))}
method.value='b33_align';
const alarm=(m,x)=>m==='prediction'?x>1-.8:x>=.5;
const fmt=x=>x.toFixed(4);
function draw(){
 const m=method.value, q=pick%2?'V':'U', r=q==='U'?'V':'U', counts=[0,0,0,0];
 el('keys').replaceChildren();
 data[m].forEach(([x,y],i)=>{
   let a=(alarm(m,x)?0:2)+(alarm(m,y)?0:1);counts[a]++;
   let b=document.createElement('button');b.textContent=String(1+Math.floor(i/2)).padStart(2,'0')+(i%2?'V':'U');
   b.className='h'+a;b.setAttribute('aria-current',String(i===pick));b.title=fmt(x)+' → '+fmt(y);
   b.onclick=()=>{pick=i;draw();el('keys').children[i].focus({preventScroll:true})};el('keys').append(b);
 });
 el('summary').innerHTML=counts.map((n,i)=>'<span class="tag h'+i+'">'+['双报警','转为漏放','转为报警','双漏放'][i]+' '+n+'</span>').join('');
 const [x,y]=data[m][pick];el('case').textContent='布局 '+(454101+Math.floor(pick/2))+'　路径 '+q;
 el('explain').textContent=names[m]+' 的风险从 '+fmt(x)+' 变为 '+fmt(y)+'，变化 '+(y>x?'+':'')+fmt(y-x)+'。';
 el('head').innerHTML=['读出',q+'X',q+r,'XX','X'+r,r+'X',r+r,'M'].map(k=>'<th>'+k+'</th>').join('');
 el('rows').innerHTML=Object.keys(data).map(k=>{
  const a=data[k][pick], margin=Math.min(a[0],a[1])-Math.max(...a.slice(2));
  const cells=a.map((z,j)=>'<td title="'+z+'" class="'+(alarm(k,z)===(j<2)?'pos':'neg')+'">'+fmt(z)+'</td>').join('');
  return '<tr class="'+(m===k?'focus':'')+'"><td>'+names[k]+'</td>'+cells+'<td title="'+margin+'">'+fmt(margin)+'</td></tr>'
 }).join('');
}
el('prev').onclick=()=>{pick=(pick+47)%48;draw()};el('next').onclick=()=>{pick=(pick+1)%48;draw()};
method.onchange=draw;draw();
</script></html>
"""
    return body.replace("PAYLOAD", json.dumps(data, allow_nan=False)).replace(
        "LABELS", json.dumps(NAMES, ensure_ascii=False))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    raw = bank()
    for name, rendered in (("phase.svg", figure(raw)), ("explorer.html", explorer(raw))):
        with (folder/name).open("x", encoding="utf-8") as output:
            output.write(rendered)
