"""Make a standalone, offline viewer. It only reads released synthetic test rows."""
import json
from pathlib import Path
import sys

from recount import MODELS, bank, read


def dataset():
    data = {}
    for row in read("centers"):
        point = [float(row[k]) for k in ("true_x", "true_y")]
        item = data.setdefault(row["layout"], {})
        post = item.setdefault(row["variant"], {"p": []})["p"]
        assert int(row["post"]) == len(post)
        post.append(point)
    for (code, state, path), values in bank("test").items():
        data[str(code)][state][path] = [[float(r[name]) for r in values] for name in MODELS]
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


HTML = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>LECS · E4.53 | 逐布局查看分段风险</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f6f7f5;color:#162f48;font:16px/1.6 "Segoe UI","Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{margin:0 auto;padding:30px 32px 42px;max-width:1210px}header,nav,.spread{display:flex;align-items:center;justify-content:space-between;gap:15px;flex-wrap:wrap}
header{font-size:14px;font-weight:700;color:#116a63;letter-spacing:.08em}h1{font-size:32px;line-height:1.32;letter-spacing:-.02em;margin:14px 0 7px}h2{font-size:19px;margin:0 0 10px}
p{margin:5px 0;color:#445f73}small,figcaption,footer{font-size:14px;color:#4a6679}nav{justify-content:flex-start;margin:22px 0 17px;border-top:1px solid #c2cfd7;padding-top:18px}
button,select{background:white;border:1px solid #a9bfc6;padding:7px 12px;border-radius:6px;color:inherit;font:inherit;cursor:pointer}
button:hover,select:hover{border-color:#14736d}button[aria-pressed=true]{background:#124f57;color:white;border-color:#124f57}label{display:flex;gap:8px;align-items:center}
section{display:grid;grid-template-columns:40% 1fr;gap:20px;align-items:stretch}article,figure{padding:18px 22px;background:white;border:1px solid #dae1e3;border-radius:9px;margin:0}
figure svg{display:block;width:100%;max-height:354px}#grid{display:grid;grid-template-columns:56px repeat(3,1fr);gap:6px;align-items:center;margin:14px 0}
#grid b{text-align:center;font-size:14px}#grid button{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;text-align:left;gap:5px;font-size:15px}
#grid button span{font-weight:650}#grid button em{font-style:normal}#grid button.bad{border-bottom:3px solid #b14a33}
table{width:100%;border-collapse:collapse;text-align:right}td,th{padding:7px 5px;border-bottom:1px solid #d9e2e6}th{font-size:14px;font-weight:600;color:#456177}th:first-child,td:first-child{text-align:left}
tr.muted{color:#788b97}#reading{padding:11px 14px;background:#eef6f4;margin-top:12px;border-left:4px solid #147267}#reading.bad{background:#fff2eb;border-color:#b14a33}
#pair{margin-top:16px}#pair button{font-size:14px}#pair strong{color:#1d4d6c}footer{margin-top:16px}button:focus-visible,select:focus-visible{outline:3px solid #e39b23}
@media(max-width:800px){main{padding:18px 12px}section{grid-template-columns:1fr}h1{font-size:25px}figure,article{padding:12px}#grid{grid-template-columns:39px repeat(3,1fr)}#grid button{padding:6px}td,th{font-size:13px}}
</style>
<main>
<header><span>LECS &nbsp; / &nbsp; E4.53 &nbsp; · &nbsp; 机制二</span><span>合成测试折 &nbsp; / &nbsp; 24 个布局 &nbsp; / &nbsp; 432 条路径</span></header>
<h1>同一条路，为什么挪动远处的柱子会改变判断？</h1>
<p>在九格里切换历史。每一格的 U、V 两条路径都从同一份已封存的历史表征读取。</p>
<nav>
<label>布局 <select id="layout" aria-label="布局"></select></label>
<label>读出 <select id="model" aria-label="读出"></select></label>
<label>查询路径 <button id="U">U</button><button id="V">V</button></label>
<label>累计风险 <select id="length" aria-label="累计路径长度">
<option value="0">0.4 m</option><option selected value="1">0.6 m</option><option value="2">0.8 m</option></select></label>
<button id="reset">复位到案例</button>
</nav>
<section>
<figure>
<h2 id="title"></h2><svg id="view" role="img" aria-label="胶囊身体扫掠与两根柱子的俯视图" viewBox="0 0 420 360"></svg>
<figcaption>俯视图按真实位置等比绘制，统一旋转或镜像使 U 在左。深色为选定长度的身体扫掠，虚线延伸至 0.8 m。圆柱半径 4 cm，身体半径 20 cm。几何真值只用于评估。</figcaption>
</figure>
<article>
<h2>九格中的累计穿透风险</h2>
<small>行表示近柱位置，列表示远柱位置。X 表示两路外。红色下边标出错判。</small>
<div id="grid"></div>
<table><thead><tr><th>身体路径</th><th>原始条件风险</th><th>首次穿透概率</th><th>累计风险</th></tr></thead><tbody id="rows"></tbody></table>
<div id="reading" aria-live="polite"></div>
<small>灰色行已越过首次穿透点，后续条件风险没有可观测标签。计算累计风险时仍保留全部输出。</small>
</article>
</section>
<article id="pair"><div class="spread"><h2>固定本路近柱，只移动远柱</h2><div><button id="first"></button> <button id="second"></button></div></div><div id="change"></div></article>
<footer>只展示测试折离线读数。阈值固定为 0.5，显示数值四舍五入，判断使用未舍入值。默认布局 453102 是唯一通过 B33 双路严格翻转的布局，仍有漏放。未接入 V3 或执行动作。可在本地离线使用。</footer>
</main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), codes=Object.keys(data);
const names=["B33 分段","逐帧投影 RGB","分组 RGB","VAE","全局 B33","仅动作","仅末帧","交换查询地址"];
codes.forEach(k=>$("layout").add(new Option(k,k)));names.forEach((m,i)=>$("model").add(new Option(m,i)));
let path="U",state="UV";
const n=x=>Number(x).toFixed(3), truth=(s,p)=>s[0]===p?1:s[1]===p?2:3;
function curve(k){
 const h=data[$("layout").value][k][path][+$("model").value],r=[],e=[];
 let q=1;h.forEach(v=>{e.push(v*q);q*=1-v;r.push(1-q)});return {h,r,e};
}
function pick(k){state=k;draw()}
function draw(){
 const group=data[$("layout").value],j=+$("length").value,p=path,o=p==="U"?"V":"U",s=state,t=truth(s,p),d=[.4,.6,.8][j];
 $("U").setAttribute('aria-pressed',p==="U");$("V").setAttribute('aria-pressed',p==="V");
 $("title").textContent=s+" 历史  ·  路径 "+p+"  ·  "+d+" m";
 const project=([x,y])=>[210-246*y,292-246*Math.abs(x)];
 let chart="";
 function line(a,b,w,c,dash=""){chart+='<line x1="'+a[0]+'" y1="'+a[1]+'" x2="'+b[0]+'" y2="'+b[1]+'" stroke="'+c+'" stroke-width="'+w+'" stroke-linecap="round" stroke-dasharray="'+dash+'"/>'}
 function text(x,y,v,c,size=16){chart+='<text text-anchor="middle" x="'+x+'" y="'+y+'" fill="'+c+'" font-weight="600" font-size="'+size+'">'+v+'</text>'}
 function dot(x,y,r,c){chart+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" stroke="white" stroke-width="2"/>'}
 const pos=(k,length)=>{const a=group[k+k].p[0];return project(a.map(v=>length*v/Math.hypot(...a)))};
 for(const k of [o,p]){line([210,292],pos(k,.8),98.4,"#eef2f4")}
 line([210,292],pos(p,d),98.4,"#a6d4cd");
 for(const k of [o,p]){line([210,292],pos(k,.8),2,k===p?"#135a5e":"#778da2","5 5");
 const [x,y]=pos(k,.8);text(x+(k==="U"?-62:62),y+4,k,k===p?"#085655":"#56708a",20)}
 line([210,292],pos(p,d),3,"#11665e");dot(...pos(p,d),5,"#115851");
 dot(210,292,7,"#162f48");text(210,320,"起点","#162f48",14);
 group[s].p.forEach((v,i)=>{const [x,y]=project(v);dot(x,y,9.84,"#af482e");text(x,y-17,i?"远柱":"近柱","#9b4029",14)});
 $("view").innerHTML=chart;
 let grid='<b>近 / 远</b><b>U</b><b>V</b><b>X</b>';
 for(const a of "UVX"){grid+="<b>"+a+"</b>";for(const b of "UVX"){
 const k=a+b,x=curve(k).r[j],bad=(x>=.5)!==(truth(k,p)<=j);
 grid+='<button data-k="'+k+'" class="'+(bad?'bad':'')+'" aria-pressed="'+(s===k)+'"><span>'+k+'</span><em>'+n(x)+'</em></button>';}}
 $("grid").innerHTML=grid;document.querySelectorAll("[data-k]").forEach(b=>b.onclick=()=>pick(b.dataset.k));
 const {h,e,r}=curve(s);$("rows").innerHTML=h.map((v,i)=>'<tr class="'+(t<i?'muted':'')+'"><td>'+["0–0.4 m","0.4–0.6 m","0.6–0.8 m"][i]+'</td><td>'+n(v)+'</td><td>'+n(e[i])+'</td><td>'+n(r[i])+'</td></tr>').join("");
 const block=t<=j,pred=r[j]>=.5; $("reading").className=pred===block?"":"bad";
 $("reading").textContent="真值为"+(block?"穿透":"未穿透")+"，"+d+" m 累计风险 "+n(r[j])+"，"+(pred===block?"判断相符。":block?"危险动作漏放。":"安全动作误拒。");
 const a=p+"X",b=p+o,u=curve(a).r[j],v=curve(b).r[j];
 $("first").textContent=a+" · 两路外";$("first").onclick=()=>pick(a);
 $("second").textContent=b+" · 另一路";$("second").onclick=()=>pick(b);
 $("change").innerHTML="路径 "+p+" 在 "+d+" m 内"+(j?"均会穿透":"均未穿透")+"。累计风险由 <strong>"+n(u)+"</strong> 变为 <strong>"+n(v)+"</strong>，变化 "+(100*(v-u)).toFixed(2)+" 个百分点。"+((u>=.5)!==(v>=.5)?"判断跨过了阈值。":"判断未跨过阈值。");
}
function reset(){path="U";state="UV";$("layout").value="453102";$("model").value="0";$("length").value="1";draw()}
for(const id of ["layout","model","length"])$(id).onchange=draw;
for(const k of "UV")$(k).onclick=()=>{path=k;draw()};$("reset").onclick=reset;reset();
</script></html>"""


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x", encoding="utf-8") as stream:
        stream.write(HTML.replace("__DATA__", dataset())+"\n")
