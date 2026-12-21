"""Render the four predeclared AA-BB action contrasts from public CSVs, offline."""
import csv
from pathlib import Path
import sys


def records(name, field, value):
    path = Path(__file__).with_name("data")/(name+".csv")
    with path.open() as f:
        return {(r["room"],r["mode"]):r for r in csv.DictReader(f) if r[field]==value}


def render():
    effects = records("effects","contrast","full")
    selections = records("panels","arm","AA")
    if effects.keys()!=selections.keys() or len(effects)!=4:
        raise ValueError("expected four paired results")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="523" viewBox="0 0 1180 523">',
             '<title>Obstacle-conditioned change in predicted risk, HY60 E4-01 and E4-07</title>',
             '<desc>The long action becomes more dangerous than the safe short action in neither room under the prespecified risk-change criterion.</desc>',
             '<rect width="1180" height="523" fill="white"/>',
             '<g font-family="DejaVu Sans, sans-serif" fill="#193244">']
    add = parts.append

    def text(x,y,label,size=17,weight=400,anchor="start",color="#193244"):
        add(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{color}">{label}</text>')

    def line(x,y,z,w,col,width=1):
        add(f'<line x1="{x}" x2="{z}" y1="{y}" y2="{w}" stroke="{col}" stroke-width="{width}"/>')

    long, short = "#AE3D1B", "#136B83"
    text(30,42,"When the obstacle enters the history",28,700)
    text(1148,41,"LECS     /     E4.52",16,700,"end","#416277")
    text(30,78,"Risk change in percentage points  (AA − BB)",18)
    for x,color,label in [(562,long,"0.8 m   unsafe with box"),(872,short,"0.4 m   safe with box")]:
        add(f'<circle cx="{x}" cy="72" r="6" fill="{color}"/>')
        text(x+15,78,label,17,600)
    line(30,100,1150,100,"#AAC1CE")
    text(31,130,"Room",16,700)
    text(123,130,"Readout",16,700)
    text(884,130,"0.8 m",16,700,"end",long)
    text(1000,130,"0.4 m",16,700,"end",short)
    text(1145,130,"D (long−short)",15,700,"end")
    for i in (1,3):
        add(f'<rect x="25" y="{146+73*i}" width="1130" height="73" fill="#F0F5F8"/>')
    for i in range(-3,4):
        x = 524+78*i
        line(x,143,x,438,"#7E96A6" if not i else "#D3DFE5",2 if not i else 1)
        text(x,130,f"{i*.5:g}",15,500,"middle")
    for i,(key,row) in enumerate(sorted(effects.items(),key=lambda kv:(kv[0][0],kv[0][1]!="prediction"))):
        room,mode = key
        y = 181+73*i
        text(31,y+6,room,17,700)
        text(123,y+6,mode.capitalize(),17)
        for dy,k,color,col in [(-10,"d0",long,884),(10,"d3",short,1000)]:
            value = float(row[k])*100
            x = round(524+156*value,3)
            line(524,y+dy,x,y+dy,color,4)
            add(f'<circle cx="{x}" cy="{y+dy}" r="5.5" fill="{color}"/>')
            text(col,y+6,f"{value:+.4f}",17,500,"end",color)
        text(1145,y+6,f'{100*float(row["d03"]):+.4f}',17,700,"end")
    line(30,440,1150,440,"#AAC1CE")
    passed = sum(float(r["d0"])>0 and float(r["d03"])>0 for r in effects.values())
    text(30,472,f"{passed} of 4 comparisons show both increased risk for the 0.8 m action and a larger increase than for 0.4 m.",17,700)
    text(30,502,"Two selected rooms  ·  One fixed noise draw per room  ·  Offline candidate scores only",16,400,color="#476477")
    return "\n".join(parts+["</g>","</svg>",""])


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        f.write(render())
