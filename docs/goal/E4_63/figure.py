"""Plot paired false alarms without pooling repeated layouts into error bars."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
data = json.loads((root/"data/summary.json").read_text())
rows = data["sides"]["FREE"]
n = rows["n"]
out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 382" role="img">',
       '<title>False alarms on paired free actions by direction</title>',
       '<rect width="980" height="382" fill="#f9fafc"/>',
       '<g font-family="Arial, sans-serif" font-size="17" fill="#172d44">']


def label(x, y, text, size=16, color="#172d44", bold=400):
    out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
               f'font-weight="{bold}">{text}</text>')


label(30, 38, "E4.63   /   False alarms on matched free actions", 23, bold=700)
label(30, 67, f"C1   ·   {n:,} pairs per readout   ·   Six-fold mean risk ≥ 0.5   ·   Online actions not executed", 16)
colors = {"10": "#aa4330", "01": "#7558b4", "11": "#345778", "00": "#d7e4ea"}
for i, (key, name) in enumerate(zip(colors, ["Only side 0", "Only side 1", "Both", "Neither"])):
    x = 32+i*185
    out.append(f'<rect x="{x}" y="90" width="14" height="14" fill="{colors[key]}"/>')
    label(x+23, 103, name, 15)
for i, (k, name) in enumerate([("AV", "AV"), ("Context", "Context"), ("plain", "Zero local"),
                                ("shift", "Shifted Value"), ("other", "Other side")]):
    y = 127+43*i
    label(30, y+21, name, 16, bold=600)
    x = 169
    assert sum(rows[k].values()) == n
    for key, color in colors.items():
        total = rows[k].get(key, 0)
        width = 777*total/n
        if width:
            out.append(f'<rect x="{x}" y="{y}" width="{width}" height="30" fill="{color}"/>')
            label(x+width/2-4.3*len(str(total)), y+21, str(total), 15,
                  "#162d44" if key == "00" else "#ffffff", 600)
        x += width
label(30, 364, "No pair alarmed only on side 1. Turn direction and visibility remain confounded.", 16)
out.append("</g></svg>")
(root/"paired.svg").write_text("\n".join(out)+"\n")
