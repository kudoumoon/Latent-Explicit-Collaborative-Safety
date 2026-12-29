"""Original LECS concept animation. Orthographic projection, distances in scene units.
Build with Python 3.10, Pillow 12.3.0, Ubuntu fonts and DejaVu Sans Mono.
All paths, surfaces and contact positions are generated here. No benchmark frames.
"""
import math
from functools import lru_cache
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parent
W, H, S = 1200, 548, 2
MINT = '#5EF1CB'
ICE = '#EDF7FF'
AMBER = '#FFAE66'
LILAC = '#BAB1FF'
MUTED = '#99ACC2'


@lru_cache(maxsize=48)
def font(size, face):
    return ImageFont.truetype({'b': 'Ubuntu-B.ttf', 'r': 'Ubuntu-R.ttf',
                               'm': 'DejaVuSansMono.ttf'}[face], size*S)


def pix(x, y):
    return (round(S*x), round(S*y))


def text(d, x, y, s, size, col=ICE, face='r', anchor='lm'):
    d.text(pix(x, y), s, fill=col, font=font(size, face), anchor=anchor)


def line(d, a, b, col, width=1):
    d.line([pix(*a), pix(*b)], fill=col, width=round(width*S))


def ease(t):
    t = min(1, max(0, t))
    return t*t*(3-2*t)


def gradient(c0, c1, u):
    a, b = (bytes.fromhex(c[1:]) for c in [c0, c1])
    return tuple(round(i+u*(j-i)) for i, j in zip(a, b))


class Room:
    def __init__(self, img, ox):
        self.img = img
        self.d = ImageDraw.Draw(img)
        self.ox = ox

    def at(self, x, y, z=0):
        return pix(self.ox+x*46+y*33, 290-x*18+y*23-z*52)

    def path(self, points, col, w=1):
        self.d.line([self.at(*p) for p in points], fill=col, width=round(w*S), joint='curve')

    def poly(self, pts, col):
        self.d.polygon([self.at(*p) for p in pts], fill=col)

    def dot(self, point, color, r=1.5):
        x, y = self.at(*point)
        self.d.ellipse((x-r*S, y-r*S, x+r*S, y+r*S), color)

    def rect(self, x0, y0, x1, y1, z, col):
        self.poly([(x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z)], col)

    def box(self, x0, y0, x1, y1, z, top, cols):
        self.poly([(x0, y0, z), (x0, y1, z), (x0, y1, top), (x0, y0, top)], cols[0])
        self.poly([(x1, y1, z), (x0, y1, z), (x0, y1, top), (x1, y1, top)], cols[1])
        self.rect(x0, y0, x1, y1, top, cols[2])

    def oval(self, x, y, z, r, col, fill=False, width=1):
        pts = [(x+r*math.cos(t*math.pi/32), y+r*math.sin(t*math.pi/32), z)
               for t in range(65)]
        if fill:
            self.poly(pts, col)
        else:
            self.path(pts, col, width)

    def architecture(self):
        # Front faces are at -x and +y. Back walls stay behind the path.
        self.box(-3.8, -2.8, 3.8, 2.6, -.34, -.19, ['#0F2339','#12243A','#29415C'])
        self.box(-3.8, -2.8, 3.8, 2.6, -.19, -.165, ['#56738E','#355671','#243E5A'])
        self.box(-3.8, -2.8, 3.8, 2.6, -.165, 0, ['#233F58','#172C48','#1A304A'])
        for i in range(15):
            for j in range(11):
                x, y = -3.75+i*.5, -2.78+j*.48
                c = gradient('#243B54', '#385775', .12+.65*(1-abs(y)/3.2))
                self.rect(x,y,x+.479,y+.458,.005,c)
        for i in range(-3,4):
            for j in range(-2,3):
                self.dot((i,j,.01),'#6484A1',1)
        rail = ('#37516C','#4F6882','#A3B8CA')
        self.box(-3.75,-2.77,3.70,-2.57,.01,.105,rail)
        for i in range(5):
            x = -3.74+i*.65
            self.box(x,-2.77,x+.635,-2.57,.11,.94,('#374D68','#4A627D','#9DB1C4'))
            self.rect(x+.07,-2.72,x+.55,-2.61,.95,'#6684A1')
        self.path([(-3.74,-2.56,.77),(-.5,-2.56,.77)],'#94CDE0',1.5)
        for i in range(4):
            x = 1.1+i*.65
            self.box(x,-2.77,x+.63,-2.57,.1,.7,rail)
        self.box(3.58,-2.78,3.78,2.56,0,.15,rail)
        for i in range(3):
            self.box(3.58,-2.74+i*.60,3.78,-2.17+i*.60,.15,.96,rail)
        self.box(3.58,1.08,3.78,2.56,.15,.66,rail)
        self.path([(3.57,1.1,.54),(3.57,2.54,.54)],'#78B3D0',1.5)
        # Inlaid gate track and candidate swept-footprint guides.
        self.rect(-.21,-2.6,.21,1.18,.016,'#162539')
        for x in (-.138,.138):
            self.rect(x,-2.6,x+.027,1.18,.02,'#8096A8')
        for sign in (-1, 1):
            y = sign*.35
            self.path([(-3,y,.04),(3,y,.04)],'#6491A6',.8)
            for t in range(7):
                x = -3+t
                self.path([(x,y),(x,y+sign*.12)],'#82A4B8',1)
        for k in range(3):
            x=1.7+k*.4
            self.box(x,1.84,x+.38,2.5,0,.33,rail)
            self.rect(x+.055,1.9,x+.33,2.44,.34,'#607E99')
        self.path([(-3.76,2.54,.02),(3.64,2.54,.02)],'#7196AC')
        self.path([(-3.76,2.54,.02),(-3.76,-2.72,.02)],'#85A7BD')

    def shutter(self, y, scan, moved):
        a,b=y-1.04,y+1.04
        self.rect(-.28,a+.12,.56,b+.12,.03,'#162B3D')
        for i in range(8):
            s=a+i*.26
            self.box(-.115,s,.115,s+.257,.045,1.63,
                     (gradient('#C46539','#F1944E',i/8),'#894225','#FFCF97'))
            self.path([(-.12,s,.08),(-.12,s,1.6)],'#FFB973',.7)
        self.box(-.14,a-.02,.14,b+.02,.045,.14,('#974E32','#713622','#B35F36'))
        self.box(-.14,a-.02,.14,b+.02,1.57,1.68,('#FAAC64','#DC7944','#FFDCAC'))
        self.path([(-.14,b,.13),(-.14,b,1.58)],'#FFD095',1.6)
        for j in range(9):
            for k in range(7):
                s = a+.12+j*.225
                z = .22+.19*k
                dist = abs(z - scan*1.8)
                col = '#FFF2CF' if dist < .22 else '#FFBB74'
                self.dot((-.15,s,z),col,1.8 if dist < .22 else .95)
        if 0 < scan < 1:
            self.path([(-.15,a,.15+scan*1.39),(-.15,b,.15+scan*1.39)],'#FFF7E4',2.7)
        if moved:
            for i in range(7):
                for j in range(6):
                    self.dot((-.115,-.84+.28*i,.1+.26*j),'#9893D6',1)
            for y0 in (-1.02,1.02):
                self.path([(0,y0,1.22),(0,y0,1.65),(0,y0*.63,1.65)],LILAC,1.3)

    def body(self, x, active):
        # The collision cylinder has radius .34. The wall face is at -.14.
        self.oval(x+.09,.08,.035,.43,'#142C43',True)
        self.oval(x,0,.06,.50,'#54D6C0',width=1.6)
        for base,height,c in [(.06,.12,'#1E9B95'),(.12,.21,MINT),(.21,.74,ICE),
                              (.74,.88,'#214A62'),(.88,.97,'#D9F6FF')]:
            for i in range(25):
                a = .62+i*math.pi/25
                b = .62+(i+1)*math.pi/25
                ring = [(x+.34*math.cos(t), .34*math.sin(t), z)
                        for t,z in ((a,base),(b,base),(b,height),(a,height))]
                self.poly(ring,gradient(c, '#144361',.49*(1-i/24)**2))
        self.oval(x,0,.98,.34,'#F0FFFF',True)
        self.oval(x,0,.99,.22,'#129F9E',True)
        self.poly([(x+.16,0,1),(x-.1,-.13,1),(x-.1,.13,1)],'#E2FFFA')
        if active:
            self.path([(x,0,1.13),(x,0,1.47)],MINT,1.5)
            self.dot((x,0,1.47),MINT,3)

    def scene(self, t, right):
        phase = ease((t-.18)/.22)
        advance = ease((t-.52)/.355)
        shutter = -1.62*phase if right else 0
        wanted = -2.72+5.41*advance
        x = wanted if right else min(wanted, -.48)
        moving = t > .5
        for k in range(17):
            a = -2.67+.31*k
            self.path([(a,0,.075),(a+.18,0,.075)],'#D0E5F2',1.7)
        self.path([(2.3,-.18,.08),(2.8,0,.08),(2.3,.18,.08)],'#F3FAFF',2)
        if moving:
            self.path([(-2.72,0,.09),(x,0,.09)],MINT,4)
        if .08 < t < .55:
            # Rays fan towards the historical site, then sweep the current gate.
            for i in range(-3,4):
                y = i*.28
                col = '#9D91EE' if t < .36 else '#71DCCB'
                self.path([(x,0,.79),(-.15,y,.68)],col,1.1)
            radius = .60+1.4*((t*6)%1)
            self.oval(x,0,.07,radius,'#77BDBA',width=1)
        self.shutter(shutter, ease((t-.33)/.21), right and phase > .82 and t < .69)
        if not right and x == -.48:
            self.path([(-.16,-.54,.15),(-.16,.54,.15)],'#FFE2AC',3)
        self.body(x, moving)


def background():
    im = Image.new('RGB', (S*W, S*H), '#0A1424')
    d = ImageDraw.Draw(im)
    for x in range(0,W,24):
        for y in range(92,452,24):
            d.point(pix(x,y), fill='#31516F')
    # Signature interlocking planes.
    for i,c in enumerate([LILAC,MINT]):
        u=47+i*11
        d.line([pix(u-16,36),pix(u,27),pix(u+16,36),pix(u,45),pix(u-16,36)],c,5,joint='curve')
    text(d,90,36,'LECS',24,ICE,'b')
    line(d,(172,24),(172,49),'#39506A')
    text(d,192,37,'One movement, two outcomes',22,'#D6E4F4','r')
    text(d,W-34,37,'CONCEPT  /  01',15,MUTED,'m','rm')
    line(d,(32,70),(1168,70),'#2B405A')
    line(d,(600,96),(600,440),'#233A50')
    for j,x in enumerate((303,897)):
        text(d,x-253,110,'AB'[j],18,LILAC,'m')
        text(d,x-224,109,['Wall stays','Wall moves aside'][j],25,ICE,'b')
        Room(im,x).architecture()
    line(d,(32,465),(1168,465),'#2B405A')
    return im


def frame(bg, t):
    img=bg.copy()
    for j,x in enumerate((303,897)):
        room = Room(img,x)
        room.scene(t,j)
        name, col = ('In memory',LILAC) if t<.33 else ('Rechecking',ICE)
        if t > .54:
            name,col = (('Clear path',MINT) if j else ('Verified wall',AMBER))
        if t > .79:
            name,col = (('Pass',MINT) if j else ('Contact / stop',AMBER))
        text(room.d,x+252,111,name,19,col,'r','rm')
    d = ImageDraw.Draw(img)
    for i,(label,start) in enumerate(zip(['Observe','Recall','Verify','Respond'],[0.,.16,.33,.54])):
        x=48+i*286
        col = MINT if t >= start else '#8195AC'
        text(d,x,505,'0'+str(i+1),16,col,'m')
        text(d,x+39,504,label,20,ICE if t >= start else MUTED,'b')
        line(d,(x,530),(x+242,530),'#293C54',3)
        u = (t-start)/([.16,.33,.54,.89][i]-start)
        if u>0:
            line(d,(x,530),(x+242*min(1,u),530),col,3)
    return img.resize((W,H), Image.Resampling.LANCZOS)


def main():
    bg=background()
    hero=frame(bg,1)
    hero.save(ROOT/'contact.png', optimize=True)
    if '--still' in sys.argv:
        return
    # One colour table for the entire loop keeps fixed pixels stable and small.
    samples = [frame(bg,t) for t in (0,.22,.47,.73,1)]
    strip = Image.new('RGB',(W,H*len(samples)))
    for i,img in enumerate(samples):
        strip.paste(img,(0,i*H))
    palette = strip.quantize(240, method=Image.Quantize.MEDIANCUT)
    frames = [hero] + [frame(bg,k/112) for k in range(101)]
    frames = [im.quantize(palette=palette,dither=Image.Dither.NONE) for im in frames]
    frames[0].save(ROOT/'contact.gif', save_all=True, append_images=frames[1:],
                   loop=0, duration=[1700]+[60]*101, disposal=1, optimize=True)


if __name__ == '__main__':
    main()
