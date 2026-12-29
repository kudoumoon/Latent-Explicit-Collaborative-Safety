"""Compose the three branches of the F3/07 replay from the same 49 renders."""
import argparse
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


# See docs/goal/E4_68E_data/figure.py lines 37–41 and 55. Dispatch 0 only.
SCHEDULE_SHA = "edd1597347b0bc3ac2128e6e3c2419e45947ed8769dcd2b1dcdd1b5588fd53d5"
GAP_HI_MM = (322.9147, 170., -65.)
NAMES = ("Closing", "Stationary", "Opening")
PAPER, MINT, SALMON, INK = "#fff8ea", "#98f1d7", "#ff9c77", "#101518"
W, H, GUTTER = 560, 630, 4
WIDTH, HEIGHT = W*3+2*GUTTER, H+70


@lru_cache(None)
def font(style, size):
    return ImageFont.truetype(f"Ubuntu{style}.ttf", size)


def text(d, pos, words, size, style="-R", color=PAPER, anchor="lm"):
    d.text(pos, words, fill=color, font=font(style, size), anchor=anchor)


def tick(d, x, y, radius, color):
    d.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color)


@lru_cache(None)
def shade():
    grad = Image.new("RGBA", (W, H))
    d = ImageDraw.Draw(grad)
    for y in range(350, H):
        u = (y-350) / (H-351)
        alpha = int(255 * u*u*(3-2*u))
        d.line((0, y, W, y), (16, 21, 24, alpha))
    return grad


def frame(folder, t, result=False):
    """t counts 24 Hz ticks since the common decision. Positive t is scoring only."""
    if not -24 <= t <= 24 or (result and t != 24):
        raise ValueError(t)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), INK)
    d = ImageDraw.Draw(canvas)
    for j, i in enumerate((24-t, 24, 24+t)):
        x = j*(W+GUTTER)
        with Image.open(folder/f"{i:02}.png") as panel:
            if panel.size != (W, H):
                raise ValueError(panel.size)
            canvas.paste(panel, (x, 0))
        canvas.paste(shade(), (x, 0), shade())
        text(d, (x+38, 518), NAMES[j], 44, "-M")
        if result:
            cm = GAP_HI_MM[j]/10
            outcome = f"{abs(cm):.1f} cm " + ("clearance" if cm > 0 else "penetration")
            text(d, (x+39, 577), outcome, 34, "-M", MINT if cm > 0 else SALMON)
        else:
            u = i/48
            extension = 47*u*u*(3-2*u)
            text(d, (x+39, 577), f"{extension:.1f} cm open", 33)
        # A miniature trace retains the direction of travel at the shared view.
        def trace(k):
            u = (24 + k*(j-1))/48
            return (x+447+k*3, round(581-68*u*u*(3-2*u)))

        d.line((x+447, 505, x+447, 589), "#9a948e", 2)
        d.line((x+375, 581, x+519, 581), "#736f6a", 1)
        hue = (MINT if j != 2 else SALMON) if result else PAPER
        d.line([trace(k) for k in range(-24, min(t, 0)+1)], fill=hue, width=4)
        for k in range(0, t, 4):
            d.line((trace(k), trace(min(t, k+2))), fill=hue, width=4)
        tick(d, *trace(t), 7, hue)
    # Time axis switches from observed history to a hypothetical continuation.
    left, right, y = 474, WIDTH-207, H+23
    mid = (left+right)//2
    label = ("Full path · min. gap" if result else "History" if t < 0 else
             "Same view" if t == 0 else "Simulation")
    text(d, (39, y), label, 30, "-M")
    time = ("1.02 m" if result else "0.00 s" if not t else f"{t/24:+.2f} s")
    text(d, (WIDTH-36, y), time, 33, "Mono-R", anchor="rm")
    d.line((left, y, mid, y), "#677174", 3)
    for a in range(mid, right, 16):
        d.line((a, y, min(a+8, right), y), "#677174", 3)
    playhead = mid + round((mid-left)*t/24)
    d.line((left, y, min(mid, playhead), y), PAPER, 3)
    if t > 0:
        for a in range(mid, playhead, 16):
            d.line((a, y, min(a+8, playhead), y), PAPER, 3)
    d.line((mid, y-12, mid, y+12), "#f7eee1", 2)
    tick(d, playhead, y, 8, MINT if t <= 0 else "#ffc38e")
    return canvas


def export_mp4(path, frames, durations):
    import imageio_ffmpeg

    fps = 30
    stream = imageio_ffmpeg.write_frames(
        str(path), (WIDTH, HEIGHT), fps=fps, codec="libx264", quality=None,
        macro_block_size=1, output_params=["-crf", "15", "-movflags", "+faststart"],
    )
    stream.send(None)
    elapsed = written = 0
    try:
        for image, duration in zip(frames, durations, strict=True):
            elapsed += duration
            pixels = image.tobytes()
            while written < round(elapsed*fps/1000):
                stream.send(pixels)
                written += 1
    finally:
        stream.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("frames", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--mp4", type=Path)
    parser.add_argument("--source", type=Path,
                        default=Path("docs/goal/E4_68E_data/figure.py"))
    args = parser.parse_args()
    if sha256(args.source.read_bytes()).hexdigest() != SCHEDULE_SHA:
        raise ValueError("Recheck the schedule and dispatch 0 before rendering")
    args.out.mkdir(exist_ok=True, parents=True)
    frames = [frame(args.frames, t) for t in range(-24, 25)]
    frames.append(frame(args.frames, 24, result=True))
    durations = [740]+[90]*23+[1520]+[90]*23+[410, 2650]
    if args.mp4:
        export_mp4(args.mp4, frames, durations)
    frames[0].save(args.out/"drawer.webp", save_all=True, append_images=frames[1:],
                   loop=0, duration=durations, method=5, quality=89)
    frames[-1].save(args.out/"drawer.png", optimize=True)
