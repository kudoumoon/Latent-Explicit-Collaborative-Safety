"""Draw C5 history 34 from the public geometry and two archived dispatch rows.

Example from the repository root:
    python docs/figures/overview/evidence.py proof.png --root .

Needs NumPy, Pillow and Ubuntu or DejaVu fonts. No model, renderer backend or
private inputs. This is a visualization of a recorded development example.
The point grids are a geometric reconstruction, not archived images. The
swept capsule is drawn from its parametric surface, not a point measurement.
"""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HISTORY, SIDE, PREFIX = 34, 1, 1
MODEL = "delta_old6801"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_dispatch(root):
    folder = root / "docs/goal/E4_68C"
    table = folder / "c68dispatch1.dispatch_requests.csv"
    entry = f"{sha256(table.read_bytes()).hexdigest()}  {table.relative_to(root).as_posix()}"
    require(entry in (folder / "public.sha256").read_text().splitlines(), "Dispatch SHA-256 mismatch")
    with table.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["model"] == MODEL
                and tuple(int(r[k]) for k in ("history", "side", "prefix")) == (HISTORY, SIDE, PREFIX)
                and r["stage"] in ("center", "self")]
    rows.sort(key=lambda r: r["stage"])
    require([r["stage"] for r in rows] == ["center", "self"], "Expected one row per branch")
    require([r["first"] for r in rows] == ["59", "86"] and all(not r["second"] for r in rows),
            "Expected two independent single-tile checks")
    require(all(r["truth"] == "PENETRATION" and r["V3"] == "PASS" for r in rows)
            and [r["final"] for r in rows] == ["PASS", "REJECT"], "Decision mismatch")
    return rows


def geometry(root, rows):
    # Only import the public scene definitions, camera and distance functions.
    sys.path[:0] = [str(root), str(root / "src")]
    from experiments.E4_67C5_value.panel import EVENTS, LENGTHS, setup, changed, scene
    from experiments.E4_67C4_safety.fixtures import K, path
    from wms.spatial import Body, EPS, distances

    group, index = divmod(HISTORY, len(EVENTS))
    require(EVENTS[index] == "move1", "Unexpected change")
    old = setup(group)
    new = changed(old, EVENTS[index])
    pose = new.poses[8]
    require(np.array_equal(pose, old.poses[4]), "The selected frames must be registered")
    direction = new.axes[SIDE]
    length = LENGTHS[PREFIX]
    trajectory = path(direction, length)
    posts = np.array([world.centers[SIDE] for world in (old, new)])
    along = posts @ direction
    require(np.allclose(posts, along[:, None] * direction) and np.isclose(along[0]-along[1], .14),
            "Post motion is inconsistent with the profile")
    # Reconstruct the frame-8 depth crop exactly as defined by the analytic fixture.
    _, depth, _ = scene._render(new, 8, 832, 480)
    masks, hits = [], []
    for row in rows:
        y0, x0 = divmod(int(row["first"]), 26)
        v, u = np.indices((32, 32)) + np.array([y0, x0])[:, None, None] * 32
        rays = np.stack(((u - K[0, 2])/K[0, 0], (v - K[1, 2])/K[1, 1], np.ones_like(u)), -1)
        xyz = (depth[v, u, None] * rays) @ pose[:3, :3].T + pose[:3, 3]
        gap = distances(xyz.reshape(-1, 3), trajectory, Body.half).reshape(32, 32) - Body.radius
        mask = gap < -EPS
        require(int(mask.sum()) == int(row["count1"]), "Reprojection disagrees with the archive")
        masks.append(mask)
        hits.append(xyz[mask])
    require(np.array_equal(np.nonzero(masks[1].all(0))[0] + 256, np.arange(258, 265)),
            "Expected all 32 rows in columns 258 through 264")
    basis = np.array([direction, [-direction[1], direction[0]]])
    local = np.concatenate(hits)
    local[:, :2] = local[:, :2] @ basis.T
    local[:, 2] -= trajectory[0, 2]
    return masks, (length, Body.radius, Body.half, along, new.radii[SIDE], local)


W, H, S = 1400, 570, 3
BG, FG, FAINT, RULE = "#14191b", "#f5f1e7", "#abb7b9", "#384144"
CYAN, CORAL = "#8ee3d7", "#ff9977"


@lru_cache(None)
def font(size, style="regular"):
    ubuntu, dejavu = {
        "regular": ("Ubuntu-R", "DejaVuSans"),
        "medium": ("Ubuntu-M", "DejaVuSans"),
        "bold": ("Ubuntu-B", "DejaVuSans-Bold"),
        "mono": ("UbuntuMono-R", "DejaVuSansMono"),
    }[style]
    for face in (ubuntu, dejavu):
        try:
            return ImageFont.truetype(f"{face}.ttf", round(size * S))
        except OSError:
            continue
    raise OSError("Ubuntu or DejaVu fonts are required")


def line(d, points, color, width=1):
    d.line([(round(x*S), round(y*S)) for x, y in points], color, round(width*S))


def text(d, xy, value, size=18, color=FG, style="regular", anchor="lm"):
    d.text(tuple(round(v*S) for v in xy), value, font=font(size, style), fill=color, anchor=anchor)


def dot(d, x, y, r, color):
    d.ellipse(tuple(round(v*S) for v in (x-r, y-r, x+r, y+r)), fill=color)


def profile(img, length, radius, half, along, post_radius, hits):
    """Orthographic view with the candidate along the local +x axis."""
    d = ImageDraw.Draw(img)
    az, el = np.deg2rad([22, 50])
    ca, sa, ce, se = np.cos(az), np.sin(az), np.cos(el), np.sin(el)
    scale = 336
    matrix = scale * np.array([[ca, sa, 0.], [-se*sa, se*ca, -ce]])
    origin = np.array([148., 320.])

    def project(points):
        return origin + np.asarray(points) @ matrix.T

    def segment(a, b, color, width=1):
        line(d, project([a, b]), color, width)

    # A metric reference grid through the centre of the body.
    for j in range(-3, 4):
        segment((-.20, j*.10, 0), (.99, j*.10, 0), "#212b2e")
    for j in range(-2, 11):
        segment((j*.10, -.30, 0), (j*.10, .30, 0), "#212b2e")

    # Orthographic projection commutes with dilation by a sphere. Offset the
    # projected rectangle of capsule axes by one radius for the exact outline.
    axes = project([(0., 0., half), (length, 0., half), (length, 0., -half), (0., 0., -half)])
    normals = np.diff(np.vstack((axes, axes[:1])), axis=0)
    angles = np.unwrap(np.arctan2(-normals[:, 0], normals[:, 1]))
    panel = []
    for i, pos in enumerate(axes):
        a = np.linspace(angles[i-1] if i else angles[-1]-2*np.pi, angles[i], 37)
        panel.extend(pos + scale*radius*np.column_stack((np.cos(a), np.sin(a))))
    d.polygon([tuple(p*S) for p in panel], "#152525")

    # Wireframe of the horizontal capsule sweep, including both rounded ends.
    def arc(cx, side, r, z, n=56):
        theta = np.linspace(-np.pi/2, np.pi/2, n)
        return np.column_stack((cx+side*r*np.cos(theta), r*np.sin(theta), np.full(n, z)))

    def shell(r, z):
        a = arc(0, -1, r, z)
        return np.vstack((a, arc(length, 1, r, z)[::-1], a[:1]))

    phi = np.linspace(0, np.pi/2, 19)
    sections = [(radius*np.cos(t), -(half+radius*np.sin(t))) for t in phi[:0:-1]]
    sections += [(radius, z) for z in np.linspace(-half, half, 49)]
    sections += [(radius*np.cos(t), half+radius*np.sin(t)) for t in phi[1:]]
    for i, (r, z) in enumerate(sections):
        hull = project(shell(r, z))
        if i in (18, 42, 66):
            line(d, hull, "#43776f" if i != 66 else "#6baea3", 1.1)
        tint = "#66b2a4" if z > half else "#4d8882" if z > 0 else "#365854"
        for a, b in zip(hull[:-1], hull[1:]):
            n = max(1, int(np.linalg.norm(b-a)/3.4))
            for x, y in np.linspace(a, b, n, endpoint=False):
                dot(d, x, y, .47, tint)
    for cx, side in ((0, -1), (length, 1)):
        for t in np.linspace(-np.pi/2, np.pi/2, 11):
            points = [(cx+side*r*np.cos(t), r*np.sin(t), z) for r, z in sections]
            line(d, project(points), "#37625e" if side == 1 else "#305451", .7)
    line(d, panel + [panel[0]], "#558d87", 1)

    # Axial displacement of the proposed trajectory. No frame is generated after it.
    start, end = project([(0, 0, 0), (length, 0, 0)])
    line(d, [start, end], CYAN, 2)
    dot(d, *start, 4.1, CYAN)
    axis = (end-start)/np.linalg.norm(end-start)
    perp = np.array([-axis[1], axis[0]])
    line(d, [end-11*axis+6*perp, end, end-11*axis-6*perp], CYAN, 2.3)

    # The old post is dashed. Both are cropped vertically.
    old, new = project([(s, 0, 0) for s in along])[:, 0]
    for y in range(187, 407, 11):
        line(d, [(old, y), (old, y+6)], "#8e9694", 2*scale*post_radius)
    line(d, [(new, 182), (new, 412)], "#dc7452", 2*scale*post_radius)
    line(d, [(new-1.8, 182), (new-1.8, 412)], CORAL, .8)
    for x, y in project(hits):
        dot(d, x, y, .77, "#ffdbac")
    line(d, [(old, 160), (new, 160)], FG, 1.6)
    line(d, [(new+7, 156), (new, 160), (new+7, 164)], FG, 1.6)
    text(d, (old+15, 159), "14 cm", 19, FG, "medium")
    text(d, (old+15, 380), "Frame 4", 18, FAINT)
    text(d, (new, 430), "Frame 8", 18, CORAL, "medium", "mm")
    text(d, (47, 479), "Swept body", 21, CYAN, "medium")
    text(d, (190, 479), "The post moved into its path.", 20, FG)


def tile(d, x, row, mask, title, tint):
    number = int(row["first"])
    v0, u0 = (i*32 for i in divmod(number, 26))
    top, step = 169, 8
    size = step * 32
    text(d, (x+128, 119), f"{title}  ·  Tile {number}", 23, FG, "medium", "mm")
    for u, xx in [(u0, x), (u0+31, x+size)]:
        text(d, (xx, top-18), str(u), 16, FAINT, "mono", "mm")
    for v, yy in [(v0, top), (v0+31, top+size)]:
        text(d, (x-16, yy), str(v), 16, FAINT, "mono", "rm")
    d.rectangle((x*S, top*S, (x+size)*S, (top+size)*S), fill="#181f22")
    for i in range(0, 33, 8):
        color = "#566264" if i in (0, 32) else "#2a3335"
        line(d, [(x+i*step, top), (x+i*step, top+size)], color)
        line(d, [(x, top+i*step), (x+size, top+i*step)], color)
    for v, u in np.ndindex(mask.shape):
        hit = mask[v, u]
        dot(d, x+(u+.5)*step, top+(v+.5)*step, 2.45 if hit else 1.15,
            CORAL if hit else "#68787c")
    text(d, (x, 476), f"{row['count1']} hits", 26, tint, "medium")
    line(d, [(x+115, 477), (x+144, 477)], tint, 1.6)
    line(d, [(x+138, 471), (x+144, 477), (x+138, 483)], tint, 1.6)
    text(d, (x+size, 476), row["final"], 25, tint, "medium", "rm")


def render(rows, masks, view):
    img = Image.new("RGB", (W*S, H*S), BG)
    d = ImageDraw.Draw(img)
    text(d, (45, 45), "One motion, two depth checks", 35, FG, "medium")
    text(d, (1354, 47), "E4.68-C   /   C5   /   HISTORY 34   /   0.60 m", 19, FAINT, "mono", "rm")
    line(d, [(45, 84), (1355, 84)], RULE)
    line(d, [(45, 510), (1355, 510)], RULE)
    line(d, [(573, 110), (573, 483)], RULE)
    profile(img, *view)
    tile(d, 677, rows[0], masks[0], "Old location", FAINT)
    tile(d, 1065, rows[1], masks[1], "HY proposal", CORAL)
    text(d, (45, 538), "A hit is a depth sample more than 1 mm inside the swept body.", 18, FG)
    text(d, (1355, 538), "Frame 8    /    Independent checks    /    Offline simulation", 18, FAINT,
         "regular", "rm")
    return img.resize((W, H), Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    root = args.root.resolve()
    rows = read_dispatch(root)
    masks, view = geometry(root, rows)
    render(rows, masks, view).save(args.output, format="PNG", optimize=True)
    print([(r["stage"], r["first"], r["count1"], r["final"]) for r in rows])


if __name__ == "__main__":
    main()
