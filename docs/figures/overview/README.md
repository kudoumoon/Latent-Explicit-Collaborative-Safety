# LECS · How to read the figures

[中文首页](../../../README.md) · [English](../../../README.en.md) · [Code guide](../../START_HERE.md)

## One view, three outcomes

[Animation](drawer.webp) · [Final frame](drawer.png) · [Joint schedule and gap table](../../goal/E4_68E_data/figure.py) · [Study](../../goal/E4_68E_data/README.md) · [Audit](../../goal/E4_68E_data/audit.md)

The opening film reconstructs SafeMoveBench F3 training group 07, dispatch 0. The three panels share one fixed camera and one set of 49 drawer positions. The room, materials and lighting are original Blender artwork. The experiment supplies the joint motion and the numerical outcomes. The visualization contains no original dataset pixels, HY predictions or executed user motion.

- **History.** The film shows the last second before the decision. The solid curves trace drawer extension. At time zero all three branches use the same render, with the drawer 23.5 cm open. The original trial independently recorded identical final RGB and depth.
- **Simulation.** Dashed curves show the next second of the simulator schedule used for scoring. The model had no access to those future states. Playback is slowed and pauses at the decision and result.
- **Full path.** For the original movement of about 1.02 m the captions report the upper endpoints of the minimum signed gap intervals, rounded to 0.1 cm. A negative gap indicates penetration here. These are full-path values, independent of the illustration geometry.

| Joint motion | Extension at −1 s | At decision | At +1 s | Minimum gap, upper bound |
|---|---:|---:|---:|---:|
| Closing | 47.0 cm | 23.5 cm | 0 cm | +322.9147 mm |
| Stationary | 23.5 cm | 23.5 cm | 23.5 cm | +170.0 mm |
| Opening | 0 cm | 23.5 cm | 47.0 cm | −65.0 mm |

## One check per branch

[Depth figure](evidence.png) · [Dispatch ledger](../../goal/E4_68C/c68dispatch1.dispatch_requests.csv) · [C5 study](../../goal/E4_68C/README.md) · [Geometry](../../../experiments/E4_67C5_value/panel.py)

This independent controlled example uses model `delta_old6801`, history 34, side 1, prefix 1. V3 allowed the 0.60 m candidate. The risk score was 0.232. Each branch checked one tile of frame 8, with no second query.

| Branch | Columns | Rows | Samples over 1 mm inside the swept body | Decision |
|---|---|---|---:|---|
| Center, tile 59 | 224–255 | 64–95 | 0 | PASS, a false permission |
| Independent nomination, tile 86 | 256–287 | 96–127 | 224 | REJECT |

The left view plots the parametric swept body and a post displaced by 14 cm. The right grids reconstruct the analytic camera and depth samples from the public scene. The archived rows supply the counts and decisions. The script verifies the ledger checksum and both counts before drawing. All 32 rows in columns 258–264 meet the penetration criterion. This is an offline comparison of two first checks.

## Rebuild in a separate directory

Use Python 3.11 on Linux with Ubuntu fonts and Blender's runtime libraries, including libSM and libICE. The artwork has its own dependencies. No training data, weights, GPU or remote connection are needed after installation. Run from the repository root.

```bash
art=$(mktemp -d)
python3.11 -m venv "$art/env"
py="$art/env/bin/python"
"$py" -m pip install bpy==4.3.0 numpy==1.26.4 Pillow==11.3.0 imageio-ffmpeg==0.8.2
src=docs/figures/overview
"$py" "$src/kitchen.py" "$art/frames" $(seq 0 48)
"$py" "$src/film.py" "$art/frames" "$art" --mp4 "$art/drawer.mp4"
"$py" -B "$src/evidence.py" "$art/evidence.png"
```

[Kitchen](kitchen.py) renders the opening schedule at 24 samples per simulated second with Cycles on CPU. [Film](film.py) verifies the archived schedule script, uses reversed indices for closing, and writes an animated WebP, a PNG and optionally an MP4. [Evidence](evidence.py) only needs NumPy, Pillow and the repository's public scene code. Font rasterization and render denoising can vary across systems.

[System](system.svg) and [reader](reader.svg) are self-contained editable vector diagrams. The [earlier concept animation](concept/contact.gif), [still](concept/contact.png) and [source](concept/render.py) are retained separately as design history.
