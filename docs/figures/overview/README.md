# LECS · Overview figures

[中文首页](../../../README.md) · [English](../../../README.en.md) · [Code guide](../../START_HERE.md)

| Figure | Source | Scope |
|---|---|---|
| [Animation](contact.gif) · [static frame](contact.png) | [render.py](render.py) | Scripted concept. One forward command, a static or retracting panel, and a cylindrical body. |
| [System](system.svg) | Editable SVG | Division of responsibilities and feedback paths. The coordinator retains final authority. |
| [Reader](reader.svg) | Editable SVG | [E4.68-G early reader](../../../experiments/E4_68G_relations/model.py), including training-only supervision. |

The opening scene uses an orthographic projection. A body of radius 0.34 stops when its center reaches −0.48 against the wall face at −0.14. In the other scene the panel slides out of the swept path before movement. Distances use illustration units. The two scenes illustrate the intended interaction, without executing the model or simulator.

To regenerate the animation in a separate checkout, use Python 3.10, Pillow 12.3.0 and system fonts Ubuntu Regular, Ubuntu Bold and DejaVu Sans Mono. From the repository root run the following commands.

```bash
python3 -m venv .venv-art
.venv-art/bin/python -m pip install Pillow==12.3.0
.venv-art/bin/python docs/figures/overview/render.py
```

This writes the GIF and PNG beside the script. The SVGs are self-contained and require no build step. For a data-derived figure see [the F3 drawer trajectories](../../goal/E4_68E_data/sample07.png) and the [underlying analysis](../../goal/E4_68E_data/README.md).
