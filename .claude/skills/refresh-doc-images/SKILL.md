---
name: refresh-doc-images
description: Regenerate the figures in docs/images/ with the exact commands that produced them. Use after a visualizer or algorithm change that alters how plots look, or when asked to update the README/docs images.
---

# Refresh the documentation images

Run from the repo root with `--no-show` (headless). Each image comes from one
command; keep them in sync with the captions in README.md and docs/GUIDE.md.

| Image | Command |
|---|---|
| `open_field_astar.png` | `python scripts/demo.py --map maps/open_field.txt --save docs/images/open_field_astar.png --no-show` |
| `trap_greedy.png` | `python scripts/demo.py --map maps/trap.txt --algo greedy --save docs/images/trap_greedy.png --no-show` |
| `warehouse_inflated.png` | `python scripts/demo.py --map maps/warehouse.png --resolution 0.1 --robot-radius 0.25 --save docs/images/warehouse_inflated.png --no-show` |
| `open_field_smoothed.png` | `python scripts/demo.py --map maps/open_field.txt --smooth --save docs/images/open_field_smoothed.png --no-show` |
| `warehouse_theta.png` | `python scripts/demo.py --map maps/warehouse.png --algo theta --save docs/images/warehouse_theta.png --no-show` |
| `warehouse_costs.png` | `python scripts/demo.py --map maps/warehouse.png --resolution 0.1 --start 5,5 --goal 54,84 --cost-weight 3 --smooth --save docs/images/warehouse_costs.png --no-show` |
| `trap_dstar.png` | `python scripts/replan_demo.py --map maps/trap.txt --save docs/images/trap_dstar.png --no-show` |
| `voxels_astar.png` | `python scripts/demo3d.py --save docs/images/voxels_astar.png --no-show` |

After regenerating, open each changed image and check it: labels must not collide,
the legend must fit, and the caption's claims (route taken, numbers in the title)
must still hold. Colors come from `COLORS` in `viz.py` and were validated for
color-vision deficiency; re-validate before changing them.
