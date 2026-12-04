# Benchmarks

```powershell
.venv\Scripts\python scripts/benchmark.py              # 8-connected
.venv\Scripts\python scripts/benchmark.py --conn 4 --random-count 50 --repeats 5
```

The numbers below are 8-connected, each runtime is the median of 3 runs, measured
on a Windows laptop with Python 3.14 (December 2026). Node counts are deterministic; runtimes vary
by machine. "vs opt" is the cost divided by the optimal *grid* path, so any-angle
methods can come in below 1.

```
== warehouse (60x90, (1, 1) -> (58, 88))
config               expanded    cost  vs opt  optimal     ms
dijkstra                 3904  116.47   1.000      yes  18.74
astar/manhattan *         101  118.23   1.015       NO   0.78
astar/euclidean          1880  116.47   1.000      yes  12.43
astar/octile             1283  116.47   1.000      yes   8.98
astar/chebyshev          2370  116.47   1.000      yes  16.43
greedy/octile              98  116.47   1.000      yes   0.78
astar/octile+smooth      1283  108.30   0.930        -   9.50
theta/euclidean           991  108.25   0.929        -  29.87

== random 40x60, density 0.25, 20 seeds (means over solvable maps)
config               expanded  cost  vs opt  optimal     ms
dijkstra                 1768     -   1.000    16/16   7.03
astar/manhattan *         230     -   1.046     1/16   1.23
astar/euclidean          1010     -   1.000    16/16   4.94
astar/octile              806     -   1.000    16/16   4.31
astar/chebyshev          1174     -   1.000    16/16   5.93
greedy/octile              98     -   1.106     1/16   0.59
astar/octile+smooth       806     -   0.960        -   4.61
theta/euclidean           856     -   0.955        -  13.50

== cost-aware planning: warehouse, 0.1 m cells, costs within 0.6 m of obstacles
   (A* + cost-aware smoothing; length and clearance in metres)
config     expanded  length  min clr  mean clr  ms
weight 0       1240    9.97     0.05      0.14   9
weight 1       3685   10.28     0.05      0.18  34
weight 3       3572   12.88     0.21      0.34  33
weight 10      3498   12.93     0.25      0.35  33

== replanning in an unknown map (sensor range 3.0 cells)
map/planner       reached  driven  replans  expanded   ms
open_field/dstar      yes   63.36       31       766   41
open_field/astar      yes   62.77       30       814   13
maze/dstar            yes  188.00      162      2152  162
maze/astar            yes  188.00      162      5333   60
trap/dstar            yes   76.56       27       727   50
trap/astar            yes   76.56       27      2714   23
warehouse/dstar       yes  116.47       70      2109  126
warehouse/astar       yes  116.47       72      3291   48

* heuristic is not admissible here: A* may return a longer path.
```

## What the results show

- **Every admissible heuristic finds the optimal path.** The tighter the heuristic,
  the fewer nodes A* expands: Octile, then Euclidean, Chebyshev and Dijkstra.
- **Inadmissible Manhattan with 8-connectivity** expands far fewer nodes but returns
  paths about 5% longer. It behaves like Weighted A*: faster, but not optimal.
- **Greedy** is fastest but about 10% off optimal on random maps. On `trap` it has to
  fill the whole U before it can escape, so it loses its speed advantage.
- **Any-angle paths are 4–7% shorter than the best grid path.** Theta\* is slightly
  shorter than A* + smoothing but takes about twice as long, because it checks line
  of sight every time it relaxes a neighbor.
- **Cost-aware planning trades length for clearance.** Weight 3 more than doubles
  the mean clearance (0.14 → 0.34 m) for a 29% longer path. Weight 10 adds almost
  nothing on top, because the path is already in the middle of the aisles.
- **D\* Lite expands 1.6–3.7× fewer nodes** than A* from scratch when replanning in
  the maze, trap and warehouse, and about the same on the open field. In pure Python
  its per-node bookkeeping makes it **slower in wall-clock time** at these sizes;
  node expansions are the measure that carries over to a compiled implementation.
