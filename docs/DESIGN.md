# Design notes

How the library is built, and why. For how to use it, see [GUIDE.md](GUIDE.md).

## Heuristics and admissibility

A* returns an optimal path when the heuristic is **admissible**: it never
overestimates the remaining cost. With a move along k axes costing √k:

| Heuristic | 4 | 8 | 6 (3D) | 18 (3D) | 26 (3D) |
|---|---|---|---|---|---|
| Manhattan | exact | ❌ | exact | ❌ | ❌ |
| Euclidean | ✅ | ✅ | ✅ | ✅ | ✅ |
| Octile | ✅ | exact | ✅ | ✅ | exact |
| Chebyshev | ✅ (loose) | ✅ (loose) | ✅ | ✅ | ✅ |
| Zero (Dijkstra) | ✅ | ✅ | ✅ | ✅ | ✅ |

"Exact" means equal to the true cost on an empty grid, the tightest admissible
bound. Manhattan fails whenever diagonals exist, because it counts a k-axis move as
k > √k. Octile is the exact cost when all diagonals are allowed (8 or 26), so on any
subset of those moves it can only underestimate. The default heuristic is the
tightest admissible one for the connectivity. All of them are also **consistent**,
which is why the search never has to reopen a closed node. Tests check both
properties against true shortest-path costs.

For any-angle paths (Theta\*), only Euclidean is admissible: Octile overestimates a
straight line at a shallow angle. On a cost-aware grid every move costs at least its
length, so every heuristic above stays admissible.

## The search engine

- **One engine, several algorithms.** `best_first_search` takes a priority function
  `f(g, h)`: A* uses `g + w·h`, Dijkstra `g`, Greedy `h`. Weighted A* is the `weight`
  parameter.
- **Generic over the cell type.** The engine only needs a `SearchSpace`:
  `in_bounds`, `is_free` and `neighbors`. `OccupancyGrid` (2D) and `VoxelGrid` (3D)
  both provide it, and the cell type is a type parameter, so planning on a 2D grid
  returns a `SearchResult` of 2D cells (checked by mypy).
- **Heap entries are `(f, h, counter, cell)`.**
  - On ties in `f`, the cell with lower `h` (nearer the goal) goes first; on an empty
    grid this makes A* expand only the cells on the path.
  - The `counter` gives deterministic first-in, first-out order, so cells are never
    compared directly.
  - `f` is rounded on the heap only. Otherwise √2 floating-point noise would make
    "equal" `f` values differ and defeat the tie-breaking.
- **Lazy deletion instead of decrease-key.** `heapq` cannot change an entry's
  priority, so a better route pushes a new entry, and stale entries are skipped when
  popped.

## Grids, obstacles and costs

- **No corner-cutting.** A diagonal move needs both cells beside it to be free, so a
  robot with real width never clips an obstacle's corner. In 3D, a multi-axis move
  needs every partial step to be free.
- **Grids are immutable** and carry `resolution` and `origin` for world coordinates
  (as in ROS). D\* Lite keeps its own mutable copy, but shares the move rule
  (`free_neighbors`), so the corner-cutting logic lives in exactly one place.
- **Inflation** treats obstacles as whole squares and the robot as a disk, and blocks
  a cell when the disk centred there would overlap an obstacle. It is a binary
  dilation in numpy, with no scipy dependency.
- **Costs live in the grid.** Entering a cell costs `length × (1 + weight × cost)`,
  applied in `neighbors()`, so the planners needed no changes.
- **Smoothing** uses an exact integer line traversal; a line passing exactly through
  a corner checks both side cells. On a cost-aware grid a shortcut is only taken if
  it costs no more than the stretch it replaces, measured the same way on both sides,
  so smoothing can never raise the weighted cost. `smooth_path` validates the path
  against the grid it is given, so a path from another map (say, the plain grid while
  smoothing against the inflated one) raises instead of producing blocked segments.
- **Preprocessing stays outside the planners.** `downsample` builds a conservative
  coarse grid: a coarse cell is blocked if any cell it covers is, costs take the
  maximum, and `origin` is kept while `resolution` is scaled, so coarse indices still
  describe the same world area. `nearest_free` walks the grid breadth-first and
  returns the free cell with the smallest straight-line distance to the start,
  breaking ties by cell order. Both are plain functions on an `OccupancyGrid`; the
  search engine does not know about them.

## D* Lite

- **It searches backward from the goal.** The goal never moves, so the search tree
  stays valid as the robot drives. A key modifier `km` absorbs the robot's movement,
  so the priority queue never has to be re-sorted.
- **Optimized updates.** When a cell gets cheaper, its neighbors' `rhs` are updated
  in O(1); only cells whose cost depended on a cell that got *more expensive* are
  recomputed from scratch.
- **Keys are rounded.** With √2 step costs, summing in different orders could make a
  cell on the route sort one ulp *after* the start, leaving it unsettled. A stress
  test on large open maps caught this: without rounding, 27 of 300 random
  sequences crashed or returned a wrong cost.

## Testing strategy

- **Property tests against independent references.** A* is compared with Dijkstra
  and with a separate reference Dijkstra in `tests/conftest.py` on many seeded random
  maps, in 2D, 3D and with costs. Inflation, distances and the line traversal are
  compared with brute-force versions written straight from their definitions.
- **Mutation checks.** For the subtle parts (corner rules, D\* Lite repairs, cost
  handling), the code was deliberately broken to confirm the tests fail.
- **Docs are tests.** Every Python example in the README and in `docs/` is run by
  `tests/test_docs.py`.
- **ROS and Nav2 in containers.** CI runs the ROS tests in the official `ros:jazzy`
  image against real message types, and a real Nav2 `planner_server` with the
  plugin, because neither can run on the development machine.
