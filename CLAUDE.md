# CLAUDE.md — gridplan

A* path-planning library for 2D occupancy grids (robotics), plus baselines, map loaders,
visualizer and benchmark. Owner is a Robotics & AI student: favour clarity and explain
design decisions over cleverness.

## Commands (run from repo root; Windows paths)

```powershell
python -m venv .venv                              # once
.venv\Scripts\python -m pip install -e ".[dev]"   # once / after dep changes
.venv\Scripts\python -m pytest                    # tests
.venv\Scripts\python -m ruff check .              # lint
.venv\Scripts\python -m ruff format .             # format (use --check in CI)
```

## Conventions

- `src/` layout; package is `gridplan`. Python >=3.11, deps limited to numpy + matplotlib.
- Coordinates are `(row, col)` tuples (`Cell`), matching numpy indexing. Never `(x, y)`.
- `OccupancyGrid.occupied` is a bool array, `True` = obstacle.
- Type hints on every function; Google-style docstrings (ruff `D` rules enforce this in `src/`).
- Small, focused functions. One generic search engine; algorithms differ only by priority.
- Planners return a `SearchResult`; a start/goal inside an obstacle is a status, out of
  bounds raises `ValueError`.
- Randomness always takes an explicit `seed` (`np.random.default_rng(seed)`).
- Tests in `tests/`, pytest only (no hypothesis); property tests parametrize over seeds.
- Every milestone: tests + ruff clean, then a commit with a conventional message
  (`feat:`, `fix:`, `chore:`, `docs:`, `test:`).
