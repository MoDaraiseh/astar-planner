# gridplan

A* path planning on 2D occupancy grids for robotics (mobile robots, rovers), with
Dijkstra and Greedy Best-First baselines, map loaders, a matplotlib visualizer and a
benchmark.

> Work in progress — built milestone by milestone. Full usage docs arrive in M5.

## Setup (Windows, PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

On Linux/macOS use `.venv/bin/python` instead of `.venv\Scripts\python`.

## Run tests and lint

```powershell
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ruff check .
.venv\Scripts\python -m ruff format --check .
```
