"""gridplan: path planning on occupancy grids for robotics."""

from importlib.metadata import PackageNotFoundError, version

from gridplan.dstar_lite import DStarLite, NavigationResult, navigate
from gridplan.grid import Cell, Connectivity, OccupancyGrid
from gridplan.grid3d import VoxelGrid, random_voxel_grid
from gridplan.heuristics import HEURISTICS, default_heuristic, is_admissible
from gridplan.inflation import inflate
from gridplan.preprocess import downsample, nearest_free
from gridplan.search import (
    Planner,
    SearchResult,
    SearchStatus,
    SearchTrace,
    astar,
    best_first_search,
    dijkstra,
    greedy_best_first,
    path_cost,
)
from gridplan.smoothing import line_of_sight, smooth_path
from gridplan.theta_star import theta_star

try:
    __version__ = version("gridplan")  # single source of truth: pyproject.toml
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0.0.0"

__all__ = [
    "HEURISTICS",
    "Cell",
    "Connectivity",
    "DStarLite",
    "NavigationResult",
    "OccupancyGrid",
    "Planner",
    "SearchResult",
    "SearchStatus",
    "SearchTrace",
    "VoxelGrid",
    "__version__",
    "astar",
    "best_first_search",
    "default_heuristic",
    "dijkstra",
    "downsample",
    "greedy_best_first",
    "inflate",
    "is_admissible",
    "line_of_sight",
    "nearest_free",
    "path_cost",
    "random_voxel_grid",
    "navigate",
    "smooth_path",
    "theta_star",
]
