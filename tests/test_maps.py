from pathlib import Path

import matplotlib.image as mpimg
import numpy as np
import pytest

from conftest import reference_costs
from gridplan.grid import Connectivity, OccupancyGrid
from gridplan.maps import (
    GridMap,
    image_to_gray,
    load_ascii,
    load_png,
    parse_ascii,
    random_grid,
    random_maze,
    save_ascii,
    save_png,
    to_ascii,
)
from gridplan.search import astar

MAPS_DIR = Path(__file__).resolve().parents[1] / "maps"

SAMPLE = "S..#\n.#..\n...G\n"


# --- ASCII ------------------------------------------------------------------


def test_parse_ascii():
    grid_map = parse_ascii(SAMPLE)
    assert grid_map.grid.shape == (3, 4)
    assert grid_map.start == (0, 0)
    assert grid_map.goal == (2, 3)
    assert grid_map.grid.occupied.sum() == 2
    assert grid_map.grid.occupied[0, 3]  # "#" at row 0, col 3
    assert grid_map.grid.occupied[1, 1]
    assert not grid_map.grid.occupied[0, 1]
    assert grid_map.grid.is_free(grid_map.start)
    assert grid_map.grid.is_free(grid_map.goal)


def test_markers_are_optional():
    grid_map = parse_ascii("..\n.#\n")
    assert grid_map.start is None
    assert grid_map.goal is None


def test_surrounding_blank_lines_ignored():
    assert parse_ascii("\n\n" + SAMPLE + "\n\n").grid.shape == (3, 4)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("...\n..\n", "row 1 has length 2"),
        ("..x\n", r"unknown character 'x' at \(row, col\) \(0, 2\)"),
        ("S.S\n", "more than one 'S'"),
        ("G\nG\n", "more than one 'G'"),
    ],
)
def test_parse_ascii_errors(text, message):
    with pytest.raises(ValueError, match=message):
        parse_ascii(text)


def test_ascii_round_trip(tmp_path):
    path = tmp_path / "map.txt"
    save_ascii(parse_ascii(SAMPLE), path)
    assert path.read_text(encoding="utf-8") == SAMPLE
    assert to_ascii(load_ascii(path)) == SAMPLE


# --- PNG --------------------------------------------------------------------


def test_png_round_trip(tmp_path):
    grid = random_grid((12, 17), density=0.3, seed=1)
    path = tmp_path / "map.png"
    save_png(grid, path)
    loaded = load_png(path)
    np.testing.assert_array_equal(loaded.occupied, grid.occupied)


def test_png_threshold(tmp_path):
    levels = np.array([[0.0, 0.3, 0.6, 1.0]])
    path = tmp_path / "gray.png"
    mpimg.imsave(path, levels, cmap="gray", vmin=0, vmax=1)
    assert load_png(path, threshold=0.5).occupied.tolist() == [[True, True, False, False]]
    assert load_png(path, threshold=0.2).occupied.tolist() == [[True, False, False, False]]


def test_png_stores_resolution(tmp_path):
    path = tmp_path / "map.png"
    save_png(OccupancyGrid.empty(2, 2), path)
    assert load_png(path, resolution=0.05).resolution == 0.05


def test_png_rejects_bad_threshold(tmp_path):
    with pytest.raises(ValueError, match="threshold"):
        load_png(tmp_path / "unused.png", threshold=2.0)


def test_image_to_gray_handles_formats():
    black, white = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
    rgb = np.array([[black, white]])
    np.testing.assert_allclose(image_to_gray(rgb), [[0.0, 1.0]])

    uint8 = np.array([[0, 255]], dtype=np.uint8)
    np.testing.assert_allclose(image_to_gray(uint8), [[0.0, 1.0]])

    # Fully transparent black is composited over white, so it reads as free.
    rgba = np.array([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]]])
    np.testing.assert_allclose(image_to_gray(rgba), [[0.0, 1.0]])

    with pytest.raises(ValueError, match="unsupported"):
        image_to_gray(np.zeros((2, 2, 2)))


# --- random generators ------------------------------------------------------


def test_random_grid_is_reproducible():
    a = random_grid((20, 20), 0.3, seed=42)
    b = random_grid((20, 20), 0.3, seed=42)
    c = random_grid((20, 20), 0.3, seed=43)
    np.testing.assert_array_equal(a.occupied, b.occupied)
    assert not np.array_equal(a.occupied, c.occupied)


def test_random_grid_density():
    grid = random_grid((200, 200), 0.25, seed=0)
    assert grid.occupied.mean() == pytest.approx(0.25, abs=0.01)


def test_random_grid_keep_free():
    grid = random_grid((10, 10), 1.0, seed=0, keep_free=[(0, 0), (9, 9)])
    assert grid.is_free((0, 0))
    assert grid.is_free((9, 9))
    assert grid.occupied.sum() == 98


@pytest.mark.parametrize("density", [-0.1, 1.5])
def test_random_grid_rejects_bad_density(density):
    with pytest.raises(ValueError, match="density"):
        random_grid((5, 5), density, seed=0)


@pytest.mark.parametrize("seed", range(5))
def test_maze_is_perfect(seed):
    grid = random_maze(15, 21, seed)
    free_cells = int((~grid.occupied).sum())
    reachable = reference_costs(grid, (1, 1), Connectivity.FOUR)
    assert len(reachable) == free_cells  # every free cell is connected
    # A tree on the room cells: edges (free wall cells) = rooms - 1.
    rooms = 7 * 10
    assert free_cells - rooms == rooms - 1


def test_maze_is_reproducible():
    np.testing.assert_array_equal(random_maze(9, 9, 1).occupied, random_maze(9, 9, 1).occupied)


@pytest.mark.parametrize(("rows", "cols"), [(4, 5), (5, 4), (1, 5)])
def test_maze_rejects_bad_size(rows, cols):
    with pytest.raises(ValueError, match="odd"):
        random_maze(rows, cols, seed=0)


# --- sample maps ------------------------------------------------------------


@pytest.mark.parametrize("name", ["open_field.txt", "maze.txt", "trap.txt"])
def test_sample_ascii_maps_are_solvable(name):
    grid_map: GridMap = load_ascii(MAPS_DIR / name)
    assert grid_map.start is not None and grid_map.goal is not None
    assert astar(grid_map.grid, grid_map.start, grid_map.goal).success


def test_sample_png_map_is_solvable():
    grid = load_png(MAPS_DIR / "warehouse.png")
    assert grid.shape == (60, 90)
    rows, cols = grid.shape
    assert astar(grid, (1, 1), (rows - 2, cols - 2)).success


# --- input robustness ---------------------------------------------------------


def test_parse_ascii_accepts_crlf_text():
    assert parse_ascii("\r\n" + SAMPLE.replace("\n", "\r\n") + "\r\n").grid.shape == (3, 4)


def test_load_ascii_accepts_a_utf8_bom(tmp_path):
    path = tmp_path / "map.txt"
    path.write_bytes(b"\xef\xbb\xbf" + SAMPLE.encode())
    assert load_ascii(path).grid.shape == (3, 4)


def test_image_to_gray_scales_16_bit_images():
    gray = image_to_gray(np.array([[0, 32768, 65535]], dtype=np.uint16))
    np.testing.assert_allclose(gray, [[0.0, 32768 / 65535, 1.0]])


def test_image_to_gray_never_exceeds_one():
    assert image_to_gray(np.full((1, 1, 3), 1.0)).max() == pytest.approx(1.0)


def test_to_ascii_rejects_markers_it_cannot_render():
    grid = OccupancyGrid.from_array([[False, True]])
    with pytest.raises(ValueError, match="obstacle"):
        to_ascii(GridMap(grid, (0, 1)))
    with pytest.raises(ValueError, match="outside"):
        to_ascii(GridMap(grid, (0, -1)))
    with pytest.raises(ValueError, match="same cell"):
        to_ascii(GridMap(grid, (0, 0), (0, 0)))


@pytest.mark.parametrize("keep_free", [[(-1, 0)], [(0, 5)], [(0, 0, 0)]])
def test_random_grid_rejects_bad_keep_free_cells(keep_free):
    with pytest.raises(ValueError, match="keep_free"):
        random_grid((5, 5), 0.5, seed=0, keep_free=keep_free)
