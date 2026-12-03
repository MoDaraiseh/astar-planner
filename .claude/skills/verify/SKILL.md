---
name: verify
description: Run the full local validation for gridplan (ruff, mypy, quick and full pytest, doc examples) and report the results. Use after any code or docs change in this repo, before committing, or when asked to check, validate or test the project.
---

# Verify a change

Run from the repo root, in this order, and stop to fix the first failure before
moving on. Use `.venv/Scripts/python` on Windows, `.venv/bin/python` elsewhere.

1. Lint and format: `python -m ruff check .` then `python -m ruff format --check .`
   (`ruff format .` and `ruff check --fix .` fix most issues).
2. Types: `python -m mypy` (configured in pyproject.toml; checks `src/`).
3. Quick tests: `python -m pytest -m "not slow"` (about 45 s).
4. Full tests: `python -m pytest` (about 2 min; adds the script/subprocess tests).
   If docs changed, `tests/test_docs.py` runs every Python example in README.md and
   docs/*.md, checks `print(...)  # expected` comments against real output, and
   checks relative links. A failure there means the docs are stale, not flaky.

Report: each command, pass/fail, and for failures the first error with its file and
line. Say plainly when everything passed.

## What this cannot check locally

ROS 2 and Nav2 are not installed on the development machine. `tests/test_ros.py`
runs with stand-in messages, and its end-to-end test is skipped. Changes to
`src/gridplan/ros.py`, `ros_node.py` or `ros2/` are only verified by the CI `ros2`
and `nav2` jobs; use the `ros-nav2-change` skill for those.

## Optional

- Coverage: `python -m pytest --cov=gridplan --cov-report=term-missing`. The rclpy
  node class is only covered in CI, so about 95% is the expected local figure.
- After pushing: `gh run watch $(gh run list --workflow ci.yml --limit 1 --json databaseId -q '.[0].databaseId') --exit-status`.
