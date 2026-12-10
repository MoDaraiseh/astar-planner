---
name: release
description: Cut a gridplan release (PyPI name astar-planner): bump the version in pyproject.toml, date the CHANGELOG, verify, and push a vX.Y.Z tag that .github/workflows/release.yml builds and publishes. Use only when the user asks for a release.
---

# Cut a release

The version lives only in `pyproject.toml` (`__version__` reads package metadata). Pushing a tag
`vX.Y.Z` runs `.github/workflows/release.yml`: it builds the wheel and sdist, fails if the tag
doesn't match the pyproject version, checks the wheel installs and imports, attaches both to the
GitHub Release, and publishes to PyPI only if the `PUBLISH_TO_PYPI` repository variable is
`true` (Trusted Publishing; setup steps are in the workflow's header comment).

1. Pick the version with the user (semver: fix → patch, feature → minor; breaking API before
   1.0 → minor, and say so in the CHANGELOG).
2. `pyproject.toml`: set `version = "X.Y.Z"`.
3. `CHANGELOG.md`: rename `## Unreleased` to `## X.Y.Z (YYYY-MM-DD)` with today's date, and make
   sure each notable change since the last tag is there (`git log vPREV..HEAD --oneline`). Any
   number quoted must come from a real run (`refresh-benchmarks`).
4. Run the `verify` skill in full, then check the build locally:
   ```bash
   python -m pip install build
   python -m build
   python -m venv out/check && out/check/bin/pip install dist/*.whl
   out/check/bin/python -c "import gridplan; print(gridplan.__version__)"
   ```
   (`out/`, `build/` and `dist/` are git-ignored; on Windows use `out\check\Scripts\...`.)
5. Commit as `chore: release X.Y.Z` and push main. Wait for CI, including the ROS 2 and Nav2
   jobs, to pass: `gh run list -R MoDaraiseh/astar-planner --workflow ci.yml --limit 1`.
6. Only after the user confirms: `git tag vX.Y.Z` and `git push origin vX.Y.Z`, then
   `gh run watch` the Release run and check the release page has both files.

A tag that was pushed by mistake: delete the GitHub Release and the tag only with the user's OK;
a version already on PyPI can't be reused, so bump to the next patch instead.
