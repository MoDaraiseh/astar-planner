from importlib.metadata import version

import gridplan


def test_version_comes_from_package_metadata():
    assert gridplan.__version__ == version("astar-planner")
    assert gridplan.__version__.count(".") == 2


def test_public_api_is_importable():
    for name in gridplan.__all__:
        assert getattr(gridplan, name) is not None, name
