"""The small copy, its two official main grids, and an environment without a GPU."""

import os
from types import SimpleNamespace

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = ""        # before anything asks torch for its devices

from bench import OFFICIAL, PLATFORMS, Bench, PolicyServer  # noqa: E402


@pytest.fixture(scope="session")
def bench(tmp_path_factory):
    return Bench(tmp_path_factory.mktemp("bench"))


@pytest.fixture(scope="session")
def main_grids(bench, tmp_path_factory):
    """Each platform's official main grid: its ``root``, the command (``done``) and the ``server``. Read only."""
    grids = {}
    for platform in PLATFORMS:
        root = tmp_path_factory.mktemp(platform) / "main"
        with PolicyServer(platform) as server:
            done = bench.run(platform, root, server, *OFFICIAL)
        grids[platform] = SimpleNamespace(root=root, server=server, done=done)
    return grids


@pytest.fixture(params=PLATFORMS)
def platform(request):
    return request.param


@pytest.fixture
def main_grid(main_grids, platform):
    return main_grids[platform]
