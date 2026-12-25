"""The repository's directory, and its configuration files."""

from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def config(name: str) -> dict[str, Any]:
    """A file of ``configs/`` as data."""
    import yaml

    path = ROOT / "configs" / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing: MAIL-Bench reads its configuration from a checkout, installed "
                                "with pip install -e .")
    return yaml.safe_load(path.read_text(encoding="utf-8"))
