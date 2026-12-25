"""The frozen scenes. A seed alone does not name a scene, so every rollout replays one that was frozen once."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Union

from .._paths import ROOT, config
from ..kernel.manifest import semantic_sha256
from .suite import suite


#: :func:`frozen_digest` of this release's files.
FROZEN = {"robocasa365": "ef5e04257ee7085635a1d9272d3ecedab54bf317061509b18acd67d8ec7dbe46",
          "libero": "b4411199d45acfd9ca67bc2021f1983bace6c4a737ef7a55ffd0cb11a8c38909"}


class ScenePairingError(RuntimeError):
    """A replay did not land on its frozen scene."""


class SceneBankError(RuntimeError):
    ...


def bytes_digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def state_digest(state: Any) -> str:
    """The digest of a simulator state as float64, unrounded."""
    import numpy as np

    return bytes_digest(np.asarray(state, dtype=np.float64).tobytes(order="C"))


@dataclass(frozen=True)
class FrozenEpisode:
    """The fields of a scene's ``episode.json``."""

    schema_version: int
    scene_bank_id: str
    namespace: str
    platform: str
    task: str
    episode_index: int
    split: str
    episode_seed: int
    environment_revision: str
    ep_meta_sha256: str
    model_xml_sha256: str
    state0_sha256: str
    state0_size: int
    captured_after_settling: Optional[bool] = None
    asset_inventory_sha256: Optional[str] = None

    @property
    def identity(self) -> str:
        """The scene's published name; its form is frozen."""
        unnamed = ("namespace", "state0_size", "captured_after_settling", "asset_inventory_sha256")
        return semantic_sha256({key: value for key, value in asdict(self).items() if key not in unnamed})


def published_identities(platform: str) -> dict[str, str]:
    """``<task>#<episode>`` -> identity."""
    return json.loads((ROOT / "scene_bank" / f"{platform}_identities.json").read_text(encoding="utf-8"))


def frozen_digest(platform: str) -> str:
    """The digest of the suite, the tracks' grids and the scenes."""
    return semantic_sha256([suite(platform), config("failure_form_tracks.yaml"), published_identities(platform)])


def scene_key(task: str, episode_index: int) -> str:
    return f"{task}#{int(episode_index):04d}"


class SceneBank:
    """The unpacked archives: ``<root>/official/<platform>/<task>/<episode>/``."""

    def __init__(self, root: Union[str, Path], platform: str) -> None:
        self.platform, self.scenes = platform, Path(root) / "official" / platform
        if not self.scenes.is_dir():
            raise SceneBankError(f"--scene-bank {root} holds no {platform} scenes (official/{platform}/): unpack "
                                 f"scene_bank/{platform}.tar.zst there")

    def episode(self, task: str, episode_index: int) -> FrozenEpisode:
        """The scene's record; refused when it was edited or is another scene's."""
        path = self.scenes / task / f"{int(episode_index):04d}" / "episode.json"
        if not path.is_file():
            raise SceneBankError(f"no frozen scene {scene_key(task, episode_index)} at {path.parent}")
        document = json.loads(path.read_text(encoding="utf-8"))
        identity = document.pop("identity", None)
        episode = FrozenEpisode(**document)
        held = (episode.scene_bank_id, episode.platform, episode.task, episode.episode_index)
        if identity != episode.identity or held != (suite(self.platform)["scene_bank_id"], self.platform, task,
                                                    int(episode_index)):
            raise SceneBankError(f"{path} was edited, or is the record of another scene: {held}")
        return episode

    def read(self, task: str, episode_index: int) -> tuple[FrozenEpisode, dict[str, Any], str, Any]:
        """A scene's record, metadata, model XML and state."""
        import numpy as np

        episode, directory = self.episode(task, episode_index), self.scenes / task / f"{int(episode_index):04d}"
        ep_meta = json.loads((directory / "ep_meta.json").read_text(encoding="utf-8"))
        model_xml = (directory / "model.xml").read_text(encoding="utf-8")
        state0 = np.load(directory / "state0.npy")
        if (semantic_sha256(ep_meta), bytes_digest(model_xml.encode("utf-8")), state_digest(state0)) != (
                episode.ep_meta_sha256, episode.model_xml_sha256, episode.state0_sha256):
            raise SceneBankError(f"{directory} holds a file that is not the one its record names")
        return episode, ep_meta, model_xml, state0

    def verify(self, units: Iterable[tuple[str, int]]) -> None:
        """Refuse a bank in which one of ``units`` is not the published scene."""
        published, differing = published_identities(self.platform), []
        for task, episode_index in units:
            key = scene_key(task, episode_index)
            try:
                if self.read(task, episode_index)[0].identity != published[key]:
                    differing.append(f"{key} (another scene)")
            except (SceneBankError, OSError, EOFError, ValueError, TypeError) as error:
                differing.append(f"{key} ({type(error).__name__}: {error})")
        if differing:
            raise SceneBankError(f"{self.scenes} does not hold the published scenes: {len(differing)} differ or cannot "
                                 f"be read, e.g. {'; '.join(differing[:3])}. Unpack scene_bank/{self.platform}.tar.zst "
                                 "again")
