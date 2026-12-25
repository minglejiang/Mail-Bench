#!/usr/bin/env python3
"""Serve a public GR00T N1.5 LIBERO checkpoint, one per suite, over ``mcr-policy-v1``.

As GR00T's LIBERO client does (Isaac-GR00T examples/Libero at tag n1.5-release), images are rotated by 180 degrees, the
state is split into named keys, and the gripper is mapped to [+1, -1] and binarised. One action is executed per query.
An absent camera is a zero image.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Mapping

from mail_bench.platforms.libero import LIBERO_ACTION_DIM, LIBERO_STATE_DIM

from reference import ReferencePolicy, deterministic_torch, directory, parser, quat2axisangle, serve_reference

CAMERA_TO_SLOT = {"agentview": "video.image", "robot0_eye_in_hand": "video.wrist_image"}
IMAGE_RES = 256
#: Each state key, with its slice of the eight-value state.
STATE_KEYS = (("x", 0, 1), ("y", 1, 2), ("z", 2, 3), ("roll", 3, 4), ("pitch", 4, 5), ("yaw", 5, 6), ("gripper", 6, 8))
ACTION_KEYS = ("x", "y", "z", "roll", "pitch", "yaw", "gripper")
NATIVE_EXECUTION_HORIZON = 1
EMBODIMENT = "new_embodiment"
LANGUAGE_KEY = "annotation.human.action.task_description"
#: As in the published serve command (examples/Libero/README.md).
DENOISING_STEPS = 8
#: As each suite's checkpoint was trained.
SUITE_DATA_CONFIG = {
    "libero_spatial": "LiberoDataConfig",
    "libero_object": "LiberoDataConfig",
    "libero_goal": "LiberoDataConfigMeanStd",
    "libero_10": "LiberoDataConfig",
}
#: The published checkpoints' revisions (docs/REFERENCE_ENVIRONMENT.md).
PUBLISHED_REVISIONS = {
    "libero_spatial": "a24e7bc4497acbd00cad5404419729080eb25178",
    "libero_object": "f422266b016fd917127d3a0348062a5cd750df43",
    "libero_goal": "17be45f5bf8a543594761b263c68cf33f33847bd",
    "libero_10": "aa49078d5cc9ce72917bc4312f1ef12771f277de",
}


def to_libero_actions(actions: Mapping[str, Any], chunk: int):
    """GR00T's seven action groups as LIBERO's flat action."""
    import numpy as np

    columns = []
    for key in ACTION_KEYS:
        name = f"action.{key}"
        if name not in actions:
            raise ValueError(f"policy returned no {name!r}; keys {sorted(actions)}")
        value = np.asarray(actions[name], dtype=np.float32)
        if value.ndim == 3:                                              # (B=1, T, D)
            value = value[0]
        value = value.reshape(value.shape[0], -1)
        if value.shape != (chunk, 1):
            raise ValueError(f"{name} came back as {value.shape}, expected ({chunk}, 1)")
        columns.append(value)
    flat = np.concatenate(columns, axis=1).astype(np.float32)
    flat[:, -1] = np.sign(1.0 - 2.0 * flat[:, -1])
    return flat


def check_metadata(metadata: Mapping[str, Any]) -> None:
    """Refuse a checkpoint with other modalities than the LIBERO data config's."""
    if EMBODIMENT not in metadata:
        raise SystemExit(f"this checkpoint has no {EMBODIMENT!r} embodiment: {list(metadata)}")
    modalities = metadata[EMBODIMENT]["modalities"]
    slots = sorted(slot.split(".", 1)[1] for slot in CAMERA_TO_SLOT.values())
    if sorted(modalities["video"]) != slots:
        raise SystemExit(f"the checkpoint's video keys are {sorted(modalities['video'])}, not {slots}")
    for slot, spec in modalities["video"].items():
        if list(spec.get("resolution", [])) != [IMAGE_RES, IMAGE_RES]:
            raise SystemExit(f"{slot} was recorded at {spec.get('resolution')}, not {IMAGE_RES}")
    if sorted(modalities["state"]) != sorted(key for key, _, _ in STATE_KEYS):
        raise SystemExit(f"the checkpoint's state keys are {sorted(modalities['state'])}")
    for key, start, stop in STATE_KEYS:
        if list(modalities["state"][key]["shape"])[0] != stop - start:
            raise SystemExit(f"the checkpoint records state.{key} as {modalities['state'][key]['shape']}, not "
                             f"{stop - start} wide")
    if sorted(modalities["action"]) != sorted(ACTION_KEYS):
        raise SystemExit(f"the checkpoint's action keys are {sorted(modalities['action'])}")


def require_suite_checkpoint(suite: str, model_revision: str) -> None:
    """Refuse another suite's published checkpoint: the data config follows ``--suite``."""
    for other, revision in PUBLISHED_REVISIONS.items():
        if other != suite and revision == model_revision:
            raise SystemExit(f"this is the published {other} checkpoint, which is served with --suite {other}, not "
                             f"{suite}")


class GrootLibero(ReferencePolicy):
    cameras, state_dim, resolution = CAMERA_TO_SLOT, LIBERO_STATE_DIM, IMAGE_RES

    def __init__(self, checkpoint, facts, suite, data_config):
        super().__init__(checkpoint, facts)
        self.suite, self.data_config, self.chunk = suite, data_config, len(data_config.action_indices)

    def load(self):
        from gr00t.model.policy import Gr00tPolicy

        self.policy = Gr00tPolicy(model_path=str(self.checkpoint), embodiment_tag=EMBODIMENT,
                                  modality_config=self.data_config.modality_config(),
                                  modality_transform=self.data_config.transform(),
                                  denoising_steps=DENOISING_STEPS, device=self.facts["device"])

    def reset(self, seed):
        # One checkpoint per suite: a task of another suite fails its cell.
        task = self.episode.task
        if task is not None and not str(task).startswith(self.suite + "_"):
            raise ValueError(f"this server holds the {self.suite} checkpoint; task {task!r} belongs to another suite")
        self.reseed_torch(seed)

    def act(self, observation):
        import numpy as np

        def prepared(frame):
            image = np.asarray(frame, dtype=np.uint8)
            if image.shape != (IMAGE_RES, IMAGE_RES, 3):
                raise ValueError(f"a frame arrived as {image.shape}; the checkpoint was trained on "
                                 f"{IMAGE_RES}x{IMAGE_RES} renders")
            return np.ascontiguousarray(image[::-1, ::-1])

        frames, state = self.inputs(observation, prepared, "float64")
        eight = np.concatenate([state[:3], np.asarray(quat2axisangle(state[3:7])), state[7:9]])
        # With a leading time axis of one step.
        batch = {slot: frames[camera][None] for camera, slot in CAMERA_TO_SLOT.items()}
        batch.update({f"state.{key}": eight[start:stop][None] for key, start, stop in STATE_KEYS})
        # A one-element list, as the client sends it.
        batch[LANGUAGE_KEY] = [str(observation.language)]
        return to_libero_actions(self.policy.get_action(batch), self.chunk)


def main() -> None:
    options = parser(__doc__, None, 7634)
    options.add_argument("--suite", required=True, choices=sorted(SUITE_DATA_CONFIG),
                         help="the suite of the checkpoint")
    options.add_argument("--isaac-gr00t-root", type=directory, required=True,
                         help="Isaac-GR00T checkout at n1.5-release (for examples/Libero)")
    options.add_argument("--device", default="cuda:0", help="where the model runs (default %(default)s)")
    args = options.parse_args()
    require_suite_checkpoint(args.suite, args.model_revision)
    args.model_id = f"groot_n1_5_{args.suite}" if args.model_id is None else args.model_id
    facts = deterministic_torch(args.device)
    sys.path.insert(0, str(args.isaac_gr00t_root.resolve()))
    import gr00t
    from examples.Libero import custom_data_config

    data_config = getattr(custom_data_config, SUITE_DATA_CONFIG[args.suite])()
    if [key.split(".", 1)[1] for key in data_config.action_keys] != list(ACTION_KEYS):
        raise SystemExit(f"the data config orders actions {data_config.action_keys}")
    if list(data_config.video_keys) != list(CAMERA_TO_SLOT.values()):
        raise SystemExit(f"the data config reads {data_config.video_keys}")
    policy = GrootLibero(args.checkpoint, facts, args.suite, data_config)
    check_metadata(json.loads((policy.checkpoint / "experiment_cfg" / "metadata.json").read_text()))
    serve_reference(policy, args, gr00t, ("transformers", "diffusers"), {
        "predicted_action_chunk": policy.chunk, "native_execution_horizon": NATIVE_EXECUTION_HORIZON,
        "action_dimension": LIBERO_ACTION_DIM, "embodiment_tag": EMBODIMENT,
        "data_config": SUITE_DATA_CONFIG[args.suite], "libero_suite": args.suite, "denoising_steps": DENOISING_STEPS})


if __name__ == "__main__":
    main()
