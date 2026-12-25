#!/usr/bin/env python3
"""Serve the RoboCasa365 team's GR00T N1.5 checkpoint over ``mcr-policy-v1``.

The state is sliced into the checkpoint's five keys, and its five action groups are joined into RoboCasa's flat action.
The names are those of the robocasa-benchmark fork of Isaac-GR00T. An absent camera is a zero image.
"""
from __future__ import annotations

import json

from mail_bench.platforms.robocasa import (ROBOCASA_ACTION_DIM, ROBOCASA_ACTION_SLOTS, ROBOCASA_STATE_DIM,
                                           ROBOCASA_STATE_LAYOUT)

from reference import ReferencePolicy, check_robocasa_actions, deterministic_torch, parser, serve_reference

#: The checkpoint's image slots have RoboCasa's camera names.
CAMERA_TO_SLOT = {name: name for name in ("robot0_agentview_left", "robot0_agentview_right", "robot0_eye_in_hand")}
IMAGE_RES = 256
#: The default of the fork's evaluation client (``--n_action_steps`` of scripts/run_eval.py).
NATIVE_EXECUTION_HORIZON = 16
EMBODIMENT = "new_embodiment"
DATA_CONFIG = "panda_omron"
LANGUAGE_KEY = "annotation.human.action.task_description"
STATE_LAYOUT = [(key.split(".", 1)[1], width) for key, width in ROBOCASA_STATE_LAYOUT]
ACTION_GROUPS = [(name.split(".", 1)[1], stop - start) for name, start, stop in ROBOCASA_ACTION_SLOTS]


def process_image(frame):
    """RoboCasa's ``process_img``: pad to square, resize to 256."""
    import cv2
    import numpy as np

    image = np.ascontiguousarray(frame)
    height, width = image.shape[:2]
    if height != width:
        side = max(height, width)
        pad_y, pad_x = (side - height) // 2, (side - width) // 2
        image = np.pad(image, ((pad_y, pad_y), (pad_x, pad_x), (0, 0)))
        height = width = side
    if (height, width) != (IMAGE_RES, IMAGE_RES):
        image = cv2.resize(image, (IMAGE_RES, IMAGE_RES), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(image, dtype=np.uint8)


def check_checkpoint(checkpoint, data_config) -> None:
    """Refuse a checkpoint or data config whose modalities are not the platform's."""
    metadata = json.loads((checkpoint / "experiment_cfg" / "metadata.json").read_text())
    if EMBODIMENT not in metadata:
        raise SystemExit(f"this checkpoint has no {EMBODIMENT!r} embodiment: {list(metadata)}")
    modalities, statistics = metadata[EMBODIMENT]["modalities"], metadata[EMBODIMENT]["statistics"]
    slots, groups = sorted(CAMERA_TO_SLOT.values()), [group for group, _ in ACTION_GROUPS]
    if sorted(modalities["video"]) != slots:
        raise SystemExit(f"the checkpoint's video keys are {sorted(modalities['video'])}, not {slots}")
    for slot, spec in modalities["video"].items():
        if list(spec.get("resolution", [])) != [IMAGE_RES, IMAGE_RES]:
            raise SystemExit(f"{slot} was recorded at {spec.get('resolution')}, not {IMAGE_RES}")
    for kind, layout in (("state", STATE_LAYOUT), ("action", ACTION_GROUPS)):
        if sorted(key for key, _ in layout) != sorted(modalities[kind]):
            raise SystemExit(f"the checkpoint's {kind} keys are {sorted(modalities[kind])}, the platform's are "
                             f"{[key for key, _ in layout]}")
        for key, width in layout:
            recorded = list(modalities[kind][key]["shape"])[0]
            if recorded != width or kind == "state" and len(statistics["state"][key]["mean"]) != width:
                raise SystemExit(f"the checkpoint records {kind}.{key} with {recorded} values, the platform's has "
                                 f"{width}")
    if sorted(data_config.video_keys) != [f"video.{slot}" for slot in slots]:
        raise SystemExit(f"data config {DATA_CONFIG!r} reads {data_config.video_keys}")
    if [key.split(".", 1)[1] for key in data_config.action_keys] != groups:
        raise SystemExit(f"data config {DATA_CONFIG!r} orders actions {data_config.action_keys}, the platform's slots "
                         f"are {groups}")


class Groot(ReferencePolicy):
    cameras, state_dim, resolution = CAMERA_TO_SLOT, ROBOCASA_STATE_DIM, IMAGE_RES

    def __init__(self, checkpoint, facts, data_config):
        super().__init__(checkpoint, facts)
        self.data_config = data_config
        self.chunk = len(data_config.action_indices)
        self.language_key = (getattr(data_config, "language_keys", None) or [LANGUAGE_KEY])[0]

    def load(self):
        from gr00t.model.policy import Gr00tPolicy

        self.policy = Gr00tPolicy(
            model_path=str(self.checkpoint), embodiment_tag=EMBODIMENT,
            modality_config=self.data_config.modality_config(),
            modality_transform=self.data_config.transform(), device=self.facts["device"])

    def reset(self, seed):
        self.reseed_torch(seed)

    def act(self, observation):
        import numpy as np

        frames, state = self.inputs(observation, process_image)
        batch = {f"video.{slot}": frames[camera][None] for camera, slot in CAMERA_TO_SLOT.items()}      # (T=1, H, W, 3)
        offset = 0
        for key, width in STATE_LAYOUT:
            batch[f"state.{key}"] = state[offset:offset + width][None]                                  # (T=1, D)
            offset += width
        # A 0-d string array: the only form that the processor renders as the bare instruction.
        batch[self.language_key] = np.array(str(observation.language))
        actions, columns = self.policy.get_action(batch), []
        for group, width in ACTION_GROUPS:
            key = group if group in actions else f"action.{group}"
            if key not in actions:
                raise ValueError(f"policy returned no {group!r}; keys {sorted(actions)}")
            value = np.asarray(actions[key], dtype=np.float32)
            if value.ndim == 3:                                  # (B=1, T, D)
                value = value[0]
            if value.shape != (self.chunk, width):
                raise ValueError(f"{group} came back as {value.shape}, expected ({self.chunk}, {width})")
            columns.append(value)
        return np.concatenate(columns, axis=1).reshape(-1, ROBOCASA_ACTION_DIM)


def main() -> None:
    options = parser(__doc__, "groot_n1_5_robocasa", 7614)
    options.add_argument("--device", default="cuda:0", help="where the model runs (default %(default)s)")
    args = options.parse_args()
    facts = deterministic_torch(args.device)
    import gr00t
    from gr00t.experiment.data_config import DATA_CONFIG_MAP

    facts["action_interface_verified_against_installed_robocasa"] = check_robocasa_actions(required=False)
    policy = Groot(args.checkpoint, facts, DATA_CONFIG_MAP[DATA_CONFIG])
    check_checkpoint(policy.checkpoint, policy.data_config)
    serve_reference(policy, args, gr00t, ("transformers", "diffusers"), {
        "predicted_action_chunk": policy.chunk, "native_execution_horizon": NATIVE_EXECUTION_HORIZON,
        "action_dimension": ROBOCASA_ACTION_DIM, "embodiment_tag": EMBODIMENT,
        "data_config": DATA_CONFIG})


if __name__ == "__main__":
    main()
