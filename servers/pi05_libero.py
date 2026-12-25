#!/usr/bin/env python3
"""Serve openpi's public pi05_libero checkpoint over ``mcr-policy-v1``.

As openpi's LIBERO client does (examples/libero/main.py), both images are rotated by 180 degrees and resized to 224 with
padding, and the state is position, axis-angle rotation and gripper. Five of ten actions are executed per query. An
absent camera is a zero image.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
import random
from typing import Any, Callable

from mail_bench.platforms.libero import LIBERO_ACTION_DIM, LIBERO_STATE_DIM

from reference import ReferencePolicy, deterministic_xla, parser, quat2axisangle, serve_reference

#: Camera -> the key that openpi's LIBERO policy reads (src/openpi/policies/libero_policy.py).
CAMERA_TO_ELEMENT = {"agentview": "observation/image", "robot0_eye_in_hand": "observation/wrist_image"}
RESIZE = 224
#: openpi's LIBERO client: ``replan_steps`` 5 of a 10-step chunk.
CHUNK, NATIVE_EXECUTION_HORIZON = 10, 5
TRAIN_CONFIG = "pi05_libero"


def from_checkpoint_assets(train_config: Any, checkpoint: Path, assets_config: Callable[..., Any], *,
                           use_quantile_norm: bool) -> Any:
    """``train_config`` with the checkpoint's own normalisation statistics."""
    data = train_config.data
    if data.base_config is None:
        raise ValueError(f"{train_config.name} has no base data config to carry use_quantile_norm")
    asset_id = data.assets.asset_id or data.repo_id
    assets = assets_config(assets_dir=str(checkpoint / "assets"), asset_id=asset_id)
    base = dataclasses.replace(data.base_config, use_quantile_norm=use_quantile_norm)
    return dataclasses.replace(train_config, data=dataclasses.replace(data, assets=assets, base_config=base))


class Pi05Libero(ReferencePolicy):
    cameras, state_dim, resolution = CAMERA_TO_ELEMENT, LIBERO_STATE_DIM, RESIZE

    def __init__(self, checkpoint, facts, train_config, use_quantile_norm):
        super().__init__(checkpoint, facts)
        self.train_config, self.use_quantile_norm = train_config, use_quantile_norm

    def load(self):
        from openpi.policies import policy_config

        stats = self.checkpoint / "assets" / self.train_config.data.assets.asset_id / "norm_stats.json"
        if not stats.is_file():
            raise SystemExit(f"the checkpoint has no normalisation statistics at {stats}")
        data_config = self.train_config.data.create(self.train_config.assets_dirs, self.train_config.model)
        if data_config.use_quantile_norm != self.use_quantile_norm:
            raise SystemExit(f"openpi built use_quantile_norm={data_config.use_quantile_norm}; this checkpoint was "
                             f"trained with {self.use_quantile_norm}")
        self.policy = policy_config.create_trained_policy(self.train_config, str(self.checkpoint))
        self.check_openpi(CHUNK)

    def reset(self, seed):
        random.seed(seed % (1 << 32))
        self.rekey_openpi(seed)

    def act(self, observation):
        import numpy as np
        from openpi_client import image_tools

        def prepared(frame):
            # LIBERO renders bottom-up; openpi's client rotates by 180 degrees.
            turned = np.ascontiguousarray(np.asarray(frame)[::-1, ::-1])
            return image_tools.convert_to_uint8(image_tools.resize_with_pad(turned, RESIZE, RESIZE))

        frames, state = self.inputs(observation, prepared, "float64")
        element = {"observation/state": np.concatenate([state[:3], np.asarray(quat2axisangle(state[3:7])), state[7:9]]
                                                       ).astype(np.float32),
                   "prompt": str(observation.language),
                   **{key: frames[camera] for camera, key in CAMERA_TO_ELEMENT.items()}}
        actions = np.asarray(self.policy.infer(element)["actions"], dtype=np.float32)
        return actions.reshape(-1, LIBERO_ACTION_DIM)


def main() -> None:
    args = parser(__doc__, "pi05_libero", 7626).parse_args()
    flags = deterministic_xla()
    import openpi
    from openpi.models import model as _model
    from openpi.training import config as _config

    train_config = _config.get_config(TRAIN_CONFIG)
    # Upstream openpi uses quantiles for every model after pi0; a checkout that does not would mis-scale the actions.
    quantiles = train_config.model.model_type != _model.ModelType.PI0
    train_config = from_checkpoint_assets(train_config, args.checkpoint.resolve(), _config.AssetsConfig,
                                          use_quantile_norm=quantiles)
    policy = Pi05Libero(args.checkpoint, {"xla_flags": flags}, train_config, quantiles)
    serve_reference(policy, args, openpi, ("jax", "jaxlib", "flax"), {
        "predicted_action_chunk": CHUNK, "native_execution_horizon": NATIVE_EXECUTION_HORIZON,
        "action_dimension": LIBERO_ACTION_DIM, "train_config": TRAIN_CONFIG,
        "use_quantile_norm": quantiles})


if __name__ == "__main__":
    main()
