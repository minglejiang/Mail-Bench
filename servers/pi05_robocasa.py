#!/usr/bin/env python3
"""Serve the public RoboCasa π0.5 checkpoint over ``mcr-policy-v1``.

Images are resized to 224, and openpi's own transforms do the rest. An absent camera is a zero image.
"""
from __future__ import annotations

import dataclasses

from mail_bench.platforms.robocasa import ROBOCASA_ACTION_DIM, ROBOCASA_STATE_DIM

from reference import ReferencePolicy, check_robocasa_actions, deterministic_xla, parser, serve_reference

#: Camera -> the key that the checkpoint was trained with.
CAMERA_TO_ELEMENT = {
    "robot0_agentview_left": "observation/image",
    "robot0_eye_in_hand": "observation/wrist_image",
    "robot0_agentview_right": "observation/right_image",
}
RESIZE = 224
#: The model's chunk, and the actions that RoboCasa365's own evaluation executes per query.
CHUNK, NATIVE_EXECUTION_HORIZON = 50, 5


class Pi05(ReferencePolicy):
    cameras, state_dim, resolution = CAMERA_TO_ELEMENT, ROBOCASA_STATE_DIM, RESIZE

    def load(self):
        import openpi.transforms as _transforms
        import openpi.policies.robocasa_policy as robocasa_policy
        from openpi.models import pi0_config
        from openpi.policies import policy_config
        from openpi.training.config import DataConfig, DataConfigFactory, ModelTransformFactory, TrainConfig

        @dataclasses.dataclass(frozen=True)
        class InferenceRobocasaDataConfig(DataConfigFactory):
            def create(self, assets_dirs, model_config) -> DataConfig:
                return DataConfig(
                    asset_id=None,
                    data_transforms=_transforms.Group(
                        inputs=[robocasa_policy.RobocasaInputs(action_dim=model_config.action_dim,
                                                               model_type=model_config.model_type)],
                        outputs=[robocasa_policy.RobocasaOutputs()]),
                    model_transforms=ModelTransformFactory()(model_config))

        self.policy = policy_config.create_trained_policy(
            TrainConfig(name="pi05_inference", model=pi0_config.Pi0Config(pi05=True, max_token_len=200),
                        data=InferenceRobocasaDataConfig()),
            str(self.checkpoint))
        self.check_openpi(CHUNK)

    def reset(self, seed):
        self.rekey_openpi(seed)

    def act(self, observation):
        import numpy as np
        from openpi_client import image_tools

        def prepared(frame):
            return image_tools.convert_to_uint8(
                image_tools.resize_with_pad(np.ascontiguousarray(frame), RESIZE, RESIZE))

        frames, state = self.inputs(observation, prepared)
        element = {"observation/state": state, "prompt": str(observation.language),
                   **{key: frames[camera] for camera, key in CAMERA_TO_ELEMENT.items()}}
        actions = np.asarray(self.policy.infer(element)["actions"])
        return actions.reshape(-1, ROBOCASA_ACTION_DIM).astype(np.float32)


def main() -> None:
    args = parser(__doc__, "pi05_robocasa", 7606).parse_args()
    flags = deterministic_xla()
    import openpi

    check_robocasa_actions()
    serve_reference(Pi05(args.checkpoint, {"xla_flags": flags}), args, openpi, ("jax", "jaxlib", "flax"), {
        "predicted_action_chunk": CHUNK, "native_execution_horizon": NATIVE_EXECUTION_HORIZON,
        "action_dimension": ROBOCASA_ACTION_DIM})


if __name__ == "__main__":
    main()
