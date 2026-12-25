# Third-party notices

MAIL-Bench is released under the MIT License ([`LICENSE`](LICENSE)), except
[`scene_bank/robocasa365.tar.zst`](scene_bank/), which is shared under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).

## The scenes

**RoboCasa365.** The scenes in `scene_bank/robocasa365.tar.zst` are adapted from RoboCasa (https://robocasa.ai,
https://github.com/robocasa/robocasa) by the RoboCasa Team, whose assets and datasets are licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/; RoboCasa's README at `a07e365c958c4216cd6bbd5f30b47f09a65c6f00`). Each
was generated with RoboCasa at that commit and frozen, as its description, its MuJoCo model (which holds the MJCF of
RoboCasa's fixtures and objects and of robosuite's robot) and its simulator state, with an identity record added.

**LIBERO.** The scenes in `scene_bank/libero.tar.zst` were made with LIBERO and robosuite 1.4.1 (both below, MIT
License): each task's MuJoCo model (which holds the MJCF of LIBERO's objects and arenas and of robosuite's robot) and
LIBERO's initial states 0-9 of it, with a description and an identity record.

The meshes and textures that the scenes name come with RoboCasa, LIBERO and robosuite.

## Code

The projects below are under the MIT License. Each copyright line is quoted from the project's `LICENSE` at the commit
this repository pins. Their permission notice is the one in [`LICENSE`](LICENSE).

- robosuite (https://github.com/ARISE-Initiative/robosuite, `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`):
  "Copyright (c) 2022 Stanford Vision and Learning Lab and UT Robot Perception and Learning Lab". The LIBERO servers'
  `quat2axisangle` follows robosuite's, and both scene archives hold MJCF of robosuite's models.
- RoboCasa (https://github.com/robocasa/robocasa, `a07e365c958c4216cd6bbd5f30b47f09a65c6f00`): code "Copyright (c) 2026
  the RoboCasa Team"; assets and datasets CC BY 4.0 (above). `process_image` in `servers/groot15_robocasa.py` follows
  RoboCasa's, `src/mail_bench/platforms/robocasa.py` uses RoboCasa's camera, state and action layouts, and
  `scene_bank/robocasa365.tar.zst` is adapted from RoboCasa's scenes.
- LIBERO (https://github.com/Lifelong-Robot-Learning/LIBERO, `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`): "Copyright (c)
  2023 Lifelong Robot Learning". `configs/libero.yaml` names LIBERO's tasks, and `scene_bank/libero.tar.zst` holds MJCF
  and initial states of LIBERO's.
