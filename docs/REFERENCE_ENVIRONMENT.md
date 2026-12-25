# Reference environment

The observations and actions of the two platforms, how to install them, and the reference policies.

| Platform | Cameras (256 x 256) | State | Action |
| --- | --- | --- | --- |
| RoboCasa365 | `robot0_agentview_left`, `robot0_agentview_right`, `robot0_eye_in_hand` | 16 values: end-effector position 3 and quaternion 4 relative to the base, base position 3 and quaternion 4, gripper joints 2 | 12 values: end-effector position 3 and axis-angle rotation 3 as deltas, gripper 1 (closes from 0.5 on), base motion 4 (the fourth is the torso), control mode 1 (from 0.5 on, the arm's deltas add to its last target instead of its present pose) |
| LIBERO | `agentview`, `robot0_eye_in_hand` | 9 values: end-effector position 3 and quaternion 4, gripper joints 2 | 7 values: end-effector position 3 and axis-angle rotation 3 as deltas, gripper 1 (-1 opens it, 1 closes it) |

Frames are HxWx3 `uint8` arrays, and quaternions are in x, y, z, w order. Deltas run from -1 to 1, where 1 is 5 cm or
0.5 rad in a step. LIBERO's frames are bottom-up; most published policies turn them by 180 degrees in their servers.

The commands below are for Linux and use [uv](https://docs.astral.sh/uv/getting-started/installation/).

## RoboCasa365

```bash
uv venv --python 3.11 .venv-robocasa365 && . .venv-robocasa365/bin/activate
uv pip install -r requirements/robocasa365.txt -e .
python -m robocasa.scripts.download_kitchen_assets   # asks once: answer y
```

With RoboCasa's kitchen assets the environment takes about 30 GB.

## LIBERO

LIBERO is read from a checkout of its own; `<LIBERO>` and `<config>` are absolute paths, one outside the other:

```bash
uv venv --python 3.11 .venv-libero && . .venv-libero/bin/activate
uv pip install -r requirements/libero.txt -e .
git clone https://github.com/Lifelong-Robot-Learning/LIBERO <LIBERO>
git -C <LIBERO> checkout f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
mkdir -p <config> && echo "bddl_files: <LIBERO>/libero/libero/bddl_files" > <config>/config.yaml
# in every shell that runs LIBERO
export PYTHONPATH=<LIBERO>${PYTHONPATH:+:$PYTHONPATH} LIBERO_CONFIG_PATH=<config>
```

## Rendering

Both platforms render with EGL. `MUJOCO_EGL_DEVICE_ID=<n>` picks the device, in EGL's own numbering and with
`CUDA_VISIBLE_DEVICES` not set. LIBERO also renders on the CPU, with `MUJOCO_GL=osmesa` and the OSMesa library.

## The reference policies

### Checkpoints

| Policy | Checkpoint and `--model-revision` | `--inventory-sha256` |
| --- | --- | --- |
| π0.5, RoboCasa365 | `robocasa/robocasa365_checkpoints`: `pi05_pretrain_human300/multitask_learning/75000`, `c484448aba1a9b60a04c9b0ca117241518ea69f3` | `dfa50a141384370021941c9a6b3fd651c72bf825e0dcb0afc9aad22df97ed878` |
| GR00T N1.5, RoboCasa365 | `robocasa/robocasa365_checkpoints`: `gr00t_n1-5/multitask_learning/checkpoint-120000`, `c484448aba1a9b60a04c9b0ca117241518ea69f3` | `bfbedfff92a2aace210c3db34d192ba7a53997ad38abb82dfe8a3f110e78d25a` |
| π0.5, LIBERO | `gs://openpi-assets/checkpoints/pi05_libero`, a label of your choice | `b963f72ac1f5967455db2123ab006767b307f096d6e71a4bba5a7f40fbcbe5c5` |
| GR00T N1.5, `libero_spatial` | `youliangtan/gr00t-n1.5-libero-spatial-posttrain`, `a24e7bc4497acbd00cad5404419729080eb25178` | `728f8a7b40eb84225eb7bf698268a04f41d5bfc80c95e64e7dd8ffa2cc9576b6` |
| GR00T N1.5, `libero_object` | `youliangtan/gr00t-n1.5-libero-object-posttrain`, `f422266b016fd917127d3a0348062a5cd750df43` | `0575d27f701a7d22b6fef5cd514771544469967f271ba7e8274593ae6894bf50` |
| GR00T N1.5, `libero_goal` | `youliangtan/gr00t-n1.5-libero-goal-posttrain`, `17be45f5bf8a543594761b263c68cf33f33847bd` | `4d624504f06b6349390cee70dfc9b9319b4051b5afb100ed83a354526d52e377` |
| GR00T N1.5, `libero_10` | `youliangtan/gr00t-n1.5-libero-long-posttrain`, `aa49078d5cc9ce72917bc4312f1ef12771f277de` | `df3c2e6440f64013547feb420323b50db212b97c9a0a78b289291c35da43fdf7` |

These commands download the files that the digests are of:

```bash
uv venv --python 3.11 .venv-hf && . .venv-hf/bin/activate && uv pip install 'huggingface_hub<1' gsutil
P=pi05_pretrain_human300/multitask_learning/75000; G=gr00t_n1-5/multitask_learning/checkpoint-120000
huggingface-cli download robocasa/robocasa365_checkpoints --revision c484448aba1a9b60a04c9b0ca117241518ea69f3 \
  --local-dir <dir> --include "$P/_CHECKPOINT_METADATA" "$P/assets/*" "$P/params/*" "$G/*" \
  --exclude "$G/optimizer.pt" "$G/rng_state.pth" "$G/scheduler.pt"
huggingface-cli download <repository> --revision <revision> --local-dir <dir>/<suite>      # GR00T N1.5 on LIBERO
mkdir -p <dir> && gsutil -m cp -r gs://openpi-assets/checkpoints/pi05_libero <dir>
```

### Servers

A model's two servers share one environment, with the model's inference code and this package:

```bash
# π0.5
git clone https://github.com/robocasa-benchmark/openpi <openpi>
git -C <openpi> checkout ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8
uv venv --python 3.11 .venv-pi05 && . .venv-pi05/bin/activate
uv pip install --no-sources -r requirements/robocasa365.txt chex==0.1.90 \
  -e <openpi> -e <openpi>/packages/openpi-client -e .
# GR00T N1.5
git clone https://github.com/robocasa-benchmark/Isaac-GR00T <Isaac-GR00T>
git -C <Isaac-GR00T> checkout 9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10
uv venv --python 3.10 .venv-groot && . .venv-groot/bin/activate
uv pip install -e "<Isaac-GR00T>[base]" decord==0.6.0 -e .
uv pip install "flash-attn @ https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.1.post4/\
flash_attn-2.7.1.post4%2Bcu12torch2.5cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
# and for LIBERO, whose server reads this checkout
git clone https://github.com/NVIDIA/Isaac-GR00T <Isaac-GR00T-n1.5>
git -C <Isaac-GR00T-n1.5> checkout 4af2b622892f7dcb5aae5a3fb70bcb02dc217b96
```

```bash
python servers/pi05_robocasa.py --checkpoint <dir>/pi05_pretrain_human300/multitask_learning/75000 \
  --model-revision <revision>                                                                         # port 7606
python servers/groot15_robocasa.py --checkpoint <dir>/gr00t_n1-5/multitask_learning/checkpoint-120000 \
  --model-revision <revision>                                                                         # port 7614
python servers/pi05_libero.py --checkpoint <dir>/pi05_libero --model-revision <label>                 # port 7626
python servers/groot15_libero.py --suite <suite> --isaac-gr00t-root <Isaac-GR00T-n1.5> \
  --checkpoint <dir>/<suite> --model-revision <revision>                                              # port 7634
```

Give the run the server's port (`--policy-port`) and the checkpoint's revision and digest from the table. For a quick
look at a whole grid on one scene, run GR00T N1.5 on RoboCasa365 with `--tasks OpenStandMixerHead --episodes 2`, or π0.5
on LIBERO with `--tasks libero_goal_07 --episodes 0`. Where the GPU's memory is short, `XLA_PYTHON_CLIENT_MEM_FRACTION`
sets the share that π0.5's server reserves.

The same servers serve a checkpoint of your own that was trained from a reference one: `--model-id` names it, and
`--training-regime` says how it was trained.

### Training data

- RoboCasa365: the human demonstrations of RoboCasa's v1.0 pretrain split. For a policy of your own, the standard
  training set is 100 demonstrations for each of the 18 tasks, listed in
  [`robocasa365_training_demos.json`](robocasa365_training_demos.json).
- LIBERO, on Hugging Face: `physical-intelligence/libero` for π0.5, and
  `IPEC-COMMUNITY/<suite>_no_noops_1.0.0_lerobot` for GR00T N1.5.
