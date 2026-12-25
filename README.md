<div align="center">

# MAIL-Bench: Benchmarking Robotic Manipulation under Visual Availability Interruptions and Loss

[![Project Page](https://img.shields.io/badge/Project_Page-minglejiang.github.io-0072C6?style=for-the-badge&logo=github&logoColor=white)](https://minglejiang.github.io/Mail-Bench/)
[![arXiv](https://img.shields.io/badge/arXiv-2609.35003-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2609.35003)

</div>

MAIL-Bench measures how a robotic manipulation policy behaves when cameras become unavailable partway through a task.

- **Platforms:** RoboCasa365 Atomic-Seen (18 tasks x 50 frozen scenes) and LIBERO (40 tasks x 10).
- **Main grid:** the wrist view, the third-person view or all vision is lost at 30, 45 or 60 % of the policy's own
  completion time.
- **Failure-form tracks:** blackout, freeze, stale and burst.
- **Score:** `S_U`, the mean success rate with every camera and under the nine conditions of a grid, with `S_MAIL`, the
  paper's score, beside it.
- **Policies:** any design and training method, behind a socket server.

| | |
| --- | --- |
| [Protocol](docs/MAIL_BENCH_PROTOCOL.md) | tasks, conditions, scores, official runs, the policy server |
| [Reference environment](docs/REFERENCE_ENVIRONMENT.md) | installing the platforms and the reference policies |
| [Reference results](results/README.md) | scores and cells of the reference policies |

## Installing

```bash
git clone https://github.com/minglejiang/MAIL-Bench.git && cd MAIL-Bench
python3 scripts/verify_results.py   # recomputes the published scores; needs no install
```

An evaluation needs a GPU and a platform, RoboCasa365 or LIBERO, each in an environment of its own:
[`docs/REFERENCE_ENVIRONMENT.md`](docs/REFERENCE_ENVIRONMENT.md) gives the commands. To compare and rank results,
`pip install -e .` is enough.

## Evaluating a policy

Copy [`servers/template.py`](servers/template.py) to `servers/my_policy.py`, put your model into `load`, `reset` and
`act`, and fill in `DECLARATION`. As it is, the template serves random actions for RoboCasa365, with any directory that
holds a file as its checkpoint. The server runs in your model's environment (Python 3.10 or newer), in a terminal of its
own; everything else runs in the platform's.

```bash
# 1. Serve the policy; it prints the checkpoint's digest when it is ready
python servers/my_policy.py --checkpoint <dir> --model-revision <revision>
# 2. Check the server
python scripts/check_server.py --platform robocasa365 --model-revision <revision> --inventory-sha256 <digest>
# 3. Unpack the frozen scenes, once (needs zstd)
mkdir -p <bank> && zstd -d -c scene_bank/robocasa365.tar.zst | tar -x -C <bank>
# 4. A first try: one task, one scene
python scripts/run.py --platform robocasa365 --scene-bank <bank> --tasks OpenDrawer --episodes 0 --run-root runs/try
# 5. The main grid
python scripts/run.py --platform robocasa365 --scene-bank <bank> --official --evaluation-scenes-used none \
  --model-revision <revision> --inventory-sha256 <digest> --run-root runs/main
# 6. A failure-form track
python scripts/run.py --platform robocasa365 --scene-bank <bank> --official --evaluation-scenes-used none \
  --model-revision <revision> --inventory-sha256 <digest> --track blackout --healthy-from runs/main \
  --run-root runs/blackout
# 7. Score each run
python scripts/score.py --run-root runs/main --out my_results/main
python scripts/score.py --run-root runs/blackout --out my_results/blackout
```

LIBERO takes the same commands with `--platform libero`, `scene_bank/libero.tar.zst` and its own tasks
([`configs/libero.yaml`](configs/libero.yaml)). A policy with one checkpoint per suite adds `--suite <suite>` to
`run.py`.

- Cameras are lost only in scenes that the policy solves with all of them, so random actions show no fault cells;
  [a reference policy](docs/REFERENCE_ENVIRONMENT.md#servers) shows them in minutes.
- `--evaluation-scenes-used` says what the frozen scenes were used for when the policy was built (`none` for most).
- The same command resumes a run, and `--retry-invalid` also repeats the cells that an error ended.
- `--workers N --worker-index i` shares a run among N processes, each with a server of its own (`--port` of the server,
  `--policy-port` of the run).
- Without `--official` a run is an experiment, with your own `--tasks`, `--episodes`, `--onsets` and `--length-ms`.
- `scripts/compare_results.py` compares two policies, and `scripts/build_leaderboard.py --add
  "My policy"=my_results/main` places yours among the reference results.

To publish a result, release its directory from step 7 with what [Reporting](docs/MAIL_BENCH_PROTOCOL.md#6-reporting)
asks for.

## License and citation

MAIL-Bench is under the MIT License. Its scenes are adapted from RoboCasa's, under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), and from LIBERO's, under the MIT License
([`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)). The reference checkpoints and the platforms' assets are under their
publishers' licenses.

If you use MAIL-Bench, please cite
[Learning to Act under Visual Interruptions with Vision-Language-Action Models](https://arxiv.org/abs/2609.35003)
([`CITATION.cff`](CITATION.cff)).
