#!/usr/bin/env python3
"""Run MAIL-Bench on one platform against a policy server.

Each frozen scene is run healthy, then with its cameras lost. ``--official`` runs the ranked grid, or a failure form's
with ``--track``. Without it the run is an experiment, with settings of your own. The same command resumes a run.

    python scripts/run.py --platform robocasa365 --scene-bank <bank> --run-root <root> --official \\
        --evaluation-scenes-used none --policy-port <port> --model-revision <revision> --inventory-sha256 <digest>
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import os
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def parse_args() -> argparse.Namespace:
    from mail_bench.run.io import given_path

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    scenes = parser.add_argument_group("platform")
    scenes.add_argument("--platform", choices=("robocasa365", "libero"), required=True,
                        help="RoboCasa365's Atomic-Seen, or LIBERO's four suites")
    scenes.add_argument("--scene-bank", type=given_path, required=True,
                        help="where scene_bank/<platform>.tar.zst was unpacked")
    scenes.add_argument("--suite", choices=("libero_spatial", "libero_object", "libero_goal", "libero_10"),
                        help="one LIBERO suite, for a policy with one checkpoint per suite")
    what = parser.add_argument_group("what to run")
    what.add_argument("--official", action="store_true",
                      help="a ranked run: the frozen tasks, scenes, onsets and lengths, on pinned weights")
    what.add_argument("--track", choices=("blackout", "freeze", "stale", "burst"),
                      help="how a lost camera fails (default: its frames are missing, the main grid)")
    what.add_argument("--evaluation-scenes-used", choices=("none", "selection", "tuning", "training"),
                      help="what the frozen scenes, or rollouts from them, were used for when the policy was built "
                           "(required with --official; on RoboCasa365 only none is ranked)")
    what.add_argument("--tasks", nargs="+", help="an experiment's tasks (default: the suite's)")
    what.add_argument("--episodes", type=int, nargs="+", help="an experiment's scenes (default: every one)")
    what.add_argument("--onsets", type=float, nargs="+",
                      help="an experiment's onsets, fractions of the healthy completion step (default: the ranked)")
    what.add_argument("--length-ms", type=float, nargs="+",
                      help="an experiment's stale delays or burst blocks in ms (default: the track's three)")
    what.add_argument("--available-rate", type=float,
                      help="an experiment's probability that a burst's later block is delivered (default: the track's)")
    how = parser.add_argument_group("the run")
    how.add_argument("--run-root", type=given_path, required=True,
                     help="where the run is written; one root holds one run")
    how.add_argument("--healthy-from", type=given_path,
                     help="the run root whose healthy phase this run shares: the main grid's, for a track")
    how.add_argument("--phase", choices=("healthy", "fault", "all"), default="all",
                     help="run the healthy phase, the fault phase after it, or both (default %(default)s)")
    how.add_argument("--workers", type=int, default=1,
                     help="how many processes share the run, each with its own server (default %(default)s)")
    how.add_argument("--worker-index", type=int, default=0, help="which of them this one is, 0 to --workers - 1")
    how.add_argument("--retry-invalid", action="store_true",
                     help="run again this worker's cells that raised, but for a NaN or Inf action, the policy's own "
                          "failure")
    how.add_argument("--max-consecutive-errors", type=int, default=3,
                     help="stop after this many cells in a row that raised for a reason --retry-invalid runs again "
                          "(default %(default)s; 0: never)")
    how.add_argument("--accept-binding-change", nargs="+", metavar="FIELD", default=[],
                     help="go on, as an experiment, although these fields of the server, kernel or renderer differ "
                          "from the run root's or the --healthy-from root's")
    policy = parser.add_argument_group("the policy server")
    policy.add_argument("--policy-host", default="127.0.0.1", help="default %(default)s")
    policy.add_argument("--policy-port", type=int, default=9000, help="default %(default)s")
    policy.add_argument("--policy-timeout", type=float, default=600.0,
                        help="how many seconds the server may send nothing while a reply is due (default %(default)g)")
    policy.add_argument("--model-id", help="the model id it must declare")
    policy.add_argument("--model-revision", help="the revision of the weights it must declare")
    policy.add_argument("--inventory-sha256",
                        help="the digest of its checkpoint directory, which it prints when it is ready")
    policy.add_argument("--checkpoint-sha256", help="for a one-file checkpoint, the file's sha256")
    return parser.parse_args()


def check_arguments(args) -> None:
    """Refuse flags that do not fit together."""
    from mail_bench.run.runbinding import HEALTHY_SOURCE_FILE

    def refuse(message: str) -> None:
        raise SystemExit(f"run.py: {message}")

    if args.suite and args.platform != "libero":
        refuse("--suite names a LIBERO suite; drop it")
    if args.length_ms and args.track not in ("stale", "burst"):
        refuse("--length-ms belongs to --track stale and --track burst; drop it")
    if args.available_rate is not None and args.track != "burst":
        refuse("--available-rate belongs to --track burst; drop it")
    if not 0 < args.policy_timeout < float("inf"):
        refuse("--policy-timeout is a number of seconds above 0")
    if args.healthy_from and not os.path.isdir(args.healthy_from):
        refuse(f"--healthy-from: there is no run root {args.healthy_from}" + (
            f"; {args.run_root} holds its healthy phase already: drop --healthy-from" if os.path.isfile(
                args.run_root / HEALTHY_SOURCE_FILE) else ""))
    if os.path.exists(args.run_root) and not os.path.isdir(args.run_root):
        refuse(f"--run-root {args.run_root} is a file; give a directory")
    if os.path.islink(args.run_root / "cells"):
        refuse(f"{args.run_root / 'cells'} is a link; a run root holds its cells itself")
    if args.official:
        moved = [flag for flag, given in (
            ("--tasks", args.tasks), ("--episodes", args.episodes), ("--onsets", args.onsets),
            ("--length-ms", args.length_ms), ("--available-rate", args.available_rate)) if given is not None]
        if moved:
            refuse(f"--official fixes the tasks, scenes, onsets and lengths; drop {', '.join(moved)}")
        if args.evaluation_scenes_used is None:
            refuse("--official needs --evaluation-scenes-used: none, selection, tuning or training")
        if args.platform == "robocasa365" and args.evaluation_scenes_used != "none":
            refuse("on RoboCasa365 only a policy built without the frozen scenes is ranked (--evaluation-scenes-used "
                   "none); drop --official to run an experiment")
        if not args.model_revision or not (args.inventory_sha256 or args.checkpoint_sha256):
            refuse("--official needs --model-revision and --inventory-sha256 (or --checkpoint-sha256)")
        if args.track is None and args.healthy_from:
            refuse("--official runs the main grid's own healthy phase; drop --healthy-from")
        if args.track and not args.healthy_from and not os.path.isfile(args.run_root / HEALTHY_SOURCE_FILE):
            refuse("--official --track runs on the main grid's healthy phase: give --healthy-from")


def resolve_form(args, control_hz: float):
    from mail_bench.scenes.suite import ranked_form

    ranked = ranked_form(args.track)
    form = dataclasses.replace(
        ranked, onsets=tuple(args.onsets or ranked.onsets), lengths_ms=tuple(args.length_ms or ranked.lengths_ms),
        available_rate=ranked.available_rate if args.available_rate is None else args.available_rate)
    if not all(0 <= onset < 1 for onset in form.onsets) or len({f"{o:.2f}" for o in form.onsets}) != len(form.onsets):
        raise SystemExit("run.py: --onsets are fractions from 0 up to 1, different to two decimals")
    if not all(0 < ms < float("inf") for ms in form.lengths_ms) or (
            form.lengths_ms and len(form.steps(control_hz)) != len(form.lengths_ms)):
        raise SystemExit(f"run.py: --length-ms are above 0 and different in control steps of {1000 / control_hz:g} ms")
    if form.available_rate is not None and not 0 <= form.available_rate <= 1:
        raise SystemExit("run.py: --available-rate is a probability")
    return form


def select_units(args) -> tuple[tuple[str, int], ...]:
    """The run's (task, scene) units, in the suite's order."""
    from mail_bench.scenes.suite import horizons, libero_suites, suite

    frozen, scenes = tuple(horizons(args.platform)), range(suite(args.platform)["scenes_per_task"])
    offered = libero_suites()[args.suite] if args.suite else frozen
    unknown = sorted(set(args.tasks or ()) - set(offered))
    if unknown:
        raise SystemExit(f"run.py: --tasks {' '.join(unknown)}: the tasks are {', '.join(offered)}")
    if not set(args.episodes or ()) <= set(scenes):
        raise SystemExit(f"run.py: --episodes are 0 to {scenes[-1]}")
    return tuple((task, episode) for task in offered if args.tasks is None or task in args.tasks
                 for episode in scenes if args.episodes is None or episode in args.episodes)


def run(args) -> None:
    if os.environ.setdefault("MUJOCO_GL", "egl") == "egl":
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        # robosuite renders on this GPU; MuJoCo's own context, which names the renderer, would take the first.
        visible = os.environ.get("CUDA_VISIBLE_DEVICES")
        if visible is not None and (first := visible.split(",")[0].strip()).isdigit():
            os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", first)
        elif visible or (visible is not None and "MUJOCO_EGL_DEVICE_ID" not in os.environ):
            raise SystemExit(f"run.py: robosuite reads EGL's device from CUDA_VISIBLE_DEVICES, which is {visible!r}: "
                             "unset it, and name the device with MUJOCO_EGL_DEVICE_ID (docs/REFERENCE_ENVIRONMENT.md)")

    from mail_bench.kernel.cellerrors import first_line, retry_invalid
    from mail_bench.kernel.manifest import PROTOCOL_VERSION, semantic_sha256
    from mail_bench.kernel.runner import RunnerConfig
    from mail_bench.kernel.semantic_states import platform_cameras
    from mail_bench.platforms import scene_adapter
    from mail_bench.policy_api import GenericSocketPolicyAdapter
    from mail_bench.run import start
    from mail_bench.run.cells import CellRunner, Grid
    from mail_bench.run.io import RootError, write_json
    from mail_bench.run.runbinding import bind, binding_digest, check_binding, run_binding
    from mail_bench.run.runlock import writer_lock
    from mail_bench.run.runtime import collect_runtime_fingerprint
    from mail_bench.run.sharing import HEALTHY_SOURCE_FILE, copy_healthy_phase, healthy_phase
    from mail_bench.scenes.bank import FROZEN, SceneBank, frozen_digest
    from mail_bench.scenes.suite import dataset_authorization_hash, horizons, suite

    start.require_clean_worktree(ROOT)
    root, adapter, frozen = args.run_root, scene_adapter(args.platform), suite(args.platform)
    package = {"robocasa365": "robocasa", "libero": "libero"}[args.platform]
    if importlib.util.find_spec(package) is None:
        raise RootError(f"--platform {args.platform} needs {package} (docs/REFERENCE_ENVIRONMENT.md)")
    if args.official and frozen_digest(args.platform) != FROZEN[args.platform]:
        raise RootError("configs/ or scene_bank/ is not this release's: a run on settings of its own is an experiment; "
                        "drop --official")
    form, units = resolve_form(args, frozen["control_hz"]), select_units(args)
    tasks, episodes = list(dict.fromkeys(task for task, _ in units)), sorted({episode for _, episode in units})
    mine = start.share_of(units, workers=args.workers, worker_index=args.worker_index)
    if args.workers > 1:
        print(f"worker {args.worker_index} of {args.workers}: {len(mine)} of the run's {len(units)} scenes", flush=True)
    bank = SceneBank(args.scene_bank, args.platform)
    bank.verify(mine)

    policy = GenericSocketPolicyAdapter(
        host=args.policy_host, port=args.policy_port, timeout_seconds=args.policy_timeout,
        environment_cameras=platform_cameras(args.platform),
        expected_identity={key: getattr(args, key) for key in
                           ("model_id", "model_revision", "inventory_sha256", "checkpoint_sha256")})
    try:
        identity = policy.connect()
    except (OSError, RuntimeError, ValueError, OverflowError) as error:
        raise RootError(f"the policy server: {type(error).__name__}: {error}")
    declaration = start.resolve_runtime_contract(
        identity, platform=args.platform, cameras=platform_cameras(args.platform), action_dimension=adapter.ACTION_DIM,
        suite=args.suite if args.platform == "libero" else frozen["suite_id"])

    # The measurement, part of every cell's key.
    method = {
        "model_id": declaration.model_id,
        "suite": f"{frozen['suite_id']}:{args.suite}" if args.suite else frozen["suite_id"],
        "policy_visible_cameras": declaration.policy_visible_cameras,
        "availability_consumed_by_policy": declaration.availability_consumed_by_policy,
        "predicted_action_chunk": declaration.predicted_action_chunk,
        "native_execution_horizon": declaration.native_execution_horizon,
        "reset_semantics": declaration.reset_semantics,
        "training_regime": declaration.training_regime,
        "training_disclosure": dict(declaration.training_disclosure),
        "execution_profile": "native",
    }
    # One step cap for the whole suite; a task's own horizon ends its episodes.
    config = RunnerConfig(max_environment_steps=max(horizons(args.platform).values()),
                          max_actions_per_query=declaration.native_execution_horizon)
    measurement = {"method_id": declaration.model_id, "checkpoint_hash": declaration.checkpoint_sha256,
                   "method_config_hash": semantic_sha256(method), "runner_config_hash": semantic_sha256(config),
                   "dataset_authorization_hash": dataset_authorization_hash(args.platform)}
    grid = Grid(platform=args.platform, form=form, measurement=measurement,
                split_of=lambda task, episode: bank.episode(task, episode).split)

    # Every refusal comes before anything is written.
    try:
        importlib.import_module("robosuite")
    except Exception as error:  # noqa: BLE001 - a missing graphics library may raise anything
        raise RootError(f"robosuite does not load with MUJOCO_GL={os.environ['MUJOCO_GL']} ({type(error).__name__}: "
                        f"{first_line(error)}): egl needs the EGL library of the GPU's driver, osmesa (for LIBERO "
                        "alone) the OSMesa library")
    fingerprint = collect_runtime_fingerprint(ROOT, simulator=True)
    if args.official:
        adapter.check_installed(fingerprint)
    scenes_used = args.evaluation_scenes_used or "undeclared"
    binding = run_binding(identity, fingerprint, {
        "platform": args.platform, **method, "checkpoint_sha256": declaration.checkpoint_sha256,
        "official": args.official, "evaluation_scenes_used": scenes_used, "tasks": tasks, "episodes": episodes,
        "track": form.track, "fault_mode": form.mode, "onsets": sorted(form.onsets),
        "lengths_ms": sorted(form.lengths_ms), "available_rate": form.available_rate})
    accept = args.accept_binding_change
    check_binding(root, binding, accept)
    shared = healthy_phase(args.healthy_from, root, {unit: grid.file(grid.healthy(*unit)) for unit in units}, binding,
                           accept) if args.healthy_from else None
    phase = "fault" if args.phase == "all" and (shared or (root / HEALTHY_SOURCE_FILE).is_file()) else args.phase
    run_before = mine if phase == "fault" and not shared else ()
    lacking = [unit for unit in run_before if grid.read(root, grid.healthy(*unit)) is None]
    if lacking:
        raise RootError(f"{lacking[0][0]} episode {lacking[0][1]} has no healthy cell in {root}: " + (
            "give --healthy-from again" if (root / HEALTHY_SOURCE_FILE).is_file() else "run its healthy phase first"))

    with writer_lock(root, args.worker_index, args.workers):
        outcome, binding = bind(root, binding, accept)
        print(f"run binding: {outcome}", flush=True)
        if shared:
            copy_healthy_phase(args.healthy_from, root, shared)
            print(f"healthy phase shared from {args.healthy_from}: {len(shared['cells'])} cells", flush=True)
        if args.retry_invalid:
            moved, where = retry_invalid(root, mine, phase)
            print(f"--retry-invalid: {moved} cell(s) to run again" + (f", moved to {where}/" if moved else ""),
                  flush=True)
        cells = CellRunner(
            root, grid, open_scene=lambda task, episode: adapter.open(bank, task, episode), policy=policy,
            config=config, run_binding_sha256=binding_digest(binding),
            max_consecutive_errors=args.max_consecutive_errors)
        try:
            cells.run(mine, phase)
        finally:
            policy.close()
            cells.close()
        certificate = root / f"certificate_{phase}_worker{args.worker_index}.json"
        write_json({
            "phase": phase,
            "protocol_version": PROTOCOL_VERSION,
            "measurement_identity": measurement,
            "evaluation_scenes_used": scenes_used,
            "leaderboard_eligible": args.official,
            "runtime": {
                "worker_index": args.worker_index, "workers": args.workers,
                "track": form.track and {"track": form.track}, "runtime_fingerprint": fingerprint,
                "policy_server_identity": identity, "run_binding_sha256": binding_digest(binding)},
        }, certificate)
    print(f"certificate={certificate}", flush=True)


def main() -> None:
    if sys.stdout:  # for a terminal that cannot show a character
        sys.stdout.reconfigure(errors="backslashreplace")
    args = parse_args()
    check_arguments(args)
    if args.platform == "libero":           # before anything imports numpy
        from mail_bench.run.blas import pin

        pin()
    from mail_bench.kernel.cellerrors import FatalRunError
    from mail_bench.run.io import RootError
    from mail_bench.scenes.bank import SceneBankError

    try:
        run(args)
    except KeyboardInterrupt:
        print("run.py: stopped; the same command goes on", file=sys.stderr, flush=True)
        # Ended by the signal, so that a shell's loop ends too.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGINT)
    except (RootError, FatalRunError, SceneBankError, OSError) as error:  # the cells written so far stay
        raise SystemExit(f"run.py: {error}")


if __name__ == "__main__":
    main()
