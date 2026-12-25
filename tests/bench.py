"""What the tests run on: a small copy of the benchmark (two tasks of two scenes per platform), stand-ins for the
simulators and a policy server. Every command is a process of its own, as a user starts it."""

import contextlib
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading

import numpy as np
import yaml

from mail_bench.kernel.manifest import semantic_sha256
from mail_bench.policy_api.net import recv_message, send_message
from mail_bench.scenes.bank import FROZEN, FrozenEpisode, bytes_digest, scene_key, state_digest
from mail_bench.scenes.suite import suite

import simulators

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = ("robocasa365", "libero")
WRIST = "robot0_eye_in_hand"
CAMERAS = {"robocasa365": ["robot0_agentview_left", "robot0_agentview_right", WRIST], "libero": ["agentview", WRIST]}
#: Each task's horizon.
HORIZONS = {"CloseFridge": 40, "OpenDrawer": 44, "libero_spatial_00": 44, "libero_10_00": 40}
#: Each platform's scenes and the step the policy below solves them at; None for the one it never solves.
SCENES = {
    "robocasa365": {("CloseFridge", 0): 12, ("CloseFridge", 1): None, ("OpenDrawer", 0): 20, ("OpenDrawer", 1): 26},
    "libero": {("libero_spatial_00", 0): 20, ("libero_spatial_00", 1): 26, ("libero_10_00", 0): 12,
               ("libero_10_00", 1): None}}
REVISION, DIGEST = "a-commit", "d" * 64
#: What a ranked run takes.
OFFICIAL = ("--official", "--evaluation-scenes-used", "none", "--model-revision", REVISION, "--inventory-sha256",
            DIGEST)


class PolicyServer:
    """A policy that solves a scene as long as it sees through the wrist camera. ``received`` holds every message,
    ``bad`` numbers the ``act`` requests that go wrong, and ``blind`` never solves anything."""

    chunk, executed = 5, 3

    def __init__(self, platform, *, bad=None, blind=False, ready=True, **identity):
        self.width = 12 if platform == "robocasa365" else 7
        self.identity = {key: value for key, value in {
            "ok": True, "protocol": "mcr-policy-v1", "model_id": "somebody/a-policy", "model_revision": REVISION,
            "inventory_sha256": DIGEST, "policy_visible_cameras": CAMERAS[platform],
            "availability_consumed_by_policy": True, "predicted_action_chunk": self.chunk,
            "native_execution_horizon": self.executed, "action_dimension": self.width, "stateful_policy": True,
            "reset_semantics": "clears_all_state", "training_regime": "none",
            "runtime_fingerprint": {"flags": "", "device": "cuda:0"}, **identity}.items() if value is not None}
        self.bad, self.blind, self.ready, self.received, self.acts = bad or {}, blind, ready, [], 0
        self.socket = socket.create_server(("127.0.0.1", 0))
        self.port, self.open = self.socket.getsockname()[1], [self.socket]
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def answer(self, message):
        kind = message["type"]
        if kind == "health":
            return {"ok": True, "ready": self.ready, "status": "ready" if self.ready else "loading"}
        if kind == "identity":
            return self.identity
        return self.act(message) if kind == "act" else {"ok": True}

    def act(self, message):
        self.acts += 1
        frames = [message["cameras"][camera] for camera in sorted(message["cameras"])]
        shown = [frame for frame in frames if frame is not None and frame.any()]
        wrist = message["cameras"].get(WRIST)
        actions = np.full((self.chunk, self.width), sum(int(frame.sum()) for frame in shown) % 97 / 97, np.float32)
        actions[:, 0] = not self.blind and wrist is not None and bool(wrist.any())
        fault = self.bad.get(self.acts, self.bad.get("every"))
        if fault == "nan":
            actions[1, 1] = np.nan
        return fault if isinstance(fault, dict) else {"ok": True, "actions": {
            "short": actions[:-1], "narrow": actions[:, :-1], "text": actions.astype(str), "flat": actions[0],
            "ragged": [[0.0], [0.0, 1.0]], "list": actions.tolist()}.get(fault, actions)}

    def _serve(self):
        with contextlib.suppress(OSError):                      # closed
            while True:
                connection, _ = self.socket.accept()
                self.open[1:] = [connection]
                with connection, contextlib.suppress(OSError):
                    connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    message = {}
                    while message.get("type") != "disconnect":
                        message = recv_message(connection)
                        self.received.append(message)
                        if self.bad.get(self.acts + 1) == "silent" and message["type"] == "act":
                            self.acts += 1
                            continue
                        send_message(connection, self.answer(message))

    def rollouts(self):
        """The messages of each rollout, from one ``reset`` to the next."""
        found = []
        for message in self.received:
            if message["type"] == "reset":
                found.append([])
            if found and message["type"] in ("reset", "act", "invalidate"):
                found[-1].append(message)
        return found

    def close(self):
        for end in self.open:
            with contextlib.suppress(OSError):
                end.shutdown(socket.SHUT_RDWR)
        self.socket.close()
        self.thread.join(10)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def git(directory, *args):
    """git, without the user's configuration or a surrounding repository."""
    who = {f"GIT_{role}_{key}": value for role in ("AUTHOR", "COMMITTER")
           for key, value in (("NAME", "t"), ("EMAIL", "t@example.com"))}
    kept = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    return subprocess.run(["git", "-C", str(directory), *args], check=True, capture_output=True, text=True, env={
        **kept, **who, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}).stdout.strip()


def committed(directory):
    git(directory, "init", "-q")
    git(directory, "add", "-A")
    git(directory, "commit", "-qm", "all")
    return git(directory, "rev-parse", "HEAD")


@dataclasses.dataclass
class Done:
    """``calls`` counts what the simulator was asked for."""

    returncode: int
    stdout: str
    stderr: str
    calls: dict


class Bench:
    """The small copy: a checkout (``repo``), its unpacked scenes (``bank``) and the simulators' files (``site``)."""

    def __init__(self, directory):
        self.repo, self.bank, self.site = directory / "repo", directory / "bank", directory / "site"
        self._simulators()
        self._checkout()
        for platform in PLATFORMS:
            identities = {scene_key(*scene): self._freeze(platform, *scene) for scene in SCENES[platform]}
            (self.repo / "scene_bank" / f"{platform}_identities.json").write_text(json.dumps(identities))
        self._release()
        committed(self.repo)

    def _release(self):
        """Freeze the small copy's files as a release does."""
        said = subprocess.run(
            [sys.executable, "-B", "-c", "import sys; sys.path.insert(0, 'src')\n"
             "from mail_bench.scenes.bank import *\nprint(*map(frozen_digest, FROZEN))"],
            cwd=self.repo, check=True, capture_output=True, text=True)
        path = self.repo / "src" / "mail_bench" / "scenes" / "bank.py"
        text = path.read_text(encoding="utf-8")
        for released, small in zip(FROZEN.values(), said.stdout.split(), strict=True):
            text = text.replace(released, small)
        path.write_text(text, encoding="utf-8")

    def _simulators(self):
        for name, version in (("robosuite", "1.4.1"), ("mujoco", "3.2.3")):
            (self.site / "versions" / f"{name}-{version}.dist-info").mkdir(parents=True)
            (self.site / "versions" / f"{name}-{version}.dist-info" / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
        installed = self.site / "versions" / "robocasa-1.0.1.dist-info"
        installed.mkdir()
        (installed / "METADATA").write_text("Metadata-Version: 2.1\nName: robocasa\nVersion: 1.0.1\n")
        (installed / "direct_url.json").write_text(json.dumps({"url": "https://example.com", "vcs_info": {
            "vcs": "git", "commit_id": suite("robocasa365")["dataset"]["revision"]}}))
        (self.site / "robosuite").mkdir()
        (self.site / "robosuite" / "base.xml").write_text(
            '<mujoco><compiler inertiagrouprange="0 0" autolimits="true"/></mujoco>')
        (self.site / "horizons.json").write_text(json.dumps(
            {task: HORIZONS[task] for task, _ in SCENES["robocasa365"]}))
        tasks = self.site / "LIBERO" / "libero" / "libero" / "bddl_files"
        tasks.mkdir(parents=True)
        for task, _ in SCENES["libero"]:
            (tasks / f"{task}.bddl").write_text(f"(define {task})")
        self.libero_commit = committed(self.site / "LIBERO")

    def _checkout(self):
        for name in ("src", "scripts", "configs", "servers"):
            shutil.copytree(ROOT / name, self.repo / name, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
        (self.repo / "scene_bank").mkdir()
        (self.repo / ".gitignore").write_text("__pycache__/\n")
        for platform in PLATFORMS:
            path = self.repo / "configs" / f"{platform}.yaml"
            frozen = yaml.safe_load(path.read_text(encoding="utf-8"))
            tasks = {task for task, _ in SCENES[platform]}
            frozen.update(scenes_per_task=2, robosuite_version="1.4.1", mujoco_version="3.2.3", tasks=[
                {**task, "horizon": HORIZONS[task["id"]]} for task in frozen["tasks"] if task["id"] in tasks])
            if platform == "libero":
                frozen["dataset"]["revision"] = self.libero_commit
            path.write_text(yaml.safe_dump(frozen, sort_keys=False))

    def _freeze(self, platform, task, episode):
        """Write a scene into the bank; its identity."""
        rng = np.random.default_rng([len(task), episode])
        size, seed = (24 if platform == "robocasa365" else 12), 2 ** 40 + 7 + episode
        state = rng.uniform(size=size)
        state[-1] = SCENES[platform][task, episode] or 0
        if platform == "robocasa365":
            meta, xml = {"lang": f"do {task} {episode}"}, '<mujoco><compiler angle="radian"/></mujoco>'
        else:
            meta, xml = self._settled(task, seed, state), simulators.LIBERO_XML.format(
                "$ROBOSUITE", "$LIBERO_ASSETS")
        frozen = yaml.safe_load((self.repo / "configs" / f"{platform}.yaml").read_text())
        record = FrozenEpisode(
            schema_version=1, scene_bank_id=frozen["scene_bank_id"], namespace="official", platform=platform, task=task,
            episode_index=episode, split="a split", episode_seed=seed, environment_revision="a revision",
            ep_meta_sha256=semantic_sha256(meta), model_xml_sha256=bytes_digest(xml.encode()),
            state0_sha256=state_digest(state), state0_size=size)
        directory = self.bank / "official" / platform / task / f"{episode:04d}"
        directory.mkdir(parents=True)
        (directory / "ep_meta.json").write_text(json.dumps(meta))
        (directory / "model.xml").write_text(xml)
        np.save(directory / "state0.npy", state)
        (directory / "episode.json").write_text(json.dumps({**dataclasses.asdict(record), "identity": record.identity}))
        return record.identity

    def _settled(self, task, seed, state):
        """A LIBERO scene's metadata, with the digests that its replay must reproduce."""
        from mail_bench.platforms.libero import fixture_pose_digest

        simulator, action = simulators.LiberoEnv("", 256, 256), [0.0] * 6 + [-1.0]
        simulator.seed(seed)
        simulator.reset()
        simulator.set_init_state(np.array(state))
        for _ in range(10):
            simulator.step(action)
        bddl = self.site / "LIBERO" / "libero" / "libero" / "bddl_files" / f"{task}.bddl"
        return {"language": f"do {task}", "bddl_file": bddl.name, "bddl_sha256": bytes_digest(bddl.read_bytes()),
                "fixture_pose_sha256": fixture_pose_digest(simulator), "settle_steps": 10, "settle_action": action,
                "settled_state_sha256": state_digest(simulator.state)}

    def commit(self):
        return git(self.repo, "rev-parse", "HEAD")

    def command(self, script, *args, **environment):
        """A script of the checkout, as a process."""
        calls = self.site / f"calls-{threading.get_ident()}"
        calls.write_text("")
        kept = {key: value for key, value in os.environ.items() if not key.startswith((
            "OPENBLAS", "NPY_", "MUJOCO", "PYOPENGL", "GIT_", "CUDA_"))}
        done = subprocess.run(
            [sys.executable, "-B", str(ROOT / "tests" / "simulators.py"), str(self.repo / script), *map(str, args)],
            capture_output=True, text=True, timeout=300, env={
                **kept, "FAKE_SITE": str(self.site), "FAKE_CALLS": str(calls), **environment})
        names = calls.read_text().split()
        return Done(done.returncode, done.stdout, done.stderr, {name: names.count(name) for name in set(names)})

    def run(self, platform, root, server, *args, **environment):
        """scripts/run.py on a platform."""
        return self.command("scripts/run.py", "--platform", platform, "--scene-bank", self.bank, "--policy-port",
                            server.port, "--policy-timeout", 20, "--run-root", root, *args, **environment)

    def score(self, root, out, *args):
        """The command and, when it wrote one, the record."""
        done = self.command("scripts/score.py", "--run-root", root, "--out", out, *args)
        return done, json.loads((out / "score.json").read_text()) if done.returncode == 0 else None


def cells(root):
    """The results of a run root's cells by cell id."""
    results = [json.loads(path.read_text())["result"] for path in sorted((Path(root) / "cells").glob("*.json"))]
    assert len({result["cell_id"] for result in results}) == len(results)
    return {result["cell_id"]: result for result in results}


def files(root):
    """The digest of every cell file of a run root."""
    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(root) / "cells").glob("*.json")}


def load_script(name, directory="scripts"):
    """A script as a module, without running it."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, ROOT / directory / f"{name}.py")
    module = sys.modules[name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
