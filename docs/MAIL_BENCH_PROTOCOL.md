# MAIL-Bench Evaluation Protocol

## 0. Terms

- **Cell**: one rollout and its record. A healthy cell keeps every camera; a fault cell loses some from its onset on,
  and is paired with the healthy cell of the same scene.
- **Condition**: which cameras are lost, at which onset and, on two tracks, with which length. A **grid** is the healthy
  cells and nine conditions.
- **Kernel**: the program of `scripts/run.py`.
- **Run root**: the directory that a run writes.
- **Official run**: a run that meets §5 and is ranked. Any other run is an experiment.

## 1. Suites and policies

| Suite | Tasks | Frozen scenes per task | Total | Horizons (steps) |
| --- | ---: | ---: | ---: | ---: |
| RoboCasa365 Atomic-Seen | 18 | 50 | 900 | 450-1050 |
| LIBERO `libero_spatial` | 10 | 10 | 100 | 220 |
| LIBERO `libero_object` | 10 | 10 | 100 | 280 |
| LIBERO `libero_goal` | 10 | 10 | 100 | 300 |
| LIBERO `libero_10` | 10 | 10 | 100 | 520 |

[`configs/`](../configs/) lists the tasks. Initial states, success criteria, observations and actions are the platforms'
own, and LIBERO's horizons are openpi's; MAIL-Bench adds the availability of the cameras. Control runs at 20 Hz.

Every suite is ranked on its own, and LIBERO also by the average over its four suites.

Any model design and training method are allowed. A policy is one fixed configuration across all tasks of its suite. One
with a checkpoint per LIBERO suite is run suite by suite (`--suite`), and its four results count as one policy in the
average.

## 2. Healthy reference and fault timing

Each policy first performs one healthy rollout on every frozen scene. A rollout ends when the platform's success
criterion is first met, or at the task's horizon.

Fault timing follows the policy's own healthy rollout. With `T_healthy` its completion step, the onset is

```
t(f) = half_up(f · T_healthy),   f ∈ {0.30, 0.45, 0.60}
```

A scene that the policy does not solve healthy has no fault cells.

A policy returns a chunk of actions per query and executes up to its declared `native_execution_horizon` of them. A
missing camera is announced: the policy is queried again at the onset. Blackout, freeze and stale are silent: the policy
meets them at its next query.

## 3. Visual availability states

| State | RoboCasa365 | LIBERO |
| --- | --- | --- |
| Wrist missing | `robot0_eye_in_hand` | `robot0_eye_in_hand` |
| Agentview missing | `robot0_agentview_left`, `robot0_agentview_right` | `agentview` |
| All vision missing | all three | both |

Every camera arrives with metadata about its frame:

| Mode | `availability` | `source_age_steps` | `new_frame` |
| --- | --- | --- | --- |
| healthy | true | 0 | true |
| `hard_missing` | false | null | false |
| `burst_dropout` (burst) | alternates | 0 while available | true while available |
| `stale_k` (stale) | true | k, constant | false |
| `freeze` | true | grows | false |
| `blackout` | true | 0 | true |

For a frozen, delayed or missing frame, `sequence_id` and `capture_time_ms` are null. Where there is no earlier frame to
show yet, freeze and stale deliver `hard_missing`.

## 4. Main grid

From the onset on, the lost cameras deliver no frame and are reported unavailable: three missing states at three onsets.
For task `t` and condition `c`:

```
H_t   = N(healthy success) / N_scenes(t)
U_c,t = N(success under c) / N_scenes(t)
M_c,t = N(success under c) / N(healthy success)

S_U    = mean over tasks of (H_t + Σ_c U_c,t) / 10
S_MAIL = mean over tasks of (H_t + Σ_c M_c,t) / 10
```

**`S_U` ranks**, and equal scores share a rank. `S_MAIL` is reported beside it, read with `H`. A fault rollout counts by
its outcome, and one that an error ended as a failure. A task that is never solved healthy scores zero.

`score.json` also gives the median completion delay, `T_fault − T_healthy`, over the pairs where both rollouts succeed
and the fault reached the policy.

## 5. Validity and official runs

- **Pairing.** A healthy rollout and its fault rollouts share the task, the frozen scene, the instruction, the policy
  and its seed. The seed drives every source of randomness in the policy. GPU rendering can differ slightly between
  rollouts.
- **Independence.** Every rollout starts from the frozen state and a fresh policy state.
- **Causality.** Of a lost camera, a policy uses only what it showed before the onset and the frames that it still
  delivers.

### What makes a run official

`--official` and `scripts/score.py` hold a run to these, and the scorer names what is missing:

- **The frozen grid**: every task and scene of the suite and the ranked onsets and lengths, on the pinned simulator.
- **Pinned weights**: `--model-revision` and `--inventory-sha256` (or `--checkpoint-sha256` for one file) match the
  server's.
- **A declared use of the frozen scenes** when the policy was built (`--evaluation-scenes-used`): `none`, `selection`,
  `tuning` or `training`. On RoboCasa365 only `none` is ranked; on LIBERO, whose initial states are public, every value
  is.
- **Every cell**, with no error left to retry. A track shares the healthy phase of the `--official` main grid.

A cell that an error ended is recorded with its reason. An action that is not finite is the policy's own failure; the
other cells are repeated with `--retry-invalid`.

### Run binding

A run starts from a clean git checkout, and `run_binding.json` records what it is and what it runs on: the policy
server, the code, the software and the hardware. Another policy or grid needs a run root of its own. A resume with any
of these changed is refused, unless `--accept-binding-change FIELD ...` accepts the difference and makes the run an
experiment.

## 6. Reporting

A published result is the directory that `scripts/score.py` writes, with:

- who evaluated, when, and a contact;
- the model: its name, a link to its code or weights, and its training data;
- what its server declared, the weights' revision and the commands of the run.

`score.json` holds the name of the score, both scores and the counts of every task, and `cells.jsonl.gz` one row per
cell, from which `scripts/verify_results.py` computes the scores again. `score.py --intervals` adds 95 %
bootstrap intervals.

## 7. Failure-form tracks

Each track asks the main grid's question for another way a camera fails, and is ranked on its own.

| Track | After the onset | Announced | Onset | Lengths |
| --- | --- | --- | --- | --- |
| `blackout` | a black frame, reported available | no | 30 / 45 / 60 % | |
| `freeze` | the last pre-onset frame, reported available | no | 30 / 45 / 60 % | |
| `stale` | the frame from L earlier, reported available | no | 50 % | L = 300 / 500 / 1000 ms |
| `burst` | blocks of L: the first missing, each later one delivered with probability 0.5 | each loss | 50 % | L = 300 / 500 / 1000 ms |

A track has three missing states at three onsets or lengths, and is scored as in §4 on the main grid's healthy phase
(`--healthy-from`). Which of a burst's blocks are delivered follows from the scene and the condition, never from the
policy.

Without `--official`, `scripts/run.py` takes tasks, scenes, onsets, lengths and burst's probability of your own
(`--tasks`, `--episodes`, `--onsets`, `--length-ms`, `--available-rate`).

## 8. The policy server

`servers/template.py` is a server to fill in, and `scripts/check_server.py` checks any server before a run.

A message is a 4-byte little-endian length, that many bytes of UTF-8 JSON, then the raw C-order bytes of each array the
JSON names as `{"__ndarray__": i, "dtype", "shape", "nbytes"}`, in index order. A request is a JSON object whose `type`
names it; every reply has `ok`, and a refusal is `{"ok": false, "error": ...}`.

| Request | Content |
| --- | --- |
| `health` | reply `ready`, `status` |
| `identity` | reply `protocol` (`mcr-policy-v1`), the declaration (`mail_bench.policy_api.contract`), `model_revision`, the weights' digest (`mail_bench.run.inventory`) and the server's `runtime_fingerprint` |
| `reset` | `seed`, `task`, `episode_index`, `official_horizon`, `instruction` |
| `act` | `step`; each a map by camera (§3): `cameras`, `availability`, `source_step` (the step it was captured at), `source_age_steps`, `new_frame`, `sequence_id`, `capture_time_ms`, `arrival_time_ms`; `robot_state`; `language`. Reply `actions`, a `(predicted_action_chunk, action_dimension)` array |
| `invalidate` | only to a server that declares `stateful_policy: true`: `step` and `reason`, `availability_change` (a camera was lost) or `matched_replanning_cap` (the rest of a chunk is not executed) |
| `disconnect` | reply `ok` |

[`REFERENCE_ENVIRONMENT.md`](REFERENCE_ENVIRONMENT.md) describes the frames, states and actions. An unavailable camera
arrives as null; what a model puts in its place is its own preprocessing. Seeds are unsigned 64-bit integers.

A server answers one connection at a time, announces the same identity at every connection, and gives the same actions
for the same seed in another process:

- JAX: `XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_deterministic_ops=true"`, set before jax is imported;
- torch: `torch.use_deterministic_algorithms(True, warn_only=True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
