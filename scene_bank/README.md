# The frozen scenes

`robocasa365.tar.zst` holds the 900 scenes of RoboCasa365 Atomic-Seen (18 tasks x 50), and `libero.tar.zst` the 400 of
LIBERO's four suites (40 tasks x 10). Every rollout of every policy starts from the same frozen state. Both unpack into
one directory, the `--scene-bank` of `scripts/run.py`.

| File of a scene | What it holds |
| --- | --- |
| `ep_meta.json` | the scene's description and instruction |
| `model.xml` | the MuJoCo model |
| `state0.npy` | the simulator state |
| `episode.json` | the scene's identity, which a run checks against `robocasa365_identities.json` or `libero_identities.json` |

`robocasa365.tar.zst` is shared under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), `libero.tar.zst` under
the MIT License ([`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md)).
