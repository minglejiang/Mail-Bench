# Reference results

`H` is the success rate with every camera (healthy). Each condition column is the success rate over the scenes solved
healthy, averaged over tasks, with vision lost at 30, 45 and 60 % of the policy's own completion time. `S_MAIL` is the
mean of these ten columns; `S_U`, which ranks, counts the conditions over all scenes
([protocol](../docs/MAIL_BENCH_PROTOCOL.md#4-main-grid)). [`per_task.md`](per_task.md) has the counts of every task. The
paper's RoboCasa365 results are of release 1.0.0.

## RoboCasa365 Atomic-Seen

| Policy | H | Wrist .30/.45/.60 | Agentview .30/.45/.60 | All vision .30/.45/.60 | S_MAIL | S_U |
| --- | --- | --- | --- | --- | --- | --- |
| GR00T N1.5 | 0.456 | 0.181 / 0.298 / 0.417 | 0.282 / 0.326 / 0.435 | 0.061 / 0.088 / 0.134 | 0.268 | **0.155** |
| π0.5 | 0.437 | 0.110 / 0.138 / 0.206 | 0.320 / 0.360 / 0.436 | 0.024 / 0.075 / 0.173 | 0.228 | **0.144** |

## LIBERO

| Suite | Policy | H | Wrist .30/.45/.60 | Agentview .30/.45/.60 | All vision .30/.45/.60 | S_MAIL | S_U |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `libero_spatial` | GR00T N1.5 | 0.850 | 0.519 / 0.700 / 0.663 | 0.741 / 0.797 / 0.845 | 0.054 / 0.146 / 0.201 | 0.552 | **0.484** |
| `libero_spatial` | π0.5 | 1.000 | 0.120 / 0.420 / 0.700 | 0.620 / 0.670 / 0.770 | 0.000 / 0.000 / 0.000 | 0.430 | **0.430** |
| `libero_object` | GR00T N1.5 | 0.950 | 0.393 / 0.763 / 0.879 | 0.825 / 0.908 / 0.968 | 0.055 / 0.138 / 0.348 | 0.623 | **0.593** |
| `libero_object` | π0.5 | 0.980 | 0.100 / 0.718 / 0.840 | 0.857 / 0.810 / 0.860 | 0.000 / 0.010 / 0.010 | 0.518 | **0.509** |
| `libero_goal` | π0.5 | 0.970 | 0.100 / 0.460 / 0.722 | 0.755 / 0.766 / 0.754 | 0.100 / 0.120 / 0.120 | 0.487 | **0.479** |
| `libero_goal` | GR00T N1.5 | 0.800 | 0.221 / 0.376 / 0.509 | 0.768 / 0.814 / 0.850 | 0.033 / 0.050 / 0.080 | 0.450 | **0.393** |
| `libero_10` | GR00T N1.5 | 0.720 | 0.245 / 0.327 / 0.416 | 0.212 / 0.447 / 0.553 | 0.000 / 0.000 / 0.000 | 0.292 | **0.251** |
| `libero_10` | π0.5 | 0.910 | 0.033 / 0.100 / 0.089 | 0.238 / 0.435 / 0.646 | 0.000 / 0.000 / 0.000 | 0.245 | **0.236** |
| Average | GR00T N1.5 | 0.830 | 0.344 / 0.542 / 0.617 | 0.637 / 0.741 / 0.804 | 0.035 / 0.084 / 0.157 | 0.479 | **0.430** |
| Average | π0.5 | 0.965 | 0.088 / 0.424 / 0.588 | 0.618 / 0.670 / 0.757 | 0.025 / 0.033 / 0.033 | 0.420 | **0.414** |

GR00T N1.5 has one checkpoint per suite, π0.5 one for all.

## Failure-form tracks

Each track is ranked on its own. A cell gives `S_MAIL` / `S_U`.

| Track | GR00T N1.5, RoboCasa365 | π0.5, `libero_spatial` | π0.5, `libero_object` | π0.5, `libero_goal` | π0.5, `libero_10` | π0.5, LIBERO average |
| --- | --- | --- | --- | --- | --- | --- |
| `blackout` | 0.286 / **0.166** | 0.433 / **0.433** | 0.522 / **0.513** | 0.500 / **0.492** | 0.253 / **0.243** | 0.427 / **0.420** |
| `freeze` | 0.302 / **0.162** | 0.211 / **0.211** | 0.249 / **0.246** | 0.242 / **0.241** | 0.101 / **0.100** | 0.201 / **0.200** |
| `stale` | 0.741 / **0.372** | 0.577 / **0.577** | 0.692 / **0.681** | 0.710 / **0.695** | 0.588 / **0.546** | 0.642 / **0.625** |
| `burst` | 0.357 / **0.200** | 0.718 / **0.718** | 0.752 / **0.738** | 0.680 / **0.666** | 0.514 / **0.485** | 0.666 / **0.652** |

## Files

Each result is a directory that `scripts/score.py` wrote, `<platform>/<policy>/` for the main grid and
`<platform>/<policy>_<track>/` for a track: `score.json` holds the scores and every task's counts, `cells.jsonl.gz` one
row per cell. `SHA256SUMS` lists the digests of all files here. GR00T N1.5's LIBERO records name the same checkpoints by
an earlier digest.

```bash
python scripts/verify_results.py                    # computes every score again from the cells
python scripts/compare_results.py results/robocasa365/groot15 results/robocasa365/pi05
```
