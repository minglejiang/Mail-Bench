# Changelog

## 1.1.0 (2026-12-25)

- **LIBERO**: 40 tasks x 10 frozen scenes, beside RoboCasa365.
- **Failure-form tracks**: blackout, freeze, stale and burst.
- **`S_U` ranks**, with `S_MAIL` beside it.
- **One set of commands** for both platforms: `run.py`, `score.py`, `check_server.py`, `compare_results.py`,
  `verify_results.py` and `build_leaderboard.py`.
- **`servers/template.py`**, a policy server to fill in.
- **New reference scores on RoboCasa365**, whose scenes are restored more faithfully. Compare results of the same
  release.
- **Removed**: the missing-duration and visual-recovery analyses.

Coming from 1.0.0, install the package again, start your server from `servers/template.py` and use a new run root.

## 1.0.0 (2026-09-08)

First release: 18 RoboCasa365 Atomic-Seen tasks x 50 frozen scenes, two reference policies and the scorer.
