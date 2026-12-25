"""What must hold before a run starts."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from ..policy_api.contract import ContractError, PolicyDeclaration, served_suite, validate_declaration
from ..scenes.suite import libero_suites
from .io import PathLike, RootError


def require_clean_worktree(root: PathLike) -> None:
    """Refuse a changed checkout, so that a run's records name the code that ran."""
    from .runtime import CODE_DIRECTORIES, git, worktree_changes

    if not git(root, "rev-parse", "HEAD"):
        raise RootError(f"git names no commit in {root}: a run records its commit, so it needs git and a clone that "
                        "git trusts")
    if git(root, "rev-parse", "--show-prefix"):
        raise RootError(f"{root} is a directory of another repository, whose commit git names for it: run MAIL-Bench "
                        "from a clone of its own (a submodule is one)")
    changed = worktree_changes(root)
    if changed is None:
        raise RootError(f"git status failed in {root}")
    if changed:
        raise RootError(f"the benchmark's checkout has changes ({', '.join(changed[:5])}"
                        f"{', ...' if len(changed) > 5 else ''}): commit or undo them, so that the run's records name "
                        f"the code that ran (untracked files outside {', '.join(CODE_DIRECTORIES)} are fine)")


def share_of(units: Sequence[tuple[str, int]], *, workers: int, worker_index: int) -> tuple[tuple[str, int], ...]:
    """Every ``workers``-th unit, from ``worker_index`` on."""
    if workers < 1:
        raise RootError(f"--workers {workers}: it is 1 or more")
    if not 0 <= worker_index < workers:
        raise RootError(f"--worker-index {worker_index} of --workers {workers}: it is 0 to --workers - 1")
    return tuple(units[worker_index::workers])


def resolve_runtime_contract(identity: Mapping[str, Any], *, platform: str, cameras: Sequence[str],
                             action_dimension: int, suite: Optional[str]) -> PolicyDeclaration:
    """The declaration a run is executed under."""
    try:
        declaration = validate_declaration(identity, environment_cameras=cameras)
    except ContractError as error:
        raise RootError(f"the policy server's declaration: {error}") from error
    if declaration.action_dimension != action_dimension:
        raise RootError(f"the policy server declares action_dimension {declaration.action_dimension}; the platform "
                        f"executes {action_dimension}-dimensional actions")
    served = served_suite(identity, platform)
    if platform == "libero" and served not in (None, *libero_suites()):
        raise RootError(f"the policy server serves {served}; LIBERO's suites are {', '.join(libero_suites())}")
    if served not in (None, suite):
        raise RootError(f"the policy server serves {served}" + (f": give --suite {served}" if platform == "libero" else
                                                                f", this run is {suite}"))
    return declaration
