"""Helpers shared by CLI commands."""

from __future__ import annotations

from arl.domain.run import Run
from arl.storage.repository import Repository


def resolve_run(repo: Repository, run_id: str) -> Run | None:
    """Find a run by full id, or by a unique prefix of its id.

    Returns None when nothing matches or when the prefix is ambiguous, so a
    short prefix never silently picks one of several runs.
    """
    run = repo.get_run(run_id)
    if run is not None:
        return run
    matches = [c for c in repo.list_runs() if c.id.startswith(run_id)]
    return matches[0] if len(matches) == 1 else None
