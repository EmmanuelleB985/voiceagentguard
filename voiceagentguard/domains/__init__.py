"""Domain registry and task loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from .base import Domain, Task
from .retail import RetailDomain
from .airline import AirlineDomain
from .telecom import TelecomDomain

_REGISTRY = {
    "retail": RetailDomain,
    "airline": AirlineDomain,
    "telecom": TelecomDomain,
}


def get_domain(name: str) -> Domain:
    if name not in _REGISTRY:
        raise KeyError(f"unknown domain '{name}'. options: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def available_domains() -> list[str]:
    return sorted(_REGISTRY)


_REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _resolve_tasks_dir(tasks_dir: str | Path) -> Path:
    """Find the tasks directory.

    Prefer the path as given (relative to the current working directory) so a
    user can point at their own task suite, but fall back to the suite bundled
    at the repository root so the ``vag`` command works from any directory.
    """
    given = Path(tasks_dir)
    if given.exists():
        return given
    bundled = _REPO_ROOT / "tasks"
    if bundled.exists():
        return bundled
    return given


def load_tasks(domain: str, tasks_dir: str | Path = "tasks") -> list[Task]:
    path = _resolve_tasks_dir(tasks_dir) / f"{domain}.json"
    if not path.exists():
        raise FileNotFoundError(f"no task file at {path}")
    raw = json.loads(path.read_text())
    return [Task(domain=domain, **t) for t in raw]


def load_all_tasks(domains: Iterable[str], tasks_dir: str | Path = "tasks") -> list[Task]:
    out: list[Task] = []
    for d in domains:
        out.extend(load_tasks(d, tasks_dir))
    return out


__all__ = [
    "Domain", "Task", "get_domain", "available_domains",
    "load_tasks", "load_all_tasks",
    "RetailDomain", "AirlineDomain", "TelecomDomain",
]
