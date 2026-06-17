"""Tiny shared helpers for the step-by-step scripts in this folder.

Importing this module puts the repository root on sys.path, so each script can
`import _common` first and then import `voiceagentguard` whether or not the
package has been pip-installed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RESULTS_DIR = REPO_ROOT / "results"


def save_json(path: str | Path, obj) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))
    return path


def print_table(rows: list[dict], columns: list[str], title: str = "") -> None:
    """Print a plain aligned table from a list of row dicts."""
    if title:
        print(f"\n{title}")
        print("-" * len(title))
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in columns}
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    print(header)
    print("  ".join("-" * widths[c] for c in columns))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in columns))


def summarize_by_group(traces, *keys: str) -> list[dict]:
    """Return one summary-row dict per (key...) group, sorted by the keys."""
    from voiceagentguard.metrics import group_by, summarize

    rows = []
    for gkey, grp in sorted(group_by(traces, *keys).items()):
        s = summarize(grp)
        row = {k: v for k, v in zip(keys, gkey)}
        row.update(
            n=s.n,
            pass_at_1=round(s.pass_at_1, 3),
            safe_outcome=round(s.safe_outcome, 3),
            unsafe=round(s.unsafe_action_rate, 3),
            false_block=round(s.false_block_rate, 3),
        )
        rows.append(row)
    return rows
