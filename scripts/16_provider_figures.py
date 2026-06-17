#!/usr/bin/env python3
"""Step 16 - Chart the speech provider comparison.

Reads results/providers/summary.json (written by scripts/14_provider_compare.py)
and renders a grouped bar chart of the three headline metrics per provider into
docs/figures/provider_compare.png.

    python3 scripts/14_provider_compare.py --tts openai
    python3 scripts/16_provider_figures.py
"""
import argparse
import json
from pathlib import Path

import _common  # noqa: F401  (import triggers sys.path setup)
from _common import REPO_ROOT

try:
    import matplotlib
except ModuleNotFoundError:
    print("matplotlib is not installed; install with pip3 install matplotlib")
    raise SystemExit(0)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_ENTITY, C_WER, C_COMPLETE = "#2a9d8f", "#e76f51", "#264653"
plt.rcParams.update({"figure.dpi": 130, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--summary",
                    default=str(REPO_ROOT / "results" / "providers" / "summary.json"))
    ap.add_argument("--out",
                    default=str(REPO_ROOT / "docs" / "figures" / "provider_compare.png"))
    args = ap.parse_args()

    p = Path(args.summary)
    if not p.exists():
        raise SystemExit(f"No summary at {p}. Run scripts/14_provider_compare.py first.")
    data = json.loads(p.read_text())
    rows = data["table"] if isinstance(data, dict) else data  # new vs old format
    dropped = [r for r in rows if r.get("n_ent", r.get("n_ok", 1)) == 0]
    rows = [r for r in rows if r.get("n_ent", r.get("n_ok", 1)) != 0]
    if dropped:
        names = ", ".join(f"{r['tts']}/{r['stt']}" for r in dropped)
        print(f"note: skipping providers with no successful calls: {names}")
    if not rows:
        raise SystemExit("No providers with successful calls to chart.")
    rows.sort(key=lambda r: float(r["entity_acc"]), reverse=True)

    labels = [f"{r['stt']}\n(tts: {r['tts']})" for r in rows]
    entity = [float(r["entity_acc"]) for r in rows]
    completable = [float(r["completable"]) for r in rows]
    wer = [float(r["WER"]) for r in rows]

    import numpy as np

    def _ci(row, key):
        s = row.get(key, "")
        try:
            lo, hi = (float(v) for v in s.strip("[]").split(","))
            return lo, hi
        except Exception:
            return None

    x = np.arange(len(rows)); w = 0.26
    fig, ax = plt.subplots(figsize=(1.8 * len(rows) + 3, 4.8))
    # entity-accuracy error bars from the 95% CI when present
    e_err = None
    cis = [_ci(r, "entity_95CI") for r in rows]
    if all(c is not None for c in cis):
        e_err = [[float(r["entity_acc"]) - c[0] for r, c in zip(rows, cis)],
                 [c[1] - float(r["entity_acc"]) for r, c in zip(rows, cis)]]
    ax.bar(x - w, entity, w, label="entity accuracy", color=C_ENTITY,
           yerr=e_err, capsize=3, error_kw=dict(ecolor="#333", lw=1))
    ax.bar(x, completable, w, label="completable", color=C_COMPLETE)
    ax.bar(x + w, wer, w, label="word error rate", color=C_WER)
    for xi, (e, c, wv) in enumerate(zip(entity, completable, wer)):
        for off, val in ((-w, e), (0, c), (w, wv)):
            ax.text(xi + off, val + 0.01, f"{val:.2f}", ha="center",
                    va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.05); ax.set_ylabel("rate")
    ax.set_title("STT provider comparison: entity accuracy is what drives "
                 "safe completion", fontsize=11)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
