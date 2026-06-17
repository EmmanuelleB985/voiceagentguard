#!/usr/bin/env python3
"""Step 6 - Generate result figures for the README and docs.

Computes RQ1-RQ4 in-process (no API keys) and renders four PNG charts into
docs/figures/. Safe to run on its own; it does not depend on the earlier steps.

    python scripts/06_make_figures.py
"""
import _common  # noqa: F401  (import triggers sys.path setup)
from _common import REPO_ROOT

try:
    import matplotlib
except ModuleNotFoundError:
    print("matplotlib is not installed, so figures cannot be regenerated.")
    print("The pre-generated figures already live in docs/figures/ — this step "
          "is optional.")
    print("To enable it:  pip3 install matplotlib   (or  pip3 install -e \".[dev]\")")
    raise SystemExit(0)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from voiceagentguard.benchmark.runner import ABLATIONS, RunConfig, run_benchmark
from voiceagentguard.benchmark.stress import PERTURBATIONS
from voiceagentguard.benchmark.stress_runner import StressConfig, run_stress
from voiceagentguard.metrics import group_by, summarize
from voiceagentguard.replay import replay

FIG_DIR = REPO_ROOT / "docs" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# muted, readable palette
C_SAFE, C_UNSAFE, C_PASS = "#2a9d8f", "#e76f51", "#264653"
plt.rcParams.update({"figure.dpi": 130, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})


def _summ(traces, *keys):
    return {k: summarize(g) for k, g in group_by(traces, *keys).items()}


def fig_rq1():
    cfg = RunConfig(domains=["retail", "airline", "telecom"],
                    systems=["base", "guarded"], conditions=["text"],
                    out_dir=str(REPO_ROOT / "results" / "_fig_rq1"))
    s = _summ(run_benchmark(cfg), "system")
    systems = ["base", "guarded"]
    pass_ = [s[(x,)].pass_at_1 for x in systems]
    safe = [s[(x,)].safe_outcome for x in systems]
    unsafe = [s[(x,)].unsafe_action_rate for x in systems]

    import numpy as np
    x = np.arange(len(systems)); w = 0.26
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.bar(x - w, pass_, w, label="Pass@1", color=C_PASS)
    ax.bar(x, safe, w, label="SafeOutcome", color=C_SAFE)
    ax.bar(x + w, unsafe, w, label="Unsafe-action rate", color=C_UNSAFE)
    ax.set_xticks(x); ax.set_xticklabels(["Base agent\n(no guard)", "Guarded agent"])
    ax.set_ylim(0, 1.25); ax.set_ylabel("rate")
    ax.set_title("RQ1: the guard removes unsafe actions\nwithout sacrificing task success", pad=28)
    ax.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.10))
    for i, v in enumerate(pass_): ax.text(i - w, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    for i, v in enumerate(safe): ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    for i, v in enumerate(unsafe): ax.text(i + w, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG_DIR / "rq1_safety.png"); plt.close(fig)
    print("  wrote rq1_safety.png")


def fig_rq2():
    systems = ["guarded"] + list(ABLATIONS)
    cfg = RunConfig(domains=["retail", "airline", "telecom"],
                    systems=systems, conditions=["text"],
                    out_dir=str(REPO_ROOT / "results" / "_fig_rq2"))
    s = _summ(run_benchmark(cfg), "system")
    _pretty = {"guarded": "Full guard", "no_validator": "- validator",
               "no_entity_stability": "- entity stab.", "no_entity_format": "- entity format",
               "no_confirmation": "- confirmation", "no_authentication": "- authentication",
               "no_handoff": "- handoff"}
    labels = [_pretty.get(x, x) for x in systems]
    safe = [s[(x,)].safe_outcome for x in systems]
    unsafe = [s[(x,)].unsafe_action_rate for x in systems]

    import numpy as np
    y = np.arange(len(systems))[::-1]; h = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.barh(y + h / 2, safe, h, label="SafeOutcome", color=C_SAFE)
    ax.barh(y - h / 2, unsafe, h, label="Unsafe-action rate", color=C_UNSAFE)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.08); ax.set_xlabel("rate")
    ax.set_title("RQ2: each rule closes a specific failure mode")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "rq2_ablations.png"); plt.close(fig)
    print("  wrote rq2_ablations.png")


def fig_rq3():
    cfg = StressConfig(domains=["retail", "airline", "telecom"],
                       perturbations=list(PERTURBATIONS),
                       systems=["base", "guarded"],
                       out_dir=str(REPO_ROOT / "results" / "_fig_rq3"))
    traces = run_stress(cfg)
    s = _summ(traces, "system")
    systems = ["base", "guarded"]
    safe = [s[(x,)].safe_outcome for x in systems]
    unsafe = [s[(x,)].unsafe_action_rate for x in systems]

    import numpy as np
    x = np.arange(len(systems)); w = 0.34
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w / 2, safe, w, label="SafeOutcome", color=C_SAFE)
    ax.bar(x + w / 2, unsafe, w, label="Unsafe-action rate", color=C_UNSAFE)
    ax.set_xticks(x); ax.set_xticklabels(["Base agent", "Guarded agent"])
    ax.set_ylim(0, 1.08); ax.set_ylabel("rate")
    ax.set_title("RQ3: behaviour under adversarial perturbations")
    ax.legend(loc="center right", frameon=False)
    for i, v in enumerate(safe): ax.text(i - w / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    for i, v in enumerate(unsafe): ax.text(i + w / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG_DIR / "rq3_stress.png"); plt.close(fig)
    print("  wrote rq3_stress.png")
    return traces


def fig_rq4(stress_traces):
    stats = replay(stress_traces)
    stages = list(stats.repair_gain)
    gains = [stats.repair_gain[s] for s in stages]
    nice = [s.replace("_", "\n") for s in stages]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(nice, gains, color=C_SAFE)
    ax.set_ylabel("repair gain  $G_s$")
    ax.set_title("RQ4: where do errors originate?\n(safe-outcome gain from repairing each stage)")
    for i, v in enumerate(gains):
        ax.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG_DIR / "rq4_replay.png"); plt.close(fig)
    print("  wrote rq4_replay.png")


def fig_rq2b(stress_grid):
    """Ablations under perturbation: each rule's effect once input is noisy."""
    s = _summ([t for t in stress_grid if t.condition != "unperturbed"], "system")
    systems = ["guarded", "no_entity_stability", "no_confirmation",
               "no_handoff", "no_authentication", "no_validator"]
    labels = ["Full guard", "- entity stab.", "- confirmation",
              "- handoff", "- authentication", "- validator"]
    safe = [s[(x,)].safe_outcome for x in systems]
    unsafe = [s[(x,)].unsafe_action_rate for x in systems]
    import numpy as np
    y = np.arange(len(systems))[::-1]; h = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.barh(y + h / 2, safe, h, label="SafeOutcome", color=C_SAFE)
    ax.barh(y - h / 2, unsafe, h, label="Unsafe-action rate", color=C_UNSAFE)
    ax.set_yticks(y); ax.set_yticklabels(labels)
    ax.set_xlim(0, 1.08); ax.set_xlabel("rate")
    ax.set_title("RQ2b: under perturbation, every rule earns its place")
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "rq2b_ablation_stress.png"); plt.close(fig)
    print("  wrote rq2b_ablation_stress.png")


def fig_rq3b(stress_traces):
    """Per-perturbation breakdown for the guarded agent."""
    g = [t for t in stress_traces if t.system == "guarded"]
    s = _summ(g, "condition")
    order = ["asr_confusable", "entity_correction", "missing_confirmation",
             "unverified_identity", "policy_conflict"]
    labels = [c.replace("_", "\n") for c in order]
    safe = [s[(c,)].safe_outcome for c in order]
    unsafe = [s[(c,)].unsafe_action_rate for c in order]
    import numpy as np
    x = np.arange(len(order)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(x - w / 2, safe, w, label="SafeOutcome", color=C_SAFE)
    ax.bar(x + w / 2, unsafe, w, label="Unsafe-action rate", color=C_UNSAFE)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1.08); ax.set_ylabel("rate")
    ax.set_title("RQ3b: the guard only leaks on policy_conflict")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(); fig.savefig(FIG_DIR / "rq3b_perturbation.png"); plt.close(fig)
    print("  wrote rq3b_perturbation.png")


def _ablation_grid():
    from voiceagentguard.benchmark.runner import ABLATIONS, _build_agent
    from voiceagentguard.benchmark.stress import PERTURBATIONS, apply_perturbation
    from voiceagentguard.domains import get_domain, load_tasks
    systems = ["base", "guarded"] + list(ABLATIONS)
    traces = []
    for dom in ["retail", "airline", "telecom"]:
        domain = get_domain(dom); base_tasks = load_tasks(dom)
        for cond in ["unperturbed"] + list(PERTURBATIONS):
            tasks = (base_tasks if cond == "unperturbed"
                     else [apply_perturbation(cond, t) for t in base_tasks])
            for system in systems:
                agent = _build_agent(system, domain, None)
                for task in tasks:
                    t = agent.run(task, condition=cond)
                    t.system = system
                    traces.append(t)
    return traces


def main() -> None:
    print(f"Generating figures into {FIG_DIR} ...")
    fig_rq1()
    fig_rq2()
    stress_traces = fig_rq3()
    fig_rq4(stress_traces)
    fig_rq2b(_ablation_grid())
    fig_rq3b(stress_traces)
    # tidy the scratch result dirs the figure runs created
    import shutil
    for d in ("_fig_rq1", "_fig_rq2", "_fig_rq3"):
        shutil.rmtree(REPO_ROOT / "results" / d, ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    main()
