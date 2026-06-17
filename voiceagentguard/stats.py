"""Lightweight statistics helpers for reporting with statistical power.

No SciPy dependency: a normal-approximation two-proportion test and a
nonparametric bootstrap are enough for the rate metrics reported here.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass


def _phi(z: float) -> float:
    """Standard normal CDF via the error function."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


@dataclass
class ProportionComparison:
    p_treat: float          # rate in the treatment group (e.g. guarded)
    p_control: float        # rate in the control group (e.g. base)
    diff: float             # p_treat - p_control
    diff_ci: tuple[float, float]
    z: float
    p_value: float          # two-sided
    n_treat: int
    n_control: int

    def describe(self, name: str) -> str:
        lo, hi = self.diff_ci
        sig = "significant" if self.p_value < 0.05 else "not significant"
        return (f"{name}: {self.p_treat:.3f} vs {self.p_control:.3f}  "
                f"(Δ={self.diff:+.3f}, 95% CI [{lo:+.3f}, {hi:+.3f}], "
                f"z={self.z:.2f}, p={self.p_value:.2e}, {sig})")


def two_proportion_test(k_treat: int, n_treat: int,
                        k_control: int, n_control: int) -> ProportionComparison:
    """Two-sided z-test for the difference of two proportions, with a 95% CI."""
    p1 = k_treat / n_treat if n_treat else 0.0
    p2 = k_control / n_control if n_control else 0.0
    diff = p1 - p2
    # pooled SE for the hypothesis test
    p_pool = (k_treat + k_control) / (n_treat + n_control) if (n_treat + n_control) else 0.0
    se_pool = math.sqrt(p_pool * (1 - p_pool) * (1 / n_treat + 1 / n_control)) \
        if n_treat and n_control else 0.0
    z = diff / se_pool if se_pool > 0 else (0.0 if diff == 0 else math.inf)
    p_value = 2 * (1 - _phi(abs(z))) if math.isfinite(z) else 0.0
    # unpooled SE for the confidence interval (Wald)
    se_wald = math.sqrt(p1 * (1 - p1) / n_treat + p2 * (1 - p2) / n_control) \
        if n_treat and n_control else 0.0
    ci = (diff - 1.96 * se_wald, diff + 1.96 * se_wald)
    return ProportionComparison(p1, p2, diff, ci, z, p_value, n_treat, n_control)


def bootstrap_ci(values: list[float], n_boot: int = 2000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of 0/1 (or real) values."""
    if not values:
        return (0.0, 0.0)
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        s = sum(values[rng.randrange(n)] for _ in range(n))
        means.append(s / n)
    means.sort()
    lo = means[int((alpha / 2) * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return (lo, hi)
