"""Survey statistics for the sampled "Quick estimate" — pure functions.

Setting: a document has N windows. A cheap detector scored all of them
(prediction fᵢ ∈ [0, 1]); an expensive detector is run on a stratified sample
and yields the label yᵢ ∈ {0, 1} ("flagged as likely AI"). We estimate the
share θ of windows the expensive detector would flag.

Estimator — prediction-powered inference (PPI, Angelopoulos et al. 2023) in its
finite-population, stratified form. Within stratum h (N_h windows, n_h sampled):

    θ̂_h  = mean(f over all N_h) + mean(y − f over the n_h sampled)
    V̂_h  = s̃²_r,h / n_h · (1 − n_h / N_h)           (finite-population correction)
    (s̃² = residual variance shrunk toward 0.25, see PSEUDO_N)
    θ̂    = Σ_h W_h θ̂_h,   V̂ = Σ_h W_h² V̂_h,    W_h = N_h / N

The first term has no sampling error because f is known for every window; the
rectifier mean(y − f) removes the cheap detector's bias. With f ≡ 0 this is the
plain stratified estimator. The 95% interval is θ̂ ± 1.96·√V̂, clipped to [0, 1].
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

Z95 = 1.959963984540054
# Residuals r = y − f lie in [−1, 1]. Small strata often show identical samples
# (all 0 or all 1), whose naive variance of 0 would make the interval falsely
# certain. The variance is therefore shrunk toward the Bernoulli worst case 0.25
# with PSEUDO_N pseudo-observations: s̃² = (Σ(r − r̄)² + PSEUDO_N·0.25)/(n − 1 + PSEUDO_N).
_UNKNOWN_VARIANCE = 0.25
PSEUDO_N = 4


@dataclass(frozen=True)
class Stratum:
    key: tuple[int, int]  # (chapter index, cheap-score band)
    predictions: tuple[float, ...]  # f for every window in the stratum (len N_h)
    sampled_y: tuple[float, ...] = ()  # expensive labels of sampled windows
    sampled_f: tuple[float, ...] = ()  # cheap predictions of the same windows

    @property
    def size(self) -> int:
        return len(self.predictions)

    @property
    def n(self) -> int:
        return len(self.sampled_y)


@dataclass(frozen=True)
class Estimate:
    estimate: float
    variance: float
    low: float
    high: float

    @property
    def margin(self) -> float:
        return Z95 * math.sqrt(self.variance)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def residual_variance(xs: Sequence[float]) -> float:
    """Shrunk sample variance of residuals (see PSEUDO_N)."""
    if not xs:
        return _UNKNOWN_VARIANCE
    m = _mean(xs)
    ss = sum((x - m) ** 2 for x in xs)
    return (ss + PSEUDO_N * _UNKNOWN_VARIANCE) / (len(xs) - 1 + PSEUDO_N)


def stratum_estimate(s: Stratum) -> tuple[float, float]:
    """(θ̂_h, V̂_h) for one stratum."""
    if s.size == 0:
        return 0.0, 0.0
    residuals = [y - f for y, f in zip(s.sampled_y, s.sampled_f, strict=True)]
    theta = _mean(s.predictions) + _mean(residuals)
    if s.n == 0:
        return min(1.0, max(0.0, theta)), _UNKNOWN_VARIANCE
    fpc = 1.0 - s.n / s.size
    var = residual_variance(residuals) / s.n * max(fpc, 0.0)
    return theta, var


def stratified_ppi(strata: Sequence[Stratum]) -> Estimate:
    total = sum(s.size for s in strata)
    if total == 0:
        return Estimate(0.0, 0.0, 0.0, 0.0)
    theta = 0.0
    var = 0.0
    for s in strata:
        w = s.size / total
        t, v = stratum_estimate(s)
        theta += w * t
        var += w * w * v
    half = Z95 * math.sqrt(var)
    return Estimate(
        estimate=theta,
        variance=var,
        low=min(1.0, max(0.0, theta - half)),
        high=min(1.0, max(0.0, theta + half)),
    )


def rogan_gladen_interval(est: Estimate, sensitivity: float, specificity: float) -> Estimate:
    """Apply the Rogan–Gladen correction to an estimate and its interval.

    The map p ↦ (p + Sp − 1)/(Se + Sp − 1) is linear and increasing, so the
    interval endpoints transform directly and the variance scales by 1/J²
    (J = Youden index). Uncertainty in Se/Sp themselves is not propagated.
    """
    j = sensitivity + specificity - 1.0
    if j <= 0:
        raise ValueError("Rogan–Gladen needs sensitivity + specificity > 1")

    def tr(p: float) -> float:
        return (p + specificity - 1.0) / j

    raw = tr(est.estimate)
    half = Z95 * math.sqrt(est.variance) / j
    return Estimate(
        estimate=min(1.0, max(0.0, raw)),
        variance=est.variance / (j * j),
        low=min(1.0, max(0.0, raw - half)),
        high=min(1.0, max(0.0, raw + half)),
    )


def neyman_allocation(
    sizes: Sequence[int], sampled: Sequence[int], spreads: Sequence[float], budget: int
) -> list[int]:
    """Distribute `budget` new samples across strata (returns additions per stratum).

    Greedy integer Neyman allocation: each unit goes to the stratum with the largest
    variance reduction N_h²·S_h² · (1/n_h − 1/(n_h+1)); empty strata come first.
    Never exceeds a stratum's size.
    """
    add = [0] * len(sizes)
    for _ in range(budget):
        best, best_gain = -1, -1.0
        for h, (big_n, n0, s) in enumerate(zip(sizes, sampled, spreads, strict=True)):
            n = n0 + add[h]
            if n >= big_n:
                continue
            gain = math.inf if n == 0 else (big_n * s) ** 2 / (n * (n + 1))
            if gain > best_gain:
                best, best_gain = h, gain
        if best < 0:
            break
        add[best] += 1
    return add


def sprt(
    flags: Sequence[bool], p0: float, p1: float, alpha: float = 0.01, beta: float = 0.01
) -> str:
    """Wald's sequential probability ratio test on Bernoulli flags.

    Returns "h1" (accept H1: p = p1), "h0" (accept H0: p = p0) or "continue".
    """
    upper = math.log((1 - beta) / alpha)
    lower = math.log(beta / (1 - alpha))
    llr = 0.0
    up, down = math.log(p1 / p0), math.log((1 - p1) / (1 - p0))
    for f in flags:
        llr += up if f else down
        if llr >= upper:
            return "h1"
        if llr <= lower:
            return "h0"
    return "continue"


def worst_case_margin(n: int, big_n: int) -> float:
    """95% margin at p = 0.5 for a simple random sample of n from N, with FPC."""
    if n <= 0:
        return 1.0
    fpc = (big_n - n) / (big_n - 1) if big_n > 1 else 0.0
    return Z95 * math.sqrt(0.25 / n * fpc)
