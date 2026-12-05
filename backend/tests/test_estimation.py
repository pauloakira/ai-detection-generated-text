"""Hand-computed checks of the Quick-estimate statistics."""

import math

import pytest

from app.domain.estimation import (
    Z95,
    Estimate,
    Stratum,
    neyman_allocation,
    rogan_gladen_interval,
    sprt,
    stratified_ppi,
    stratum_estimate,
    worst_case_margin,
)

A = Stratum(key=(0, 0), predictions=(0.2, 0.4, 0.6, 0.8),
            sampled_y=(1.0, 0.0), sampled_f=(0.2, 0.6))
B = Stratum(key=(1, 0), predictions=(0.0,) * 6,
            sampled_y=(0.0, 0.0, 1.0), sampled_f=(0.0, 0.0, 0.0))


def test_ppi_stratum_by_hand() -> None:
    # A: mean f = 0.5; residuals (0.8, −0.6) → mean 0.1 → θ = 0.6
    #    SS = 0.7² + 0.7² = 0.98; s̃² = (0.98 + 4·0.25)/(1 + 4) = 0.396
    #    V = s̃²/2 · (1 − 2/4) = 0.099
    theta, var = stratum_estimate(A)
    assert theta == pytest.approx(0.6)
    assert var == pytest.approx(0.099)
    # B: mean f = 0; residuals (0, 0, 1) → θ = 1/3; SS = 2/3
    #    s̃² = (2/3 + 1)/(2 + 4) = 5/18; V = (5/18)/3 · (1 − 3/6) = 5/108
    theta, var = stratum_estimate(B)
    assert theta == pytest.approx(1 / 3)
    assert var == pytest.approx(5 / 108)


def test_stratified_ppi_by_hand() -> None:
    est = stratified_ppi([A, B])
    # W = (0.4, 0.6): θ = 0.4·0.6 + 0.6·(1/3) = 0.44
    # V = 0.16·0.099 + 0.36·(5/108) = 0.01584 + 0.016667 = 0.032507
    v = 0.16 * 0.099 + 0.36 * 5 / 108
    assert v == pytest.approx(0.032507, abs=1e-6)
    assert est.estimate == pytest.approx(0.44)
    assert est.variance == pytest.approx(v)
    assert est.margin == pytest.approx(Z95 * math.sqrt(v))
    assert est.low == pytest.approx(0.44 - Z95 * math.sqrt(v))  # 0.0866
    assert est.high == pytest.approx(0.44 + Z95 * math.sqrt(v))


def test_identical_samples_do_not_give_zero_variance() -> None:
    s = Stratum((0, 0), predictions=(0.0,) * 100, sampled_y=(0.0,) * 6, sampled_f=(0.0,) * 6)
    _, var = stratum_estimate(s)
    # s̃² = (0 + 4·0.25)/(5 + 4) = 1/9; V = (1/9)/6 · 0.94
    assert var == pytest.approx(1 / 9 / 6 * 0.94)


def test_ppi_corrects_a_biased_predictor() -> None:
    # Cheap detector says 0.9 everywhere but truth is 30% → rectifier pulls it back.
    s = Stratum((0, 0), predictions=(0.9,) * 10, sampled_y=(1, 0, 0, 1, 0, 0, 0, 1, 0, 0),
                sampled_f=(0.9,) * 10)
    est = stratified_ppi([s])
    assert est.estimate == pytest.approx(0.3)
    assert est.variance == 0.0  # census: finite-population correction zeroes it


def test_rogan_gladen_interval_by_hand() -> None:
    raw = Estimate(0.3, 0.0004, 0.3 - Z95 * 0.02, 0.3 + Z95 * 0.02)
    out = rogan_gladen_interval(raw, sensitivity=0.8, specificity=0.95)
    # J = 0.75; (0.3 − 0.05)/0.75 = 1/3; half-width = 1.96·0.02/0.75
    assert out.estimate == pytest.approx(1 / 3)
    half = Z95 * 0.02 / 0.75
    assert out.low == pytest.approx(1 / 3 - half)
    assert out.high == pytest.approx(1 / 3 + half)
    assert out.variance == pytest.approx(0.0004 / 0.75**2)


def test_rogan_gladen_interval_is_clipped_to_unit_range() -> None:
    est = stratified_ppi([A, B])
    out = rogan_gladen_interval(est, 0.8, 0.9)
    # (0.44 + 0.9 − 1)/0.7 = 0.4857; margin 0.3534/0.7 = 0.5048 → low clipped to 0
    assert out.estimate == pytest.approx(0.34 / 0.7)
    assert out.low == 0.0
    assert out.high == pytest.approx((0.34 + Z95 * math.sqrt(est.variance)) / 0.7)
    assert out.variance == pytest.approx(est.variance / 0.49)
    assert rogan_gladen_interval(Estimate(0.02, 0, 0.02, 0.02), 0.8, 0.9).estimate == 0.0


def test_neyman_allocation_follows_n_times_s() -> None:
    # N·S ratio 5:1 → final sample ≈ 10:2 out of 12
    add = neyman_allocation([100, 100], [1, 1], [0.5, 0.1], budget=10)
    assert sum(add) == 10
    assert add[0] + 1 == 10 and add[1] + 1 == 2
    # Empty strata come first; a stratum never exceeds its size.
    assert neyman_allocation([5, 3, 50], [0, 3, 10], [0.1, 0.9, 0.9], 4) == [1, 0, 3]
    assert neyman_allocation([2], [0], [0.5], 10) == [2]


def test_sprt_by_hand() -> None:
    # H0 p=0.5 vs H1 p=0.95, α=β=0.01: each flag adds ln 1.9 ≈ 0.642, upper = ln 99 ≈ 4.595
    assert sprt([True] * 7, 0.5, 0.95) == "continue"  # 7·0.642 = 4.49
    assert sprt([True] * 8, 0.5, 0.95) == "h1"  # 5.13
    # One miss costs ln 0.1 ≈ −2.30 per miss, lower = ln(0.01/0.99) ≈ −4.595
    assert sprt([False, False], 0.5, 0.95) == "h0"


def test_worst_case_margin_matches_the_design_table() -> None:
    # docs §5: N = 340 windows, n = 100 → ±8%
    assert worst_case_margin(100, 340) == pytest.approx(0.0824, abs=1e-3)
    assert worst_case_margin(340, 340) == 0.0
