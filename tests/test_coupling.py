# Copyright (c) 2026 José M. Álvarez
# SPDX-License-Identifier: Apache-2.0

"""Tests for src.coupling, including the cross-world coupling witness."""

import numpy as np
import pytest

from src.coupling import (
    compute_coupling_report,
    coupling_gap,
    frechet_pn_bounds,
    frechet_ps_bounds,
    joint_p11_bounds,
    pn_from_joint,
    pn_point_independent,
    pn_point_monotonic,
    ps_from_joint,
    rates_from_probs,
)
from src.distances import compute_all_distances


def _binary_samples(r, n=10000, seed=0):
    """Deterministic binary sample with exactly round(r*n) ones.

    Used to build 1D marginal vectors with a known positive rate so that the
    marginal distances are exactly zero when two vectors share the same rate.
    """
    k = int(round(r * n))
    arr = np.zeros(n, dtype=float)
    arr[:k] = 1.0
    return arr


# -- Witness: marginal distances blind to cross-world coupling -----------------


def test_witness_marginals_blind_to_coupling():
    """Canonical separation: R0=0.5, R1=0.7.

    Model A: monotone coupling, p11 = 0.50  -> PN_A = 0.2857
    Model B: independent coupling, p11 = 0.35 -> PN_B = 0.5000

    Both models have IDENTICAL interventional marginals (same r0, same r1), so
    W2 / KL / TV on the 1D marginals read ~0. The PN gap is 0.2143, which the
    marginal distances cannot see.
    """
    r0, r1 = 0.5, 0.7

    # Build identical marginal vectors for both models (same rates).
    control_marginal = _binary_samples(r0)
    treat_marginal = _binary_samples(r1)

    # Both models share these marginals; the distance pipeline compares marginals.
    d_control = compute_all_distances(control_marginal, control_marginal)
    d_treat = compute_all_distances(treat_marginal, treat_marginal)
    for d in (d_control, d_treat):
        assert d["W2"] == pytest.approx(0.0, abs=1e-9)
        assert d["KL"] == pytest.approx(0.0, abs=1e-6)
        assert d["TV"] == pytest.approx(0.0, abs=1e-9)

    # Now the part the marginals cannot see: the cross-world PN.
    pn_a = pn_from_joint(r0, r1, p11=0.50)  # monotone, min(r0, r1) = 0.5
    pn_b = pn_from_joint(r0, r1, p11=0.35)  # independent, r0 * r1 = 0.35
    assert pn_a == pytest.approx(0.2857, abs=1e-4)
    assert pn_b == pytest.approx(0.5000, abs=1e-4)

    # The named couplings reproduce the same two PN values.
    assert pn_point_monotonic(r0, r1) == pytest.approx(0.2857, abs=1e-4)
    assert pn_point_independent(r0, r1) == pytest.approx(0.5000, abs=1e-4)

    # The gap is exactly what the distances are blind to.
    assert coupling_gap(r0, r1) == pytest.approx(0.2143, abs=1e-4)


# -- Bound function unit tests -------------------------------------------------


def test_joint_p11_bounds_values():
    lo, hi = joint_p11_bounds(0.5, 0.7)
    assert lo == pytest.approx(max(0.0, 0.5 + 0.7 - 1.0))  # 0.2
    assert hi == pytest.approx(min(0.5, 0.7))  # 0.5


def test_pn_bounds_in_unit_interval_and_ordered():
    rng = np.random.default_rng(0)
    for _ in range(200):
        r0 = float(rng.random())
        r1 = float(rng.random())
        lo, hi = frechet_pn_bounds(r0, r1)
        assert 0.0 <= lo <= 1.0
        assert 0.0 <= hi <= 1.0
        assert lo <= hi + 1e-12


def test_ps_bounds_in_unit_interval_and_ordered():
    rng = np.random.default_rng(1)
    for _ in range(200):
        r0 = float(rng.random())
        r1 = float(rng.random())
        lo, hi = frechet_ps_bounds(r0, r1)
        assert 0.0 <= lo <= 1.0
        assert 0.0 <= hi <= 1.0
        assert lo <= hi + 1e-12


def test_point_estimates_inside_bounds():
    rng = np.random.default_rng(2)
    for _ in range(200):
        r0 = float(rng.random())
        r1 = float(rng.random())
        pn_lo, pn_hi = frechet_pn_bounds(r0, r1)
        ps_lo, ps_hi = frechet_ps_bounds(r0, r1)
        assert pn_lo - 1e-12 <= pn_point_monotonic(r0, r1) <= pn_hi + 1e-12
        assert pn_lo - 1e-12 <= pn_point_independent(r0, r1) <= pn_hi + 1e-12
        report = compute_coupling_report(r0=r0, r1=r1)
        assert ps_lo - 1e-12 <= report["ps_monotonic"] <= ps_hi + 1e-12
        assert ps_lo - 1e-12 <= report["ps_independent"] <= ps_hi + 1e-12


def test_pn_monotone_is_lower_bound_pn_independent_inside():
    # The monotone coupling is the PN lower bound for these rates.
    r0, r1 = 0.5, 0.7
    pn_lo, pn_hi = frechet_pn_bounds(r0, r1)
    assert pn_point_monotonic(r0, r1) == pytest.approx(pn_lo, abs=1e-9)
    assert pn_lo <= pn_point_independent(r0, r1) <= pn_hi


def test_pn_monotonicity_in_r0():
    # With r1 fixed, PN (independent) = 1 - r0 decreases as r0 increases.
    r1 = 0.6
    prev = None
    for r0 in np.linspace(0.05, 0.95, 19):
        val = pn_point_independent(float(r0), r1)
        if prev is not None:
            assert val <= prev + 1e-12
        prev = val


def test_pn_monotonicity_in_r1_upper_bound():
    # PN upper bound (independent of confounding) is non-decreasing in r1 for
    # fixed r0 in the regime r0 + r1 <= 1: PN_hi = 1 when p11_lo = 0.
    r0 = 0.3
    prev = None
    for r1 in np.linspace(0.05, 0.65, 13):
        _, hi = frechet_pn_bounds(r0, float(r1))
        if prev is not None:
            assert hi >= prev - 1e-12
        prev = hi


def test_rates_from_probs_matches_means():
    rng = np.random.default_rng(3)
    pc = rng.random(50)
    pt = rng.random(50)
    r0, r1 = rates_from_probs(pc, pt)
    assert r0 == pytest.approx(pc.mean())
    assert r1 == pytest.approx(pt.mean())


def test_compute_coupling_report_keys_and_provenance():
    report = compute_coupling_report(r0=0.5, r1=0.7)
    expected = {
        "r0",
        "r1",
        "p11_bounds",
        "pn_bounds",
        "ps_bounds",
        "pn_monotonic",
        "pn_independent",
        "ps_monotonic",
        "ps_independent",
        "coupling_gap",
        "provenance",
    }
    assert set(report) == expected
    assert isinstance(report["provenance"], str) and len(report["provenance"]) > 0


def test_compute_coupling_report_from_vectors():
    pc = _binary_samples(0.5)
    pt = _binary_samples(0.7)
    report = compute_coupling_report(p_control=pc, p_treat=pt)
    assert report["r0"] == pytest.approx(0.5, abs=1e-6)
    assert report["r1"] == pytest.approx(0.7, abs=1e-6)
    assert report["coupling_gap"] == pytest.approx(0.2143, abs=1e-4)


def test_compute_coupling_report_requires_input():
    with pytest.raises(ValueError):
        compute_coupling_report()


def test_invalid_rates_raise():
    with pytest.raises(ValueError):
        frechet_pn_bounds(-0.1, 0.5)
    with pytest.raises(ValueError):
        frechet_ps_bounds(0.5, 1.5)


def test_ps_undefined_edge_returns_zero():
    # r0 == 1 makes the conditioning event Y_0 = 0 impossible.
    assert ps_from_joint(1.0, 0.5, p11=0.5) == 0.0


def test_pn_undefined_edge_returns_zero():
    # r1 == 0 makes the conditioning event Y_1 = 1 impossible.
    assert pn_from_joint(0.5, 0.0, p11=0.0) == 0.0
