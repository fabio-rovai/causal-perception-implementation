# Copyright (c) 2026 José M. Álvarez
# SPDX-License-Identifier: Apache-2.0

"""
Cross-world coupling diagnostics for binary counterfactual outcomes.

The perception pipeline compares per-individual outcome-probability vectors as
1D marginals (see ``src.distances`` and ``src.perception``). It never forms the
cross-world joint P(Y_0, Y_1) of the binary outcome under two interventions, and
``LinearANM`` performs no noise abduction for Y (the counterfactual outcome is
just the classifier probability on counterfactual parents). As a consequence the
cross-world joint of the binary outcome is genuinely NOT identified from the
interventional marginals alone: two SCMs that share both marginals but differ in
cross-world coupling are indistinguishable to W2, KL and TV.

This module makes that identification gap explicit. Given the two marginal rates

  r0 = P(Y_0 = 1) = mean P(Y = 1 | do = control)
  r1 = P(Y_1 = 1) = mean P(Y = 1 | do = treat)

it reports the probability of necessity (PN) and the probability of sufficiency
(PS) together with their sharp Fréchet identification bounds, plus two named
endpoint couplings (monotone and independent) that live inside those bounds.

Notation and identities (Tian and Pearl, 2000):

  Y_0, Y_1 in {0, 1}      potential outcomes under do(control) and do(treat)
  p11 = P(Y_0 = 1, Y_1 = 1)   the only free cross-world cell once r0, r1 fixed
  PN  = P(Y_0 = 0 | Y_1 = 1) = (r1 - p11) / r1
  PS  = P(Y_1 = 1 | Y_0 = 0) = (r1 - p11) / (1 - r0)

PN and PS depend on the joint only through p11. The marginals constrain p11 to
the Fréchet interval

  max(0, r0 + r1 - 1) <= p11 <= min(r0, r1),

which induces sharp bounds on PN and PS. Everything narrower than these bounds is
a modelling assumption, not a fact in the data.

Important caveat
----------------
These are the bounds that hold under NO observational (factual) information, i.e.
treating Y_0 and Y_1 as two marginals to be coupled. The tighter Tian and Pearl
bounds that additionally use the observational P(Y | do-natural) and an
exogeneity / monotonicity assumption are NOT applied here, because the perception
pipeline supplies only the two interventional marginals. The point of this module
is precisely to show how wide the honest interval is when only marginals are
available.
"""

import numpy as np

PROVENANCE = (
    "Fréchet (no-confounding-info) bounds on PN and PS from interventional "
    "marginals r0, r1 only; cross-world joint P(Y_0, Y_1) is not identified by "
    "the marginal distances (W2/KL/TV) used in src.perception."
)


def _validate_rates(r0, r1):
    """Coerce r0, r1 to floats and check they are valid probabilities."""
    r0 = float(r0)
    r1 = float(r1)
    if not (0.0 <= r0 <= 1.0):
        raise ValueError(f"r0 must be in [0, 1], got {r0}")
    if not (0.0 <= r1 <= 1.0):
        raise ValueError(f"r1 must be in [0, 1], got {r1}")
    return r0, r1


def joint_p11_bounds(r0, r1):
    """
    Sharp Fréchet bounds on the cross-world cell p11 = P(Y_0=1, Y_1=1).

    Given only the marginals r0 = P(Y_0=1) and r1 = P(Y_1=1), the joint
    probability p11 is free within the Fréchet-Hoeffding interval.

    Parameters
    ----------
    r0, r1 : float
        Marginal positive-outcome rates under control and treatment, in [0, 1].

    Returns
    -------
    tuple of float
        (p11_lo, p11_hi) = (max(0, r0+r1-1), min(r0, r1)).
    """
    r0, r1 = _validate_rates(r0, r1)
    return max(0.0, r0 + r1 - 1.0), min(r0, r1)


def pn_from_joint(r0, r1, p11):
    """
    Probability of necessity from the marginals and the cross-world cell.

    PN = P(Y_0 = 0 | Y_1 = 1) = (r1 - p11) / r1.

    Parameters
    ----------
    r0, r1 : float
        Marginal positive-outcome rates (r0 unused directly, kept for symmetry
        and validation).
    p11 : float
        Cross-world cell P(Y_0=1, Y_1=1).

    Returns
    -------
    float
        PN in [0, 1]. Returns 0.0 when r1 == 0 (PN is undefined, the conditioning
        event has probability zero; 0.0 is the convention used here).
    """
    r0, r1 = _validate_rates(r0, r1)
    if r1 == 0.0:
        return 0.0
    # Clip guards against floating-point excursions just outside [0, 1]; PN is a
    # probability and the exact value is always inside the unit interval.
    return float(np.clip((r1 - p11) / r1, 0.0, 1.0))


def ps_from_joint(r0, r1, p11):
    """
    Probability of sufficiency from the marginals and the cross-world cell.

    PS = P(Y_1 = 1 | Y_0 = 0) = (r1 - p11) / (1 - r0).

    Parameters
    ----------
    r0, r1 : float
        Marginal positive-outcome rates under control and treatment.
    p11 : float
        Cross-world cell P(Y_0=1, Y_1=1).

    Returns
    -------
    float
        PS in [0, 1]. Returns 0.0 when r0 == 1 (PS is undefined, the conditioning
        event Y_0 = 0 has probability zero).
    """
    r0, r1 = _validate_rates(r0, r1)
    if r0 == 1.0:
        return 0.0
    # Clip guards against floating-point excursions just outside [0, 1]; PS is a
    # probability and the exact value is always inside the unit interval.
    return float(np.clip((r1 - p11) / (1.0 - r0), 0.0, 1.0))


def frechet_pn_bounds(r0, r1):
    """
    Sharp Fréchet bounds on the probability of necessity PN.

    PN = P(Y_0 = 0 | Y_1 = 1) = (r1 - p11) / r1 is decreasing in the cross-world
    cell p11. Substituting the Fréchet bounds on p11
    (max(0, r0+r1-1) <= p11 <= min(r0, r1)) gives:

        PN_lo = (r1 - min(r0, r1)) / r1            (at p11 = min(r0, r1))
        PN_hi = (r1 - max(0, r0+r1-1)) / r1        (at p11 = max(0, r0+r1-1))

    These are the sharpest bounds derivable from the two marginals alone, with no
    observational data and no confounding / monotonicity assumption. Anything
    narrower is an assumption about the cross-world coupling, not data.

    Parameters
    ----------
    r0, r1 : float
        Marginal positive-outcome rates under control and treatment, in [0, 1].

    Returns
    -------
    tuple of float
        (pn_lo, pn_hi), each in [0, 1], with pn_lo <= pn_hi.
    """
    r0, r1 = _validate_rates(r0, r1)
    p11_lo, p11_hi = joint_p11_bounds(r0, r1)
    # PN decreasing in p11: high p11 -> low PN, low p11 -> high PN.
    pn_lo = pn_from_joint(r0, r1, p11_hi)
    pn_hi = pn_from_joint(r0, r1, p11_lo)
    return pn_lo, pn_hi


def frechet_ps_bounds(r0, r1):
    """
    Sharp Fréchet bounds on the probability of sufficiency PS.

    PS = P(Y_1 = 1 | Y_0 = 0) = (r1 - p11) / (1 - r0) is also decreasing in the
    cross-world cell p11. Substituting the Fréchet bounds on p11 gives:

        PS_lo = (r1 - min(r0, r1)) / (1 - r0)        (at p11 = min(r0, r1))
        PS_hi = (r1 - max(0, r0+r1-1)) / (1 - r0)    (at p11 = max(0, r0+r1-1))

    Parameters
    ----------
    r0, r1 : float
        Marginal positive-outcome rates under control and treatment, in [0, 1].

    Returns
    -------
    tuple of float
        (ps_lo, ps_hi), each in [0, 1], with ps_lo <= ps_hi.
    """
    r0, r1 = _validate_rates(r0, r1)
    p11_lo, p11_hi = joint_p11_bounds(r0, r1)
    ps_lo = ps_from_joint(r0, r1, p11_hi)
    ps_hi = ps_from_joint(r0, r1, p11_lo)
    return ps_lo, ps_hi


def pn_point_monotonic(r0, r1):
    """
    PN under the monotone (comonotone) coupling of the potential outcomes.

    The monotone coupling maximises the cross-world cell at p11 = min(r0, r1),
    i.e. the individuals who are positive under control are a subset (or superset)
    of those positive under treatment with no crossing. This is the standard
    "no defiers / deterministic threshold noise" assumption and yields the SMALLEST
    PN consistent with the marginals.

    Parameters
    ----------
    r0, r1 : float
        Marginal positive-outcome rates under control and treatment.

    Returns
    -------
    float
        PN at p11 = min(r0, r1). Equals max(0, (r1 - r0) / r1).
    """
    r0, r1 = _validate_rates(r0, r1)
    return pn_from_joint(r0, r1, min(r0, r1))


def pn_point_independent(r0, r1):
    """
    PN under independent potential outcomes (product coupling).

    Independence sets p11 = r0 * r1, i.e. Y_0 and Y_1 are uncorrelated across
    worlds. This is the coupling that a fresh, independent outcome noise draw per
    world would induce. It generally gives a LARGER PN than the monotone coupling.

    Parameters
    ----------
    r0, r1 : float
        Marginal positive-outcome rates under control and treatment.

    Returns
    -------
    float
        PN at p11 = r0 * r1. Equals 1 - r0 (when r1 > 0).
    """
    r0, r1 = _validate_rates(r0, r1)
    return pn_from_joint(r0, r1, r0 * r1)


def ps_point_monotonic(r0, r1):
    """PS under the monotone coupling (p11 = min(r0, r1))."""
    r0, r1 = _validate_rates(r0, r1)
    return ps_from_joint(r0, r1, min(r0, r1))


def ps_point_independent(r0, r1):
    """PS under independent potential outcomes (p11 = r0 * r1)."""
    r0, r1 = _validate_rates(r0, r1)
    return ps_from_joint(r0, r1, r0 * r1)


def coupling_gap(r0, r1):
    """
    PN spread between the monotone and independent couplings.

    This is the size of the counterfactual claim that the marginal distances
    (W2, KL, TV in ``src.distances``) cannot see: two SCMs with identical r0 and
    r1 can disagree on PN by exactly this much while their interventional marginals
    are bit-for-bit identical.

    Parameters
    ----------
    r0, r1 : float
        Marginal positive-outcome rates under control and treatment.

    Returns
    -------
    float
        abs(PN_independent - PN_monotonic), in [0, 1].
    """
    r0, r1 = _validate_rates(r0, r1)
    return float(abs(pn_point_independent(r0, r1) - pn_point_monotonic(r0, r1)))


def rates_from_probs(p_control, p_treat):
    """
    Aggregate per-individual counterfactual probabilities into marginal rates.

    Parameters
    ----------
    p_control : array-like, shape (n,)
        Per-individual P(Y=1) under do(control).
    p_treat : array-like, shape (n,)
        Per-individual P(Y=1) under do(treat).

    Returns
    -------
    tuple of float
        (r0, r1) = (mean(p_control), mean(p_treat)).
    """
    r0 = float(np.mean(np.asarray(p_control, dtype=float)))
    r1 = float(np.mean(np.asarray(p_treat, dtype=float)))
    return r0, r1


def compute_coupling_report(p_control=None, p_treat=None, r0=None, r1=None):
    """
    Full PN / PS identification report for a control-vs-treatment contrast.

    Accepts either the per-individual counterfactual probability vectors
    (``p_control``, ``p_treat``) or the aggregate rates (``r0``, ``r1``)
    directly. If both are given, the explicit rates take precedence.

    Parameters
    ----------
    p_control : array-like, shape (n,), optional
        Per-individual P(Y=1) under do(control).
    p_treat : array-like, shape (n,), optional
        Per-individual P(Y=1) under do(treat).
    r0, r1 : float, optional
        Aggregate positive-outcome rates. Override the vector means if supplied.

    Returns
    -------
    dict
        Keys:
          "r0", "r1"                 : float, the marginal rates used.
          "p11_bounds"               : (lo, hi) Fréchet bounds on P(Y_0=1, Y_1=1).
          "pn_bounds"                : (lo, hi) sharp Fréchet bounds on PN.
          "ps_bounds"                : (lo, hi) sharp Fréchet bounds on PS.
          "pn_monotonic"             : float, PN under the monotone coupling.
          "pn_independent"           : float, PN under independent potential outcomes.
          "ps_monotonic"             : float, PS under the monotone coupling.
          "ps_independent"           : float, PS under independent potential outcomes.
          "coupling_gap"             : float, PN spread (monotone vs independent).
          "provenance"               : str, short description of what is/isn't assumed.

    Raises
    ------
    ValueError
        If neither the probability vectors nor explicit rates are supplied.
    """
    if r0 is None or r1 is None:
        if p_control is None or p_treat is None:
            raise ValueError(
                "Provide either (p_control, p_treat) vectors or (r0, r1) rates."
            )
        r0_est, r1_est = rates_from_probs(p_control, p_treat)
        r0 = r0_est if r0 is None else r0
        r1 = r1_est if r1 is None else r1

    r0, r1 = _validate_rates(r0, r1)

    return {
        "r0": r0,
        "r1": r1,
        "p11_bounds": joint_p11_bounds(r0, r1),
        "pn_bounds": frechet_pn_bounds(r0, r1),
        "ps_bounds": frechet_ps_bounds(r0, r1),
        "pn_monotonic": pn_point_monotonic(r0, r1),
        "pn_independent": pn_point_independent(r0, r1),
        "ps_monotonic": ps_point_monotonic(r0, r1),
        "ps_independent": ps_point_independent(r0, r1),
        "coupling_gap": coupling_gap(r0, r1),
        "provenance": PROVENANCE,
    }


def format_coupling_report(report, label=""):
    """Print a coupling report in the compact style of src.perception."""
    print(f"\n{'=' * 60}")
    print(f"COUPLING / PN-PS IDENTIFICATION {label}")
    print(f"{'=' * 60}")
    print(f"  r0 = P(Y=1|do=control) = {report['r0']:.4f}")
    print(f"  r1 = P(Y=1|do=treat)   = {report['r1']:.4f}")
    p11_lo, p11_hi = report["p11_bounds"]
    print(f"\n  Cross-world cell p11 = P(Y_0=1, Y_1=1) in [{p11_lo:.4f}, {p11_hi:.4f}]")
    pn_lo, pn_hi = report["pn_bounds"]
    ps_lo, ps_hi = report["ps_bounds"]
    print(f"\n  PN Fréchet bounds: [{pn_lo:.4f}, {pn_hi:.4f}]")
    print(f"    PN (monotone coupling)    = {report['pn_monotonic']:.4f}")
    print(f"    PN (independent outcomes) = {report['pn_independent']:.4f}")
    print(f"\n  PS Fréchet bounds: [{ps_lo:.4f}, {ps_hi:.4f}]")
    print(f"    PS (monotone coupling)    = {report['ps_monotonic']:.4f}")
    print(f"    PS (independent outcomes) = {report['ps_independent']:.4f}")
    print(f"\n  Coupling gap (PN spread the marginals cannot see) = {report['coupling_gap']:.4f}")
    print(f"\n  Provenance: {report['provenance']}")


if __name__ == "__main__":
    # Canonical witness: r0 = 0.5, r1 = 0.7.
    rep = compute_coupling_report(r0=0.5, r1=0.7)
    format_coupling_report(rep, label="(witness r0=0.5, r1=0.7)")
