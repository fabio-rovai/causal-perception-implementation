# Copyright (c) 2026 José M. Álvarez
# SPDX-License-Identifier: Apache-2.0

"""
Coupling / PN-PS identification bounds on German Credit.

Fits a LinearANM on the Chiappa DAG, computes the per-individual counterfactual
outcome probabilities for the protected variable A (Sex) under do(A=control) vs
do(A=treat), aggregates them into the two marginal rates r0 and r1, and reports
the probability of necessity (PN) and probability of sufficiency (PS) point
estimates alongside their sharp Fréchet identification interval.

This is the additive, opt-in companion to the marginal-distance perception
experiments: it surfaces the part of any counterfactual claim that the W2 / KL /
TV distances cannot see, namely the cross-world coupling of the binary outcome.

Run:
    python -m src.run_coupling_bounds
"""

from src.coupling import compute_coupling_report, format_coupling_report
from src.data_prep import load_data
from src.linear_anm import CHIAPPA_FULL, LinearANM


def main(variable="A", control=0, treat=1):
    train, test = load_data()

    scm = LinearANM(edges=CHIAPPA_FULL).fit(train)

    # Per-individual counterfactual P(Y=1) under each intervention on `variable`.
    _, p_control = scm.counterfactual(test, {variable: control})
    _, p_treat = scm.counterfactual(test, {variable: treat})

    report = compute_coupling_report(p_control=p_control, p_treat=p_treat)
    format_coupling_report(
        report,
        label=f"(do({variable}={control}) vs do({variable}={treat}), German Credit)",
    )

    pn_lo, pn_hi = report["pn_bounds"]
    print("\n  Reading: a single point counterfactual on A would report one PN")
    print(f"  somewhere in [{pn_lo:.4f}, {pn_hi:.4f}]; the width is assumption, not data.")


if __name__ == "__main__":
    main()
