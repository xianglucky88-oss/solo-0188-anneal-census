"""Verify symmetric proposal flows on a selected exact state pair."""
from math import isclose
from .kernel import acceptance


def verify_flow(target, left, right, temperature):
    from .weights import linear
    mass_left, mass_right = linear((target.log_density(left, temperature), target.log_density(right, temperature)))
    return isclose(mass_left * acceptance(target, left, right, temperature),
                   mass_right * acceptance(target, right, left, temperature), rel_tol=1e-10, abs_tol=1e-15)
