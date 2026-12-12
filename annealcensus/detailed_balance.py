"""Verify symmetric proposal flows on a selected exact state pair.

The acceptance function only depends on the two endpoint densities, so the
flow check is the same on a restricted domain.  ``left`` and ``right`` must be
legal; illegal endpoints have zero mass and zero acceptance on both sides.
"""
from math import isclose

from .kernel import acceptance


def verify_flow(target, left, right, temperature, domain=None):
    if domain is None:
        domain = getattr(target, 'domain', None)
    if domain is not None and not (domain.contains(left) and domain.contains(right)):
        raise ValueError('flow endpoints must be legal states')
    from .weights import linear
    mass_left, mass_right = linear((target.log_density(left, temperature), target.log_density(right, temperature)))
    return isclose(mass_left * acceptance(target, left, right, temperature, domain),
                   mass_right * acceptance(target, right, left, temperature, domain),
                   rel_tol=1e-10, abs_tol=1e-15)
