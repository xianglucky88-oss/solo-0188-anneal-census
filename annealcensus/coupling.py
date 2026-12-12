"""Pair two normalized rational marginals into the minimum-variance comonotone coupling."""
from fractions import Fraction
from itertools import combinations
from math import fsum, isfinite


def _items(items, label):
    rows = tuple(items)
    if not rows:
        raise ValueError(f'{label} marginal must not be empty')
    names = [name for name, _, _ in rows]
    if any(type(name) is not str for name in names) or len(set(names)) != len(names):
        raise ValueError(f'{label} marginal names must be distinct strings')
    if any(type(mass) is not Fraction or mass <= 0 for _, mass, _ in rows):
        raise ValueError(f'{label} marginal masses must be positive rationals')
    if any(type(value) not in (int, float) or not isfinite(value) for _, _, value in rows):
        raise ValueError(f'{label} marginal values must be finite numbers')
    if sum((mass for _, mass, _ in rows), Fraction(0)) != 1:
        raise ValueError(f'{label} marginal must be normalized')
    return rows


def pair(after, before):
    """Minimize the variance of the original-scale difference (after minus before).

    Both marginals are (name, rational mass, value) triples normalized to one. The
    mean of the difference is fixed by the marginals, so minimizing the variance is
    maximizing the cross moment, which the comonotone (quantile-matched) coupling
    attains by the rearrangement inequality. Tied optima are broken by scenario name.
    Returns cells of (after name, before name, exact rational mass, difference).
    """
    left = sorted(_items(after, 'after'), key=lambda item: (item[2], item[0]))
    right = sorted(_items(before, 'before'), key=lambda item: (item[2], item[0]))
    cells = []
    i = j = 0
    owe_left, owe_right = left[0][1], right[0][1]
    while i < len(left) and j < len(right):
        mass = min(owe_left, owe_right)
        cells.append((left[i][0], right[j][0], mass, left[i][2] - right[j][2]))
        owe_left -= mass
        owe_right -= mass
        if owe_left == 0:
            i += 1
            owe_left = left[i][1] if i < len(left) else None
        if owe_right == 0:
            j += 1
            owe_right = right[j][1] if j < len(right) else None
    if i != len(left) or j != len(right):
        raise ValueError('marginals are inconsistently normalized')
    return tuple(cells)


def statistics(after, before, cells):
    """Mean and variances of the published difference under each combination of marginals."""
    after = _items(after, 'after')
    before = _items(before, 'before')
    mean_after = fsum(float(mass) * value for _, mass, value in after)
    mean_before = fsum(float(mass) * value for _, mass, value in before)
    mean = mean_after - mean_before
    second = fsum(float(mass) * difference * difference for _, _, mass, difference in cells)
    var_after = fsum(float(mass) * value * value for _, mass, value in after) - mean_after * mean_after
    var_before = fsum(float(mass) * value * value for _, mass, value in before) - mean_before * mean_before
    return {'mean': mean, 'paired_variance': max(0.0, second - mean * mean),
            'independent_variance': max(0.0, var_after) + max(0.0, var_before)}


def verify_coupling(after, before, cells, tol=1e-9):
    """Check exact marginals, published differences and comonotone (optimal) support."""
    try:
        after = _items(after, 'after')
        before = _items(before, 'before')
    except ValueError:
        return False
    if type(tol) not in (int, float) or not 0 < tol or not cells:
        return False
    values_after = {name: value for name, _, value in after}
    values_before = {name: value for name, _, value in before}
    seen = set()
    for cell in cells:
        if len(cell) != 4:
            return False
        name_after, name_before, mass, difference = cell
        if name_after not in values_after or name_before not in values_before:
            return False
        if (name_after, name_before) in seen:
            return False
        seen.add((name_after, name_before))
        if type(mass) is not Fraction or mass <= 0:
            return False
        if (type(difference) not in (int, float) or not isfinite(difference)
                or abs(difference - (values_after[name_after] - values_before[name_before])) > tol):
            return False
    for name, mass, _ in after:
        if sum((cell[2] for cell in cells if cell[0] == name), Fraction(0)) != mass:
            return False
    for name, mass, _ in before:
        if sum((cell[2] for cell in cells if cell[1] == name), Fraction(0)) != mass:
            return False
    # A non-crossing (comonotone) support certifies the minimum-variance pairing.
    for (first_after, first_before), (second_after, second_before) in combinations(seen, 2):
        if ((values_after[first_after] - values_after[second_after])
                * (values_before[first_before] - values_before[second_before]) < 0):
            return False
    return True
