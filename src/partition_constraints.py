"""Exact marginal feasibility for the same-grain indicators of four points."""
from itertools import combinations

import numpy as np
from scipy.optimize import linprog


PAIRS = tuple(combinations(range(4), 2))


def partitions(prefix=(0,), *, size=4):
    """Enumerate equivalence relations using restricted-growth labels."""
    if len(prefix) == size:
        yield prefix
        return
    for label in range(max(prefix) + 2):
        yield from partitions((*prefix, label), size=size)


INCIDENCE = np.array([[values[i] == values[j] for i, j in PAIRS]
                      for values in partitions()], dtype=np.float64).T


def four_point_marginals(labels, valid, steps):
    """Use the same spatial anchors for all six pairs of a three-arm stencil."""
    z, y, x = steps
    sizes = tuple(n - k for n, k in zip(labels.shape, steps))
    if min(sizes) < 1 or min(steps) < 1:
        raise ValueError("The three arms must fit inside the input volume")
    offsets = ((0, 0, 0), (z, 0, 0), (0, y, 0), (0, 0, x))
    crops = [tuple(slice(a, a + n) for a, n in zip(offset, sizes)) for offset in offsets]
    mask = np.logical_and.reduce([valid[s] & (labels[s] > 0) for s in crops])
    if not mask.any():
        raise ValueError("The stencil has no common valid anchors")
    sampled = [labels[s][mask] for s in crops]
    counts = np.array([np.count_nonzero(sampled[i] == sampled[j]) for i, j in PAIRS])
    return counts, int(mask.sum())


def target_ray_limit(marginals, delta):
    """Maximize feasible t >= 0 for marginals + t * delta."""
    solve = linprog([0] * INCIDENCE.shape[1] + [-1],
                    A_eq=np.vstack((np.r_[np.ones(INCIDENCE.shape[1]), 0],
                                    np.column_stack((INCIDENCE, -np.asarray(delta))))),
                    b_eq=np.r_[1, marginals], bounds=(0, None), method="highs")
    if not solve.success:
        raise ValueError(f"No bounded feasible target on the ray: {solve.message}")
    return float(solve.x[-1])


def nearest_partition_marginals(target):
    """Project six measured targets onto the feasible polytope by L1 loss."""
    n = INCIDENCE.shape[1]
    I = np.eye(len(PAIRS))
    result = linprog(np.r_[np.zeros(n), np.ones(len(PAIRS))],
                     A_ub=np.vstack((np.column_stack((INCIDENCE, -I)),
                                     np.column_stack((-INCIDENCE, -I)))),
                     b_ub=np.r_[target, -np.asarray(target)],
                     A_eq=[np.r_[np.ones(n), np.zeros(len(PAIRS))]], b_eq=[1],
                     bounds=(0, None), method="highs")
    if not result.success:
        raise ValueError(f"Could not project onto the four-point polytope: {result.message}")
    feasible = INCIDENCE @ result.x[:n]
    return np.asarray(target).copy() if result.fun < 1e-10 else feasible


def triangle_ray_limit(marginals, delta):
    """Limit along the same ray using the cube and all three-point inequalities."""
    triangle = np.zeros((12, 6))
    for k, nodes in enumerate(combinations(range(4), 3)):
        indices = [PAIRS.index(pair) for pair in combinations(nodes, 2)]
        for m, omitted in enumerate(indices):
            triangle[3 * k + m, indices] = 1
            triangle[3 * k + m, omitted] = -1
    operator = np.concatenate((np.eye(6), -np.eye(6), triangle))
    upper = np.r_[np.ones(6), np.zeros(6), np.ones(len(triangle))]
    derivative = operator @ delta
    moves_to_bound = derivative > 0
    return float(np.min((upper - operator @ marginals)[moves_to_bound] /
                        derivative[moves_to_bound]))
