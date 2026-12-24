"""Minimum-cost directed path through all segments, with both endpoints free (HV-R005)."""

from __future__ import annotations

import math
from time import monotonic

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import csr_matrix

_COST_EXPONENT = 20


def _cycles(successor: np.ndarray) -> list[list[int]]:
    """Decompose a permutation, visiting the dummy (last index) first."""
    nodes = np.arange(len(successor))
    if not np.array_equal(np.sort(successor), nodes) or np.any(successor == nodes):
        raise RuntimeError("Solver did not return a permutation without self-links")
    seen = set()
    cycles = []
    for start in reversed(range(len(successor))):
        if start in seen:
            continue
        cycle = []
        node = start
        while node not in seen:
            seen.add(node)
            cycle.append(node)
            node = int(successor[node])
        cycles.append(cycle)
    return cycles


def _connect(
    matrix: np.ndarray, cycles: list[list[int]], deadline: float
) -> tuple[list[int], int, int]:
    """Separate disconnected tours until an optimal one-cycle assignment is found."""
    # One binary variable per nonself arc. Every vertex has one exit and one entry.
    n = len(matrix)
    src, dst = np.nonzero(np.isfinite(matrix))
    # Every assignment contains n-2 real joins, so removing their common offset
    # and scaling by a power of two preserves the optimum. This keeps tiny cost
    # differences away from absolute solver tolerances. Dummy costs stay zero.
    weights = matrix[src, dst]
    real = (src != n - 1) & (dst != n - 1)
    weights[real] -= weights[real].min()
    weights = np.ldexp(weights, _COST_EXPONENT - math.frexp(weights.max())[1])
    arc = np.arange(len(src))
    degrees = csr_matrix(
        (np.ones(2 * len(src)), (np.r_[src, n + dst], np.tile(arc, 2))),
        shape=(2 * n, len(src)),
    )
    constraints = [LinearConstraint(degrees, 1, 1)]
    rounds = 0
    while len(cycles) > 1:
        # For each cycle S outside the dummy, at most |S|-1 arcs may stay inside S.
        # These cuts leave every valid path feasible, so when the optimal solution
        # is connected it also minimizes cost over all complete paths.
        for cycle in cycles[1:]:
            inside = np.zeros(n, dtype=bool)
            inside[cycle] = True
            internal = csr_matrix((inside[src] & inside[dst])[None, :], dtype=float)
            constraints.append(LinearConstraint(internal, -np.inf, len(cycle) - 1))
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"Global ordering exceeded its time limit after {rounds} MILP rounds"
            )
        result = milp(
            weights,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"time_limit": remaining, "mip_rel_gap": 0.0, "presolve": True},
        )
        rounds += 1
        if result.status == 1:
            raise TimeoutError(f"Global ordering reached a solver limit: {result.message}")
        if not result.success or result.status != 0:
            raise RuntimeError(f"Global ordering failed to establish optimality: {result.message}")
        selected = result.x > 0.5
        if not np.allclose(result.x, selected, rtol=0, atol=1e-6) or not np.array_equal(
            src[selected], np.arange(n)
        ):
            raise RuntimeError("Global ordering returned invalid binary arc decisions")
        cycles = _cycles(dst[selected])
    return cycles[0], rounds, len(constraints) - 1


def solve_path(costs: np.ndarray, *, time_limit_s: float) -> tuple[list[int], dict]:
    """Return ordered row indices and solver diagnostics for dense directed join costs.

    costs[i, j] is the finite, nonnegative cost of placing j immediately after i.
    The diagonal is ignored. A zero-cost dummy vertex closes the open path. The
    time budget is shared across all rounds. No partial solution is returned.
    """
    if not math.isfinite(time_limit_s) or time_limit_s <= 0:
        raise ValueError(f"Expected a finite positive solver time limit, got {time_limit_s}")
    deadline = monotonic() + time_limit_s
    costs = np.asarray(costs)
    if costs.ndim != 2 or not len(costs) or costs.shape[0] != costs.shape[1]:
        raise ValueError(f"Expected a nonempty square cost matrix, got shape {costs.shape}")
    if costs.dtype.kind not in "iuf":
        raise ValueError(f"Expected real numeric join costs, got {costs.dtype}")
    n = len(costs)
    matrix = np.zeros((n + 1, n + 1), dtype=np.float64)
    matrix[:n, :n] = costs
    np.fill_diagonal(matrix, 0)
    if not np.isfinite(matrix).all() or np.any(matrix < 0):
        raise ValueError("Expected finite nonnegative off-diagonal join costs")
    np.fill_diagonal(matrix, np.inf)

    rows, successor = linear_sum_assignment(matrix)
    cycles = _cycles(successor)
    sizes = [len(cycle) for cycle in cycles]
    if len(cycles) == 1:
        tour, rounds, cuts = cycles[0], 0, 0
    else:
        tour, rounds, cuts = _connect(matrix, cycles, deadline)
    if monotonic() > deadline:
        raise TimeoutError(f"Global ordering exceeded its {time_limit_s} second time limit")
    path = tour[1:]
    if tour[0] != n or sorted(path) != list(range(n)):
        raise RuntimeError("Global ordering did not visit every segment exactly once")
    return (
        path,
        {
            "scipy_version": scipy.__version__,
            "time_limit_s": float(time_limit_s),
            "assignment_cycle_sizes": sizes,  # Includes the dummy in the first cycle.
            "assignment_objective": math.fsum(matrix[rows, successor]),
            "milp_rounds": rounds,
            "subtour_cuts": cuts,
            "milp_weight_upper_bound_exclusive": 2**_COST_EXPONENT,
            "mip_rel_gap": 0.0,
            "presolve": True,
            "objective": math.fsum(matrix[path[:-1], path[1:]]),
        },
    )
