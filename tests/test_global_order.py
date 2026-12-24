from __future__ import annotations

import itertools
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.optimize import OptimizeResult

from hive_video.resequence import global_order
from hive_video.resequence.order_video_segments import Segment, greedy_order


class GlobalOrderTests(unittest.TestCase):
    # Two mutually tempting cycles. A single free endpoint cannot break both.
    disjoint = np.array([[0, 1, 50, 50], [1, 0, 4, 50], [50, 50, 0, 1], [50, 50, 1, 0]])

    def test_avoids_early_greedy_choice(self) -> None:
        costs = np.array([[0, 1, 2, 90], [40, 0, 90, 1], [40, 2, 0, 90], [40, 90, 90, 0]])
        edges = [
            {"from_segment_id": i, "to_segment_id": j, "mean_abs_diff": float(costs[i, j])}
            for i, j in itertools.permutations(range(4), 2)
        ]
        segments = [Segment(i, Path("example.mp4"), i * 10, i * 10 + 9) for i in range(4)]
        greedy = greedy_order(segments, edges)
        self.assertEqual([row["segment_id"] for row in greedy], [0, 1, 3, 2])
        path, info = global_order.solve_path(costs, time_limit_s=5)
        self.assertEqual(path, [0, 2, 1, 3])
        self.assertEqual(info["objective"], 5)
        self.assertEqual(info["assignment_cycle_sizes"], [5])
        self.assertEqual(info["milp_rounds"], 0)

    def test_eliminates_disconnected_cycles(self) -> None:
        path, info = global_order.solve_path(self.disjoint, time_limit_s=5)
        self.assertEqual(path, [0, 1, 2, 3])
        self.assertEqual(info["objective"], 6)
        self.assertEqual(info["assignment_objective"], 3)
        self.assertEqual(info["assignment_cycle_sizes"], [3, 2])
        self.assertGreaterEqual(info["milp_rounds"], 1)
        self.assertGreaterEqual(info["subtour_cuts"], 1)
        json.dumps((path, info), allow_nan=False)

    def test_small_cost_differences_survive_subtour_elimination(self) -> None:
        units = np.array(
            [
                [13, 8, 2, 4, 9],
                [5, 5, 4, 3, 16],
                [9, 16, 13, 16, 13],
                [5, 5, 5, 4, 10],
                [19, 14, 15, 14, 7],
            ]
        )
        path, info = global_order.solve_path(10 + units * 1e-8, time_limit_s=5)
        self.assertEqual(sum(units[i, j] for i, j in itertools.pairwise(path)), 23)
        self.assertAlmostEqual(info["objective"], 40.00000023, places=12)

    def test_two_shuffled_blocks_at_recording_scale(self) -> None:
        # Two loops of 69 and 70 pieces. Only one affordable edge joins them.
        order = np.random.default_rng(139).permutation(139)
        costs = np.full((139, 139), 50.0)
        costs[order[:-1], order[1:]] = 1
        costs[order[68], order[69]] = 4
        costs[order[68], order[0]] = 1
        costs[order[138], order[69]] = 1
        path, info = global_order.solve_path(costs, time_limit_s=10)
        self.assertEqual(path, order.tolist())
        self.assertEqual(info["objective"], 141)
        self.assertGreaterEqual(info["subtour_cuts"], 1)

    def test_matches_exhaustive_free_endpoint_paths(self) -> None:
        rng = np.random.default_rng(371)
        for n in range(1, 8):
            with self.subTest(n=n):
                costs = rng.integers(0, 500, (n, n)).astype(float) / 8
                np.fill_diagonal(costs, np.inf)
                before = costs.copy()
                expected = min(
                    sum(costs[i, j] for i, j in itertools.pairwise(p))
                    for p in itertools.permutations(range(n))
                )
                path, info = global_order.solve_path(costs, time_limit_s=5)
                self.assertEqual(sorted(path), list(range(n)))
                self.assertEqual(info["objective"], expected)
                self.assertEqual(sum(costs[i, j] for i, j in itertools.pairwise(path)), expected)
                np.testing.assert_array_equal(costs, before)

    def test_repeated_ties_preserve_one_path(self) -> None:
        costs = np.zeros((5, 5))
        first, info = global_order.solve_path(costs, time_limit_s=5)
        self.assertEqual(sorted(first), list(range(5)))
        self.assertEqual(info["objective"], 0)
        self.assertEqual(global_order.solve_path(costs, time_limit_s=5)[0], first)

    def test_rejects_malformed_costs_and_invalid_budget(self) -> None:
        for bad in (np.empty((0, 0)), np.ones(3), np.zeros((1, 2)), np.eye(2, dtype=complex)):
            with self.subTest(shape=bad.shape), self.assertRaises(ValueError):
                global_order.solve_path(bad, time_limit_s=5)
        for bad in (-1, 0, np.inf, np.nan):
            with self.subTest(seconds=bad), self.assertRaisesRegex(ValueError, "time limit"):
                global_order.solve_path(self.disjoint, time_limit_s=bad)
        for bad in (-1, np.inf, np.nan):
            with self.subTest(edge=bad), self.assertRaisesRegex(ValueError, "off-diagonal"):
                global_order.solve_path(np.array([[0, bad], [1, 0]]), time_limit_s=5)

    def test_expired_budget_cannot_start_a_new_round(self) -> None:
        with (
            patch.object(global_order, "monotonic", side_effect=[10.0, 12.0]),
            patch.object(global_order, "milp") as solve,
            self.assertRaises(TimeoutError),
        ):
            global_order.solve_path(self.disjoint, time_limit_s=1)
        solve.assert_not_called()

    def test_never_uses_an_uncertified_incumbent(self) -> None:
        for status, error in ((1, TimeoutError), (2, RuntimeError), (0, RuntimeError)):
            result = OptimizeResult(
                status=status, success=status == 0, message="mock", x=np.full(20, 0.5)
            )
            with (
                self.subTest(status=status),
                patch.object(global_order, "milp", return_value=result),
                self.assertRaises(error),
            ):
                global_order.solve_path(self.disjoint, time_limit_s=5)
